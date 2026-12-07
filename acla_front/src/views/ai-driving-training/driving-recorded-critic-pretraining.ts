import { DrivingBlockedMotionMonitor } from './driving-blocked-motion';
import { DrivingControlChanges } from './driving-control-changes';
import { DrivingMemory, type DrivingPolicyInput } from './driving-memory';
import { drivingTargetGear, isDrivingGear, type RecordedSamplingCategory } from './driving-model-config';
import { drivingReward, encodeDrivingAction, type DrivingObservationMetadata } from './driving-observation';
import type { DrivingDynamicsObservation } from './driving-mpc';
import type { DrivingPolicy, DrivingTrainingTarget, RecordedCriticTransition, RecordedDynamicsTransition } from './driving-policy';
import { RecordedInputArchive, type ArchivedRecordedInput, type RecordedInputReads } from './driving-recorded-input-archive';
import { interleaveRecordedSamples, recordedSamplingCategory, shuffleRecordedSamples } from './recorded-driving-balance';
import { isConsecutiveRecordedObservation } from './recorded-driving-replay';
import type { RecordedObservationMetadataResult, RecordedObservationResult } from './recorded-driving-session';

export interface RecordedCriticPretrainingProgress {
    epoch: number;
    totalEpochs: number;
    completedBatches: number;
    totalBatches: number;
}

type ArchivedStep = { input: ArchivedRecordedInput; action: RecordedCriticTransition['action'] };
type ArchivedTransition = ArchivedStep & { reward: number; elapsedSeconds: number; next?: ArchivedStep;
    category: RecordedSamplingCategory; clipId?: string };
type RecordedRewardTrainingTarget = DrivingTrainingTarget | 'sac';
const READ_CHUNK_SIZE = 8;

async function readBatch(batch: ArchivedTransition[], active: () => boolean): Promise<RecordedCriticTransition[]> {
    const vision: RecordedInputReads = new Map();
    const inputs = new Map<ArchivedRecordedInput, Promise<DrivingPolicyInput>>();
    const read = (input: ArchivedRecordedInput) => {
        let restored = inputs.get(input);
        if (!restored) {
            restored = input(vision);
            inputs.set(input, restored);
        }
        return restored;
    };
    const transitions: RecordedCriticTransition[] = [];
    for (let offset = 0; offset < batch.length && active(); offset += READ_CHUNK_SIZE) {
        const chunk = batch.slice(offset, offset + READ_CHUNK_SIZE);
        transitions.push(...await Promise.all(chunk.map(async ({ input, next, action, reward, elapsedSeconds }) => {
            const [origin, successor] = await Promise.all([read(input), next && read(next.input)]);
            return { input: origin, action, reward, elapsedSeconds, ...(next && successor && { next: { input: successor, action: next.action } }) };
        })));
    }
    return transitions;
}

/** Score aligned human driving for SAC, critic pretraining, or dynamics training. */
export class RecordedCriticPretraining {
    readonly progress: { samples: number; skipped: number; meanReward: number; totalReward: number; lastError?: string } =
        { samples: 0, skipped: 0, meanReward: 0, totalReward: 0 };
    private readonly memory: DrivingMemory;
    private readonly archive = new RecordedInputArchive();
    private readonly blockedMotion = new DrivingBlockedMotionMonitor();
    private controlChanges = new DrivingControlChanges();
    private previous?: { observation: DrivingObservationMetadata; input?: ArchivedRecordedInput; dynamics?: DrivingDynamicsObservation;
        category: RecordedSamplingCategory; clipId?: string };
    private pending?: ArchivedTransition;
    private readonly transitions: ArchivedTransition[] = [];
    private readonly dynamicsTransitions: RecordedDynamicsTransition[] = [];

    constructor(private readonly policy: DrivingPolicy, private readonly random = Math.random,
        private readonly target: RecordedRewardTrainingTarget = 'standard') {
        this.memory = new DrivingMemory(policy.configuration, true);
    }

    startRange(active = () => true) {
        if (!active()) return;
        this.storePending();
        this.previous = undefined;
        this.memory.reset();
        this.blockedMotion.reset();
        this.controlChanges = new DrivingControlChanges();
    }

    private storePending(next?: ArchivedStep) {
        // Filter training origins after scoring and linking consecutive steps.
        if (this.pending && (this.target !== 'sac' || this.policy.configuration.recordedSamplingWeights[this.pending.category] > 0)) {
            this.transitions.push({ ...this.pending, ...(next && { next }) });
        }
        this.pending = undefined;
    }

    private skip(error: string) {
        this.progress.skipped++;
        this.progress.lastError = error;
    }

    consume(result: RecordedObservationResult | RecordedObservationMetadataResult, active = () => true, clipLabel?: string, clipId?: string) {
        if (!active()) return;
        const { observation } = result;
        if (!observation || !this.policy.matches(observation)) {
            this.skip(result.error || 'Recorded inputs do not match this model.');
            this.startRange(active);
            return;
        }
        const visualObservation = 'vision' in observation ? observation : undefined;
        if (this.target !== 'dynamics-only' && !visualObservation) {
            this.skip('Recorded segmentation and depth are unavailable for this frame.');
            this.startRange(active);
            return;
        }
        const { configuration } = this.policy;
        if (this.previous && !isConsecutiveRecordedObservation(this.previous.observation, observation, configuration)) {
            this.skip('Recorded video and telemetry samples are not consecutive.');
            this.startRange(active);
        }
        const previous = this.previous;
        const gear = observation.gearAvailable !== false && isDrivingGear(observation.gear) ? observation.gear : undefined;
        this.previous = { observation, category: recordedSamplingCategory(clipLabel), clipId };
        if (this.target !== 'dynamics-only' && visualObservation) {
            const input = this.memory.encode(visualObservation);
            // Recorded forward passes reconstruct their visual state from consecutive history.
            input.vision.fill(null, 0, input.vision.length - 1);
            this.previous.input = this.archive.archive(input);
        } else if (gear !== undefined) {
            this.previous.dynamics = this.policy.encodeDynamicsObservation(observation, gear);
        }
        this.blockedMotion.observe(observation);
        if (!previous) return;

        const origin = previous.observation;
        const elapsedMs = observation.measuredAt - origin.measuredAt;
        const controlChanges = this.controlChanges.record(origin.controls, observation.controls, elapsedMs);
        const direction = gear === undefined ? undefined : drivingTargetGear(gear);
        if (direction === undefined) {
            this.skip(gear === 0 ? 'Recorded gear is neutral, so the target direction is unknown.'
                : 'Recorded telemetry is missing a valid gear for the human action.');
            this.storePending();
            return;
        }

        // Controls measured at the next aligned sample label the preceding transition.
        const action = encodeDrivingAction(observation.controls, direction);
        const scored = drivingReward(origin, observation, configuration, undefined, controlChanges,
            this.blockedMotion.penaltyBetween(origin.measuredAt, observation.measuredAt));
        const elapsedSeconds = elapsedMs / 1000;
        if (previous.input) {
            this.storePending({ input: previous.input, action });
            this.pending = { input: previous.input, action, reward: scored.total, elapsedSeconds,
                category: previous.category, clipId: previous.clipId };
        } else if (origin.gearAvailable === false || !isDrivingGear(origin.gear)) {
            this.skip('Recorded telemetry is missing a valid starting gear for the dynamics model.');
            return;
        } else if (previous.dynamics && this.previous.dynamics) {
            // Keep the measured gear in the state and use its direction for the action.
            this.dynamicsTransitions.push({ input: previous.dynamics, next: this.previous.dynamics,
                action, reward: scored.total, elapsedSeconds });
        } else {
            this.skip('Recorded observation features are invalid for the dynamics model.');
            return;
        }
        this.progress.samples++;
        this.progress.totalReward += scored.total;
        this.progress.meanReward = this.progress.totalReward / this.progress.samples;
    }

    async finish(active = () => true, onProgress?: (progress: RecordedCriticPretrainingProgress) => void | Promise<void>) {
        if (!active()) return;
        this.startRange(active);
        if (this.target === 'dynamics-only') {
            if (!this.dynamicsTransitions.length) {
                throw new Error(this.progress.lastError || 'Dynamics training needs consecutive aligned samples with measured human controls.');
            }
            const initialSteps = this.policy.dynamicsTrainingSteps;
            await this.trainBatches(this.dynamicsTransitions, initialSteps, 'dynamics training', active, onProgress, async (batch) => {
                // The CPU fit does not await a GPU or file read. Yield so the
                // renderer can display progress and process cancellation.
                await new Promise<void>((resolve) => setTimeout(resolve, 0));
                return this.policy.trainRecordedDynamicsAsync(batch, active);
            });
            if (active() && this.policy.dynamicsTrainingSteps === initialSteps) {
                throw new Error('No recorded transitions matched the dynamics model’s observation and timing requirements.');
            }
            return;
        }
        const sac = this.target === 'sac';
        const training = sac ? 'SAC training' : 'SAC critic pretraining';
        if (!this.transitions.length) {
            if (sac && this.progress.samples) {
                throw new Error('The recording has no scored transitions with a positive sampling weight. Adjust the sampling weights or select different annotations.');
            }
            throw new Error(this.progress.lastError || `${training} needs consecutive aligned samples with measured human controls.`);
        }
        const initialSteps = sac ? this.policy.steps : this.policy.criticPretrainingSteps;
        const orderEpoch = sac ? () => Array.from(interleaveRecordedSamples(
            this.transitions, this.policy.configuration.recordedSamplingWeights, this.random,
        )) : undefined;
        await this.trainBatches(this.transitions, initialSteps, training, active, onProgress, async (batch) => {
            const transitions = await readBatch(batch, active);
            if (!active()) return false;
            let committed = false;
            await this.policy.trainBatchAsync(async () => {
                committed = sac ? await this.policy.trainRecordedSacAsync(transitions, active)
                    : await this.policy.pretrainRecordedCriticsAsync(transitions, active);
            });
            return committed;
        }, orderEpoch);
    }

    private async trainBatches<T>(transitions: readonly T[], initialSteps: number, training: string, active: () => boolean,
        onProgress: ((progress: RecordedCriticPretrainingProgress) => void | Promise<void>) | undefined,
        train: (batch: T[]) => Promise<boolean>, orderEpoch = () => shuffleRecordedSamples(transitions, this.random)) {
        const { recordedBatchSize: batchSize, recordedEpochCount: totalEpochs } = this.policy.configuration;
        const totalBatches = Math.ceil(transitions.length / batchSize);
        if (transitions.length * totalEpochs > Number.MAX_SAFE_INTEGER - initialSteps) {
            throw new Error('The recorded training settings exceed the model’s maximum learning step count. Reduce the epoch count or select fewer recordings.');
        }
        for (let epoch = 1; epoch <= totalEpochs && active(); epoch++) {
            const ordered = orderEpoch();
            const status = { epoch, totalEpochs, totalBatches };
            await onProgress?.({ ...status, completedBatches: 0 });
            for (let completedBatches = 1; completedBatches <= totalBatches && active(); completedBatches++) {
                const offset = (completedBatches - 1) * batchSize;
                const committed = await train(ordered.slice(offset, offset + batchSize));
                if (!active()) return;
                if (!committed) throw new Error(`Could not finish a recorded ${training} batch.`);
                await onProgress?.({ ...status, completedBatches });
            }
        }
    }
}
