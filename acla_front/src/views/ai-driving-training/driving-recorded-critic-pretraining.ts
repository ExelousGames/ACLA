import { DrivingBlockedMotionMonitor } from './driving-blocked-motion';
import { DrivingControlChanges } from './driving-control-changes';
import { DrivingMemory, type DrivingPolicyInput } from './driving-memory';
import { isDrivingGear } from './driving-model-config';
import { drivingReward, encodeDrivingAction, type DrivingObservationMetadata } from './driving-observation';
import type { DrivingDynamicsObservation } from './driving-mpc';
import type { DrivingPolicy, DrivingTrainingTarget, RecordedCriticTransition, RecordedDynamicsTransition } from './driving-policy';
import { RecordedInputArchive, type ArchivedRecordedInput, type RecordedInputReads } from './driving-recorded-input-archive';
import { isConsecutiveRecordedObservation } from './recorded-driving-replay';
import type { RecordedObservationMetadataResult, RecordedObservationResult } from './recorded-driving-session';

export interface RecordedCriticPretrainingProgress {
    epoch: number;
    totalEpochs: number;
    completedBatches: number;
    totalBatches: number;
}

type ArchivedStep = { input: ArchivedRecordedInput; action: RecordedCriticTransition['action'] };
type ArchivedTransition = ArchivedStep & { reward: number; elapsedSeconds: number; next?: ArchivedStep };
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
        transitions.push(...await Promise.all(chunk.map(async ({ input, next, ...transition }) => {
            const [origin, successor] = await Promise.all([read(input), next && read(next.input)]);
            return { ...transition, input: origin, ...(next && successor && { next: { input: successor, action: next.action } }) };
        })));
    }
    return transitions;
}

/** Score aligned human driving for the SAC critics or the independent dynamics model. */
export class RecordedCriticPretraining {
    readonly progress: { samples: number; skipped: number; meanReward: number; totalReward: number; lastError?: string } =
        { samples: 0, skipped: 0, meanReward: 0, totalReward: 0 };
    private readonly memory: DrivingMemory;
    private readonly archive = new RecordedInputArchive();
    private readonly blockedMotion = new DrivingBlockedMotionMonitor();
    private controlChanges = new DrivingControlChanges();
    private previous?: { observation: DrivingObservationMetadata; input?: ArchivedRecordedInput; dynamics?: DrivingDynamicsObservation };
    private pending?: ArchivedTransition;
    private readonly transitions: ArchivedTransition[] = [];
    private readonly dynamicsTransitions: RecordedDynamicsTransition[] = [];

    constructor(private readonly policy: DrivingPolicy, private readonly random = Math.random,
        private readonly target: DrivingTrainingTarget = 'standard') {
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
        if (this.pending) this.transitions.push({ ...this.pending, ...(next && { next }) });
        this.pending = undefined;
    }

    private skip(error: string) {
        this.progress.skipped++;
        this.progress.lastError = error;
    }

    consume(result: RecordedObservationResult | RecordedObservationMetadataResult, active = () => true) {
        if (!active()) return;
        const { observation } = result;
        if (!observation || !this.policy.matches(observation)) {
            this.skip(result.error || 'Recorded inputs do not match this model.');
            this.startRange(active);
            return;
        }
        const visualObservation = 'vision' in observation ? observation : undefined;
        if (this.target === 'standard' && !visualObservation) {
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
        this.previous = { observation };
        if (this.target === 'standard' && visualObservation) {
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
        if (gear === undefined) {
            this.skip('Recorded telemetry is missing a valid gear for the human action.');
            this.storePending();
            return;
        }

        // As in imitation replay, controls measured at the next aligned sample label the earlier state.
        const action = encodeDrivingAction(observation.controls, gear);
        const scored = drivingReward(origin, observation, configuration, undefined, controlChanges,
            this.blockedMotion.penaltyBetween(origin.measuredAt, observation.measuredAt));
        const elapsedSeconds = elapsedMs / 1000;
        if (previous.input) {
            this.storePending({ input: previous.input, action });
            this.pending = { input: previous.input, action, reward: scored.total, elapsedSeconds };
        } else if (origin.gearAvailable === false || !isDrivingGear(origin.gear)) {
            this.skip('Recorded telemetry is missing a valid starting gear for the dynamics model.');
            return;
        } else if (previous.dynamics && this.previous.dynamics) {
            // The recording provides the engaged gear, so use the next measured
            // gear as the target. Live training can observe requests before engagement.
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
            await this.trainBatches(this.dynamicsTransitions, initialSteps, active, onProgress, async (batch) => {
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
        if (!this.transitions.length) {
            throw new Error(this.progress.lastError || 'Critic pretraining needs consecutive aligned samples with measured human controls.');
        }
        await this.trainBatches(this.transitions, this.policy.criticPretrainingSteps, active, onProgress, async (batch) => {
            const transitions = await readBatch(batch, active);
            if (!active()) return false;
            let committed = false;
            await this.policy.trainBatchAsync(async () => {
                committed = await this.policy.pretrainRecordedCriticsAsync(transitions, active);
            });
            return committed;
        });
    }

    private async trainBatches<T>(transitions: readonly T[], initialSteps: number, active: () => boolean,
        onProgress: ((progress: RecordedCriticPretrainingProgress) => void | Promise<void>) | undefined,
        train: (batch: T[]) => Promise<boolean>) {
        const { recordedBatchSize: batchSize, recordedBatchesPerEpoch: totalBatches, recordedEpochCount: totalEpochs } = this.policy.configuration;
        if (batchSize * totalBatches * totalEpochs > Number.MAX_SAFE_INTEGER - initialSteps) {
            throw new Error('The recorded training settings exceed the model’s maximum learning step count. Reduce the epoch count, batches per epoch, or batch size.');
        }
        // Sample without replacement until all scored human actions have been visited.
        let queue: T[] = [];
        const nextTransition = () => {
            if (!queue.length) {
                queue = transitions.slice();
                for (let index = queue.length - 1; index > 0; index--) {
                    const other = Math.floor(this.random() * (index + 1));
                    [queue[index], queue[other]] = [queue[other], queue[index]];
                }
            }
            return queue.pop()!;
        };
        for (let epoch = 1; epoch <= totalEpochs && active(); epoch++) {
            const status = { epoch, totalEpochs, totalBatches };
            await onProgress?.({ ...status, completedBatches: 0 });
            for (let completedBatches = 1; completedBatches <= totalBatches && active(); completedBatches++) {
                const committed = await train(Array.from({ length: batchSize }, nextTransition));
                if (!active()) return;
                if (!committed) throw new Error(`Could not finish a recorded ${this.target === 'dynamics-only' ? 'dynamics training' : 'SAC critic pretraining'} batch.`);
                await onProgress?.({ ...status, completedBatches });
            }
        }
    }
}
