import { DEFAULT_DRIVING_CONFIG, type DrivingModelConfig } from './driving-model-config';
import type { DrivingPolicy, RecordedImitationTransition, RecordedRewardedTransition } from './driving-policy';
import type { PreparedRecordedManeuver, RecordedTrainingMethod } from './driving-prepare-recorded-training';
import { calibrateRecordedPlan } from './driving-plan-state';
import { readPreparedRecordedInput, type PreparedRecordedSamples } from './driving-prepared-samples';
import type { RecordedInputReads } from './driving-recorded-input-archive';
import { eligibleRecordedSamples, interleaveRecordedSamples, recordedLabelBalance, recordedSamplingCategories, recordedSampleWeight,
    type RecordedLabelBalance } from './recorded-driving-balance';

export { prepareRecordedTraining, type PreparedRecordedManeuver, type RecordedTrainingMethod } from './driving-prepare-recorded-training';

const DECODE_CHUNK_SIZE = 8;
type Frames = PreparedRecordedSamples['frames'];
type Decode<T> = (frames: Frames, maneuver: PreparedRecordedManeuver, reads: RecordedInputReads) => Promise<T>;

const readRecordedPlan: Decode<RecordedImitationTransition> = async (frames, { input, plan }, reads) => ({
    input: await readPreparedRecordedInput(frames, input, reads), plan,
});

const readRewardedPlan: Decode<RecordedRewardedTransition> = async (frames, maneuver, reads) => {
    if (!('reward' in maneuver)) throw new Error('Recorded reinforcement learning needs measured returns for each plan.');
    const { reward, discount, stepRewards, stepDiscounts } = maneuver;
    return { ...await readRecordedPlan(frames, maneuver, reads), reward, discount, stepRewards, stepDiscounts };
};

function decodeChunk<T>(frames: Frames, maneuvers: readonly PreparedRecordedManeuver[], decode: Decode<T>) {
    const reads: RecordedInputReads = new Map();
    return Promise.all(maneuvers.map(maneuver => decode(frames, maneuver, reads)));
}

function successPercent(config: DrivingModelConfig, method: RecordedTrainingMethod, labeled: boolean) {
    if (method !== 'direct-imitation') return config.recordedSuccessPercent;
    return labeled ? 100 : DEFAULT_DRIVING_CONFIG.recordedSuccessPercent;
}

export function eligibleRecordedManeuvers(frames: Frames, maneuvers: readonly PreparedRecordedManeuver[],
    config: DrivingModelConfig, method: RecordedTrainingMethod, onBalance?: (balance: RecordedLabelBalance) => void) {
    const candidates = maneuvers.map(maneuver => {
        const { clipLabels, clipLabel, clipId, recordingId, clipOutcome } = frames[maneuver.input.frame];
        return { ...maneuver, clipOutcome, categories: recordedSamplingCategories(clipLabels, clipLabel), clipId: clipId ?? recordingId };
    });
    const { recordedSamplingWeights } = config;
    const labeled = candidates.some(sample => sample.clipOutcome !== undefined);
    const percent = successPercent(config, method, labeled);
    let selected: typeof candidates | undefined;
    try {
        if (method === 'direct-imitation' && labeled && !candidates.some(sample =>
            sample.clipOutcome === 'success' && recordedSampleWeight(sample, recordedSamplingWeights) > 0)) {
            throw new Error('Imitation learning needs a successful clip with a positive sampling weight. Label a successful clip and prepare the samples again.');
        }
        selected = eligibleRecordedSamples(candidates, recordedSamplingWeights, percent);
        return selected;
    } finally {
        // Keep the available counts visible even if the requested outcome mix cannot be selected.
        onBalance?.(recordedLabelBalance(candidates, selected, recordedSamplingWeights, percent));
    }
}

export class RecordedPlanTraining {
    private epochIndex = 0;
    private readonly selected;
    private readonly calibration;

    constructor(private readonly policy: DrivingPolicy, private readonly frames: Frames,
        maneuvers: readonly PreparedRecordedManeuver[], private readonly random: () => number,
        private readonly method: RecordedTrainingMethod) {
        const { configuration } = policy;
        this.selected = eligibleRecordedManeuvers(frames, maneuvers, configuration, method);
        this.calibration = calibrateRecordedPlan(configuration, this.selected.map(({ input, plan }) =>
            ({ features: frames[input.frame].observation!.features, plan })));
    }

    get trainingSamples() { return this.selected.length; }

    get fullPlans() {
        const count = this.policy.configuration.actions.planTimesSeconds.length;
        return this.selected.filter(({ plan }) => plan.length === count).length;
    }

    private async trainBatch<T extends RecordedImitationTransition>(batch: readonly PreparedRecordedManeuver[],
        active: () => boolean, decode: Decode<T>, train: (initial: T[], remaining?: () => AsyncIterable<T[]>) => Promise<boolean>) {
        const readChunk = (offset: number) => decodeChunk(this.frames, batch.slice(offset, offset + DECODE_CHUNK_SIZE), decode);
        async function* remainingChunks() {
            for (let offset = DECODE_CHUNK_SIZE; offset < batch.length && active(); offset += DECODE_CHUNK_SIZE) {
                const transitions = await readChunk(offset);
                if (!active()) return;
                yield transitions;
            }
        }
        const initial = await readChunk(0);
        if (!active()) return false;
        let committed = false;
        await this.policy.trainBatchAsync(async () => {
            committed = await train(initial, batch.length > DECODE_CHUNK_SIZE ? remainingChunks : undefined);
        });
        return committed;
    }

    async trainEpoch(active: () => boolean, onBatch: (completedBatches: number) => void | Promise<void>) {
        if (!active()) return;
        const { recordedSamplingWeights, recordedBatchSize } = this.policy.configuration;
        const percent = successPercent(this.policy.configuration, this.method, this.selected[0]?.clipOutcome !== undefined);
        const ordered = Array.from(interleaveRecordedSamples(this.selected, recordedSamplingWeights, this.random, percent, this.epochIndex++));
        for (let offset = 0; offset < ordered.length && active(); offset += recordedBatchSize) {
            const batch = ordered.slice(offset, offset + recordedBatchSize);
            const committed = this.method === 'direct-imitation'
                ? await this.trainBatch(batch, active, readRecordedPlan, (initial, remaining) =>
                    this.policy.trainRecordedImitationAsync(initial, active, remaining, this.calibration))
                : await this.trainBatch(batch, active, readRewardedPlan, (initial, remaining) => this.method === 'iql'
                    ? this.policy.trainRecordedIqlAsync(initial, active, remaining, this.calibration)
                    : this.policy.trainRecordedQrSacAsync(initial, active, remaining, this.calibration));
            if (!active()) return;
            if (!committed) throw new Error('Could not finish a recorded plan training batch.');
            await onBatch(offset / recordedBatchSize + 1);
        }
    }
}
