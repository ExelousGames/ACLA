import type { DrivingPolicyInput } from './driving-memory';
import type { RecordedSamplingCategory } from './driving-model-config';
import type { DrivingPolicy, RecordedSacTransition } from './driving-policy';
import { readPreparedRecordedInput, type PreparedRecordedInput, type PreparedRecordedSac,
    type PreparedRecordedSamples } from './driving-prepared-samples';
import type { RecordedInputReads } from './driving-recorded-input-archive';
import { interleaveRecordedSamples, recordedSamplingCategory } from './recorded-driving-balance';

type SacSample = { input: PreparedRecordedInput; sac: PreparedRecordedSac; category: RecordedSamplingCategory; clipId?: string };
const READ_CHUNK_SIZE = 8;
const SAC_DECODE_CHUNK_SIZE = 8;

async function readBatch(frames: PreparedRecordedSamples['frames'], batch: readonly SacSample[],
    active: () => boolean): Promise<RecordedSacTransition[]> {
    const vision: RecordedInputReads = new Map();
    const requested = new Map<number, PreparedRecordedInput>();
    for (const { input, sac: { next, plan } } of batch) {
        requested.set(input.frame, input);
        if (next) requested.set(next.input.frame, next.input);
        for (const step of plan) requested.set(step.input.frame, step.input);
    }
    const entries = Array.from(requested.values());
    const inputs = new Map<number, DrivingPolicyInput>();
    for (let offset = 0; offset < entries.length && active(); offset += READ_CHUNK_SIZE) {
        const chunk = entries.slice(offset, offset + READ_CHUNK_SIZE);
        await Promise.all(chunk.map(async (input) => {
            inputs.set(input.frame, await readPreparedRecordedInput(frames, input, vision));
        }));
    }
    if (!active()) return [];
    return batch.map(({ input, sac: { next, action, reward, elapsedSeconds, plan } }) => ({
        input: inputs.get(input.frame)!, action, reward, elapsedSeconds,
        ...(next && { next: { input: inputs.get(next.input.frame)!, action: next.action } }),
        plan: plan.map(step => ({ ...step, input: inputs.get(step.input.frame)! })),
    }));
}

async function* remainingSacChunks(frames: PreparedRecordedSamples['frames'], batch: readonly SacSample[], active: () => boolean) {
    for (let offset = SAC_DECODE_CHUNK_SIZE; offset < batch.length && active(); offset += SAC_DECODE_CHUNK_SIZE) {
        const transitions = await readBatch(frames, batch.slice(offset, offset + SAC_DECODE_CHUNK_SIZE), active);
        if (!active()) return;
        yield transitions;
    }
}

/** Decode and batch the training examples written by preparation. */
export class RecordedSacTraining {
    readonly progress: { samples: number; skipped: number; meanReward: number; totalReward: number; lastError?: string };
    private readonly selected: SacSample[] = [];

    constructor(private readonly policy: DrivingPolicy, private readonly prepared: PreparedRecordedSamples,
        private readonly random = Math.random) {
        let scored = 0;
        let skipped = 0;
        let totalReward = 0;
        for (const { partition, input, sac } of prepared.samples) {
            if (partition !== 'train') continue;
            if (!sac) {
                skipped++;
                continue;
            }
            const { clipLabel, clipId } = prepared.frames[input.frame];
            const category = recordedSamplingCategory(clipLabel);
            scored++;
            totalReward += sac.reward;
            if (policy.configuration.recordedSamplingWeights[category] > 0) this.selected.push({ input, sac, category, clipId });
        }
        this.progress = { samples: scored, skipped, meanReward: scored ? totalReward / scored : 0, totalReward };
    }

    get trainingSamples() {
        return this.selected.length;
    }

    async trainSacEpoch(active = () => true, onBatch?: (completedBatches: number) => void | Promise<void>) {
        if (!active()) return;
        this.assertSacSamples();
        if (this.trainingSamples > Number.MAX_SAFE_INTEGER - this.policy.steps) {
            throw new Error('The recorded training settings exceed the model’s maximum learning step count. Reduce the epoch count or select fewer recordings.');
        }
        const ordered = Array.from(interleaveRecordedSamples(
            this.selected, this.policy.configuration.recordedSamplingWeights, this.random,
        ));
        const { recordedBatchSize: batchSize } = this.policy.configuration;
        for (let offset = 0; offset < ordered.length && active(); offset += batchSize) {
            const committed = await this.trainRecordedBatch(ordered.slice(offset, offset + batchSize), active);
            if (!active()) return;
            if (!committed) throw new Error('Could not finish a recorded SAC training batch.');
            await onBatch?.(offset / batchSize + 1);
        }
    }

    private assertSacSamples() {
        if (this.trainingSamples) return;
        if (this.progress.samples) {
            throw new Error('The prepared samples have no scored training windows with a positive sampling weight. Adjust the sampling weights or prepare different annotations.');
        }
        throw new Error('SAC training needs prepared windows with consecutive aligned samples and measured human controls.');
    }

    private async trainRecordedBatch(batch: readonly SacSample[], active: () => boolean) {
        const { frames } = this.prepared;
        const initial = await readBatch(frames, batch.slice(0, SAC_DECODE_CHUNK_SIZE), active);
        if (!active()) return false;
        let committed = false;
        await this.policy.trainBatchAsync(async () => {
            const remaining = batch.length > SAC_DECODE_CHUNK_SIZE ? remainingSacChunks(frames, batch, active) : undefined;
            committed = await this.policy.trainRecordedSacAsync(initial, active, remaining);
        });
        return committed;
    }
}
