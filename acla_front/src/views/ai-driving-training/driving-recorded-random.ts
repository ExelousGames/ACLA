const DEFAULT_RECORDED_TRAINING_SEED = 42;
export const MAX_RECORDED_TRAINING_SEED = 0xffffffff;
export const RECORDED_TRAINING_SEED_KEY = 'acla-ai-driving-recorded-training-seed';

export function validRecordedTrainingSeed(value: number | '' | undefined): value is number {
    return typeof value === 'number' && Number.isInteger(value) && value >= 0 && value <= MAX_RECORDED_TRAINING_SEED;
}

export function loadRecordedTrainingSeed(): number {
    try {
        const stored = localStorage.getItem(RECORDED_TRAINING_SEED_KEY);
        const value = stored?.trim() ? Number(stored) : NaN;
        if (validRecordedTrainingSeed(value)) return value;
    } catch { /* Use the default when app preferences are unavailable. */ }
    return DEFAULT_RECORDED_TRAINING_SEED;
}

const streamOffsets = { split: 0, batches: 1, weights: 2, sac: 3 } as const;

/** Mulberry32 streams keep sampling independent of weight initialization and SAC noise. */
export function recordedTrainingRandom(seed: number, stream: keyof typeof streamOffsets): () => number {
    let state = (seed + Math.imul(streamOffsets[stream], 0x9e3779b9)) >>> 0;
    return () => {
        state = (state + 0x6d2b79f5) >>> 0;
        let mixed = Math.imul(state ^ (state >>> 15), state | 1);
        mixed ^= mixed + Math.imul(mixed ^ (mixed >>> 7), mixed | 61);
        return ((mixed ^ (mixed >>> 14)) >>> 0) / 2 ** 32;
    };
}
