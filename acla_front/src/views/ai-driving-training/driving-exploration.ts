import type { DrivingPolicyInput } from './driving-memory';
import { DRIVING_ANALOG_AXES, DrivingModelConfig, drivingExplorationFrequencies, drivingExplorationSigmas, drivingFeatureSizes } from './driving-model-config';

export interface DrivingExplorationSample {
    axes: number[];
    variances: number[];
    gear: number;
    gearBucket: number;
}

export function gearExplorationBucket(planSeconds: number, frequency: number) {
    return Math.floor(planSeconds * frequency + 1e-9);
}

const zeroedExplorationFeatures = new Set(['position', 'referenceSpeed', 'targetSpeed']);

/** Fixed observation features keep exploration independent of actor weight updates.
 * Keep lap progress and speed targets out of the exploration noise calculation.
 * The bias keeps exploration alive at rest; bounded features limit its variance. */
function explorationFeatures(input: DrivingPolicyInput, config: DrivingModelConfig): number[] {
    const sizes = drivingFeatureSizes(config), groups: number[][] = [];
    let offset = 0;
    for (const name of config.observation.features) {
        const size = sizes[name];
        if (size && !['game', 'car', 'map'].includes(name)) {
            const group = zeroedExplorationFeatures.has(name) ? new Array<number>(size).fill(0)
                : input.features.slice(offset, offset + size).map((value) => Math.max(-1, Math.min(1, value)));
            groups.push(group);
        }
        offset += size;
    }
    return [1, ...groups.flatMap((group) => group.map((value) => value / Math.sqrt(group.length * groups.length)))];
}

/** gSDE-inspired feature-to-action weights with fixed configured scales.
 * Signed pedal and steering each have their own Gaussian column. The columns
 * share driving features and persist across overlapping plans. Smoothly rotating
 * between independent columns preserves their marginal Gaussian variance.
 * https://proceedings.mlr.press/v164/raffin22a.html */
export class DrivingExploration {
    private startedAt?: number;
    private updatedAt = -Infinity;
    private episode?: object;
    private samples = Array.from({ length: DRIVING_ANALOG_AXES }, () => new Map<number, number[]>());

    constructor(private config: DrivingModelConfig, private random: () => number) {}

    reset() {
        this.startedAt = undefined;
        this.updatedAt = -Infinity;
        this.episode = undefined;
        this.samples.forEach((samples) => samples.clear());
    }

    plan(input: DrivingPolicyInput, now: number): DrivingExplorationSample[] {
        const episode = input.recurrent?.episode;
        // A long plan interval can span many uninterrupted observations.
        // With an episode, use the observation stream's continuity instead of the plan cadence.
        if (now < this.updatedAt || episode !== this.episode
            || (!episode && now - this.updatedAt > this.config.runtime.maxTransitionSeconds * 1000)) this.reset();
        if (this.startedAt === undefined) this.startedAt = now;
        this.updatedAt = now;
        this.episode = episode;
        const elapsed = now - this.startedAt;
        const frequencies = drivingExplorationFrequencies(this.config);
        const intervals = frequencies.slice(0, DRIVING_ANALOG_AXES).map((frequency) => 1000 / frequency);
        const gearFrequency = frequencies[DRIVING_ANALOG_AXES];
        const gearDraws = new Map<number, number>();
        const features = explorationFeatures(input, this.config);
        const variance = features.reduce((sum, value) => sum + value * value, 0);
        const variances = drivingExplorationSigmas(this.config).map((sigma) => sigma * sigma * variance);
        this.samples.forEach((samples, axis) => {
            const oldest = Math.floor(elapsed / intervals[axis]);
            samples.forEach((_, key) => { if (key < oldest) samples.delete(key); });
        });
        return this.config.actions.planTimesSeconds.map((seconds) => {
            const at = elapsed + seconds * 1000;
            const axes = intervals.map((interval, axis) => {
                let time = at / interval;
                // Snap rounding error at shared plan boundaries, not elapsed time.
                const nearest = Math.round(time);
                if (Math.abs(time - nearest) < 1e-9) time = nearest;
                const bucket = Math.floor(time), fraction = time - bucket;
                const angle = fraction * fraction * (3 - 2 * fraction) * Math.PI / 2;
                const a = Math.cos(angle), b = Math.sin(angle);
                const left = this.sample(axis, bucket, features.length);
                const right = this.sample(axis, bucket + 1, features.length);
                return features.reduce((sum, feature, i) => sum
                    + feature * (a * left[i] + b * right[i]), 0);
            });
            const gearBucket = gearExplorationBucket(seconds, gearFrequency);
            let gear = gearDraws.get(gearBucket);
            if (gear === undefined) {
                gear = this.random();
                gearDraws.set(gearBucket, gear);
            }
            return { axes, variances: [...variances], gear, gearBucket };
        });
    }

    private sample(axis: number, bucket: number, size: number): number[] {
        let sample = this.samples[axis].get(bucket);
        if (!sample) {
            sample = Array.from({ length: size }, () => Math.sqrt(-2 * Math.log(Math.max(1e-9, this.random())))
                * Math.cos(2 * Math.PI * this.random()));
            this.samples[axis].set(bucket, sample);
        }
        return sample;
    }
}
