import { DRIVING_ANALOG_AXES, drivingExplorationSigmas, type DrivingModelConfig } from './driving-model-config';

// GT Sophy, Methods (Actions) and Supplementary Listings 3–4. The covariance
// bounds exp(-40)..exp(4) correspond to these bounds on log standard deviation.
// https://www.cs.utexas.edu/~pstone/Papers/bib2html-links/nature22.pdf#page=7
export const MIN_LOG_STD = -20;
export const MAX_LOG_STD = 2;
export const REFERENCE_SIGMA = 0.05;

export function drivingLogStdOffsets(config: DrivingModelConfig) {
    return drivingExplorationSigmas(config).map(sigma => Math.log(sigma / REFERENCE_SIGMA));
}

export function gearExplorationBucket(planSeconds: number, frequency: number) {
    return Math.floor(planSeconds * frequency + 1e-9);
}

/** Use the same independent standard normal draws in rollouts and replay. */
export function drivingPolicyNoise(random: () => number) {
    return Array.from({ length: DRIVING_ANALOG_AXES }, () =>
        Math.sqrt(-2 * Math.log(Math.max(1e-12, random()))) * Math.cos(2 * Math.PI * random()));
}

export type DrivingSamplingMode = 'uniform' | 'policy' | undefined;

/** Sample each car and plan step anew. Only the actor conditions the distribution
 * on the observation. Warm-up is uniform in control space, before any training. */
export function drivingAnalogDecision(means: number[], logStds: number[], offsets: number[],
    mode: DrivingSamplingMode, random: () => number) {
    if (mode === 'uniform') {
        const controls = means.map(() => 2 * random() - 1);
        // Keep diagnostics finite even if the random source returns an endpoint.
        const latent = controls.map(x => Math.atanh(Math.max(-1 + Number.EPSILON, Math.min(1 - Number.EPSILON, x))));
        return { controls, latent, variances: controls.map(() => 1 / 3) };
    }
    const sigmas = logStds.map((value, axis) =>
        Math.exp(Math.max(MIN_LOG_STD, Math.min(MAX_LOG_STD, value + offsets[axis]))));
    const noise = mode === 'policy' ? drivingPolicyNoise(random) : undefined;
    const latent = means.map((mean, axis) => noise ? mean + sigmas[axis] * noise[axis] : mean);
    return { controls: latent.map(Math.tanh), latent, variances: sigmas.map(sigma => sigma * sigma) };
}
