import { DrivingModelConfig, drivingCameraInputs } from './driving-model-config';

/** Per-image LayerNorm. Cache xhat and inverse standard deviation for its exact derivative. */
export function drivingNormalizationShaders(config: DrivingModelConfig): Record<string, string> {
    const constants = `const N = ${drivingCameraInputs(config)}u;
const EPSILON = ${config.network.layerNormEpsilon.toExponential()}f;
var<workgroup> sums: array<f32, 64>;
fn total(value: f32, local: u32) -> f32 {
    sums[local] = value; workgroupBarrier();
    for (var stride = 32u; stride > 0u; stride /= 2u) {
        if (local < stride) { sums[local] += sums[local + stride]; }
        workgroupBarrier();
    }
    let result = sums[0]; workgroupBarrier(); return result;
}
`;
    return {
        cameraNormalize: constants + `
@group(0) @binding(0) var<storage, read> inputs: array<f32>;
@group(0) @binding(1) var<storage, read> weights: array<f32>;
@group(0) @binding(2) var<storage, read_write> outputs: array<f32>;
@group(0) @binding(3) var<storage, read_write> cache: array<f32>;
@compute @workgroup_size(64)
fn main(@builtin(workgroup_id) group: vec3u, @builtin(local_invocation_index) local: u32) {
    let base = group.y * N;
    let cacheBase = group.y * (N + 1u);
    var sum = 0.0;
    for (var i = local; i < N; i += 64u) { sum += inputs[base + i]; }
    let mean = total(sum, local) / f32(N);
    var squares = 0.0;
    for (var i = local; i < N; i += 64u) {
        let centered = inputs[base + i] - mean;
        squares += centered * centered;
    }
    let inverse = inverseSqrt(total(squares, local) / f32(N) + EPSILON);
    for (var i = local; i < N; i += 64u) {
        let normalized = (inputs[base + i] - mean) * inverse;
        cache[cacheBase + i] = normalized;
        outputs[base + i] = weights[i] * normalized + weights[N + i];
    }
    if (local == 0u) { cache[cacheBase + N] = inverse; }
}`,
        cameraNormalizeBackward: constants + `
@group(0) @binding(0) var<storage, read> cache: array<f32>;
@group(0) @binding(1) var<storage, read> weights: array<f32>;
@group(0) @binding(2) var<storage, read_write> deltas: array<f32>;
@group(0) @binding(3) var<storage, read_write> gradient: array<f32>;
@compute @workgroup_size(64)
fn main(@builtin(workgroup_id) group: vec3u, @builtin(local_invocation_index) local: u32) {
    let base = group.y * N;
    let cacheBase = group.y * (N + 1u);
    let gradientBase = group.y * 2u * N;
    var sum = 0.0; var projected = 0.0;
    for (var i = local; i < N; i += 64u) {
        let delta = deltas[base + i];
        gradient[gradientBase + i] += delta * cache[cacheBase + i];
        gradient[gradientBase + N + i] += delta;
        sum += delta * weights[i];
        projected += delta * weights[i] * cache[cacheBase + i];
    }
    let mean = total(sum, local) / f32(N);
    let projection = total(projected, local) / f32(N);
    // All upstream components have been consumed before any are overwritten.
    storageBarrier();
    for (var i = local; i < N; i += 64u) {
        deltas[base + i] = cache[cacheBase + N] * (deltas[base + i] * weights[i] - mean - cache[cacheBase + i] * projection);
    }
}`,
    };
}
