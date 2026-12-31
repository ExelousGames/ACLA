import type { DrivingModelConfig } from './driving-model-config';
import { DRIVING_QR_QUANTILES, drivingPlanControlCount } from './driving-plan-state';

/** The full-plan projection and readout precede the step heads in both recorded critics. */
export function drivingPlanCriticShaders(config: DrivingModelConfig): Record<string, string> {
    const score = (networks: number, quantiles: number) => `
const H = ${config.network.hiddenUnits}u;
const INPUTS = H + ${drivingPlanControlCount(config)}u;
const M = ${quantiles}u;
@group(0) @binding(0) var<storage, read> weights: array<f32>;
@group(0) @binding(1) var<storage, read> features: array<f32, INPUTS>;
@group(0) @binding(2) var<storage, read_write> means: array<f32, 2>;
var<workgroup> hidden: array<f32, H>;
var<workgroup> values: array<f32, M>;
@compute @workgroup_size(64)
fn main(@builtin(workgroup_id) group: vec3u, @builtin(local_invocation_index) lane: u32) {
    // One group per online twin. QR checkpoints can include extra prefix networks.
    let base = group.x * (arrayLength(&weights) / ${networks}u);
    for (var unit = lane; unit < H; unit += 64u) {
        let row = base + unit * (INPUTS + 1u);
        var sum = 0.0;
        for (var col = 0u; col < INPUTS; col++) { sum += weights[row + col] * features[col]; }
        hidden[unit] = tanh(clamp(sum + weights[row + INPUTS], -10.0, 10.0));
    }
    workgroupBarrier();
    if (lane < M) {
        let row = base + H * (INPUTS + 1u) + lane * (H + 1u);
        var value = weights[row + H];
        for (var unit = 0u; unit < H; unit++) { value += weights[row + unit] * hidden[unit]; }
        values[lane] = value;
    }
    workgroupBarrier();
    if (lane == 0u) {
        var total = 0.0;
        for (var i = 0u; i < M; i++) { total += values[i]; }
        means[group.x] = total / f32(M);
    }
}`;
    // IQL stores V after the two Q networks.
    return { qrPlanScore: score(2, DRIVING_QR_QUANTILES), iqlPlanScore: score(3, 1) };
}
