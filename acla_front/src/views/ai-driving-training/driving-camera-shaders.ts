import { DRIVING_GRU_GATES, DrivingModelConfig, drivingCameraInputs, drivingPolicyInputs } from './driving-model-config';
import { drivingGruDeltaWidth } from './driving-gru-shaders';
import { DRIVING_VISION_INPUTS } from './driving-vision-frame';

/** Project frozen Track Vision features and optimize the learned dense projection. */
export function drivingCameraShaders(config: DrivingModelConfig): Record<string, string> {
    const projected = drivingCameraInputs(config);
    const projection = `const INPUTS = ${DRIVING_VISION_INPUTS}u; const OUTPUTS = ${projected}u; const COLS = ${DRIVING_VISION_INPUTS + 1}u;\n`;
    return {
        cameraProject: projection + `
@group(0) @binding(0) var<storage, read> inputs: array<f32>;
@group(0) @binding(1) var<storage, read> weights: array<f32>;
@group(0) @binding(2) var<storage, read_write> outputs: array<f32>;
var<workgroup> sums: array<f32, 64>;
@compute @workgroup_size(64)
fn main(@builtin(workgroup_id) group: vec3u, @builtin(local_invocation_index) local: u32) {
    var sum = 0.0;
    for (var column = local; column < INPUTS; column += 64u) {
        sum += inputs[column] * weights[group.x * COLS + column];
    }
    sums[local] = sum; workgroupBarrier();
    for (var step = 32u; step > 0u; step /= 2u) {
        if (local < step) { sums[local] += sums[local + step]; }
        workgroupBarrier();
    }
    if (local == 0u) { outputs[group.x] = sums[0] + weights[group.x * COLS + INPUTS]; }
}`,
        cameraProjectionWeightGradient: projection + `
@group(0) @binding(0) var<storage, read> inputs: array<f32>;
@group(0) @binding(1) var<storage, read> deltas: array<f32>;
@group(0) @binding(2) var<storage, read_write> gradient: array<f32>;
@compute @workgroup_size(64)
fn main(@builtin(global_invocation_id) id: vec3u) {
    if (id.x >= OUTPUTS * COLS) { return; }
    let column = id.x % COLS;
    var value = 1.0;
    if (column < INPUTS) { value = inputs[column]; }
    gradient[id.x] += deltas[id.x / COLS] * value;
}`,
        cameraGradient: `
@group(0) @binding(0) var<storage, read> weights: array<f32>;
@group(0) @binding(1) var<storage, read> deltas: array<f32>;
@group(0) @binding(2) var<storage, read> offset: array<u32>;
@group(0) @binding(3) var<storage, read_write> gradient: array<f32>;
@compute @workgroup_size(64)
fn main(@builtin(global_invocation_id) id: vec3u) {
    if (id.x >= ${drivingCameraInputs(config)}u) { return; }
    let t = offset[0] / ${drivingPolicyInputs(config)}u;
    let column = offset[0] % ${drivingPolicyInputs(config)}u + id.x;
    var sum = 0.0;
    for (var row = 0u; row < ${DRIVING_GRU_GATES * config.network.hiddenUnits}u; row++) {
        sum += weights[row * ${drivingPolicyInputs(config) + config.network.hiddenUnits + 1}u + column]
            * deltas[t * ${drivingGruDeltaWidth * config.network.hiddenUnits}u + row];
    }
    gradient[id.x] = sum;
}`,
    };
}
