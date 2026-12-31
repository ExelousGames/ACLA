import { DRIVING_GRU_GATES, DrivingModelConfig, drivingCameraInputs, drivingPolicyInputs } from './driving-model-config';
import { drivingGruDeltaWidth } from './driving-gru-shaders';
import { DRIVING_SEQUENCE_STEPS } from './driving-memory';
import { DRIVING_CAMERA_CONV_HEIGHT, drivingCameraConvInputs, DRIVING_CAMERA_CONV_OUTPUTS, DRIVING_CAMERA_CONV_WIDTH,
    DRIVING_CAMERA_FILTERS, DRIVING_CAMERA_KERNEL_SIZE, DRIVING_VISION_HEIGHT, DRIVING_VISION_WIDTH, drivingVisionInputs } from './driving-vision-frame';

/** Convolve all segmentation layer classes and relative depth before the dense projection into the GRU. */
export function drivingCameraShaders(config: DrivingModelConfig): Record<string, string> {
    const projected = drivingCameraInputs(config);
    const convolution = `
const KERNEL = ${DRIVING_CAMERA_KERNEL_SIZE}u;
const FILTERS = ${DRIVING_CAMERA_FILTERS}u;
const FILTER_INPUTS = ${drivingCameraConvInputs(config.segmentationLabels.length)}u;
const FILTER_COLS = FILTER_INPUTS + 1u;
const WIDTH = ${DRIVING_VISION_WIDTH}u;
const PIXELS = WIDTH * ${DRIVING_VISION_HEIGHT}u;
const FRAME_SIZE = ${drivingVisionInputs(config.segmentationLabels.length)}u;
const ENCODED_WIDTH = ${DRIVING_CAMERA_CONV_WIDTH}u;
const ENCODED_PIXELS = ENCODED_WIDTH * ${DRIVING_CAMERA_CONV_HEIGHT}u;
fn sourceIndex(pixel: u32, column: u32) -> u32 {
    let channel = column / (KERNEL * KERNEL);
    let y = (pixel / ENCODED_WIDTH) * KERNEL + (column / KERNEL) % KERNEL;
    let x = (pixel % ENCODED_WIDTH) * KERNEL + column % KERNEL;
    return channel * PIXELS + y * WIDTH + x;
}
`;
    const projection = `const INPUTS = ${DRIVING_CAMERA_CONV_OUTPUTS}u; const OUTPUTS = ${projected}u; const COLS = INPUTS + 1u;\n`;
    return {
        cameraConvolve: convolution + `
@group(0) @binding(0) var<storage, read> inputs: array<f32>;
@group(0) @binding(1) var<storage, read> weights: array<f32>;
@group(0) @binding(2) var<storage, read_write> encoded: array<f32>;
@compute @workgroup_size(64)
fn main(@builtin(global_invocation_id) id: vec3u) {
    if (id.x >= FILTERS * ENCODED_PIXELS) { return; }
    let pixel = id.x % ENCODED_PIXELS;
    let row = (id.x / ENCODED_PIXELS) * FILTER_COLS;
    var sum = weights[row + FILTER_INPUTS];
    for (var column = 0u; column < FILTER_INPUTS; column++) {
        sum += inputs[id.y * FRAME_SIZE + sourceIndex(pixel, column)] * weights[row + column];
    }
    encoded[id.y * FILTERS * ENCODED_PIXELS + id.x] = tanh(clamp(sum, -10.0, 10.0));
}`,
        cameraProject: projection + `
@group(0) @binding(0) var<storage, read> inputs: array<f32>;
@group(0) @binding(1) var<storage, read> weights: array<f32>;
@group(0) @binding(2) var<storage, read_write> outputs: array<f32>;
var<workgroup> sums: array<f32, 64>;
@compute @workgroup_size(64)
fn main(@builtin(workgroup_id) group: vec3u, @builtin(local_invocation_index) local: u32) {
    var sum = 0.0;
    for (var column = local; column < INPUTS; column += 64u) {
        sum += inputs[group.y * INPUTS + column] * weights[group.x * COLS + column];
    }
    sums[local] = sum; workgroupBarrier();
    for (var step = 32u; step > 0u; step /= 2u) {
        if (local < step) { sums[local] += sums[local + step]; }
        workgroupBarrier();
    }
    if (local == 0u) { outputs[group.y * OUTPUTS + group.x] = sums[0] + weights[group.x * COLS + INPUTS]; }
}`,
        cameraProjectionWeightGradient: projection + `
@group(0) @binding(0) var<storage, read> inputs: array<f32>;
@group(0) @binding(1) var<storage, read> deltas: array<f32>;
@group(0) @binding(2) var<storage, read_write> gradient: array<f32>;
@group(0) @binding(3) var<storage, read> count: array<u32>;
@compute @workgroup_size(64)
fn main(@builtin(global_invocation_id) id: vec3u) {
    if (id.x >= OUTPUTS * COLS) { return; }
    let column = id.x % COLS;
    var total = gradient[id.x];
    for (var b = 0u; b < arrayLength(&count); b++) {
        var value = 1.0;
        if (column < INPUTS) { value = inputs[b * INPUTS + column]; }
        total += deltas[b * OUTPUTS + id.x / COLS] * value;
    }
    gradient[id.x] = total;
}`,
        cameraConvolutionDelta: projection + `
@group(0) @binding(0) var<storage, read> weights: array<f32>;
@group(0) @binding(1) var<storage, read> projectionDelta: array<f32>;
@group(0) @binding(2) var<storage, read> encoded: array<f32>;
@group(0) @binding(3) var<storage, read_write> deltas: array<f32>;
@compute @workgroup_size(64)
fn main(@builtin(global_invocation_id) id: vec3u) {
    if (id.x >= INPUTS) { return; }
    var sum = 0.0;
    for (var row = 0u; row < OUTPUTS; row++) {
        sum += weights[row * COLS + id.x] * projectionDelta[id.y * OUTPUTS + row];
    }
    let index = id.y * INPUTS + id.x;
    let activation = encoded[index];
    deltas[index] = sum * (1.0 - activation * activation);
}`,
        cameraConvolutionWeightGradient: convolution + `
@group(0) @binding(0) var<storage, read> inputs: array<f32>;
@group(0) @binding(1) var<storage, read> deltas: array<f32>;
@group(0) @binding(2) var<storage, read_write> gradient: array<f32>;
@group(0) @binding(3) var<storage, read> count: array<u32>;
@compute @workgroup_size(64)
fn main(@builtin(global_invocation_id) id: vec3u) {
    if (id.x >= FILTERS * FILTER_COLS) { return; }
    let filterIndex = id.x / FILTER_COLS;
    let column = id.x % FILTER_COLS;
    var total = gradient[id.x];
    for (var b = 0u; b < arrayLength(&count); b++) {
        let base = (b * FILTERS + filterIndex) * ENCODED_PIXELS;
        var sum = 0.0;
        for (var pixel = 0u; pixel < ENCODED_PIXELS; pixel++) {
            var value = 1.0;
            if (column < FILTER_INPUTS) { value = inputs[b * FRAME_SIZE + sourceIndex(pixel, column)]; }
            sum += deltas[base + pixel] * value;
        }
        total += sum;
    }
    gradient[id.x] = total;
}`,
        cameraGradient: `
@group(0) @binding(0) var<storage, read> weights: array<f32>;
@group(0) @binding(1) var<storage, read> deltas: array<f32>;
@group(0) @binding(2) var<storage, read> offset: array<u32>;
@group(0) @binding(3) var<storage, read_write> gradient: array<f32>;
@compute @workgroup_size(64)
fn main(@builtin(global_invocation_id) id: vec3u) {
    if (id.x >= ${drivingCameraInputs(config)}u) { return; }
    let t = id.y * ${DRIVING_SEQUENCE_STEPS}u + offset[0] / ${drivingPolicyInputs(config)}u;
    let column = offset[0] % ${drivingPolicyInputs(config)}u + id.x;
    var sum = 0.0;
    for (var row = 0u; row < ${DRIVING_GRU_GATES * config.network.hiddenUnits}u; row++) {
        sum += weights[row * ${drivingPolicyInputs(config) + config.network.hiddenUnits + 1}u + column]
            * deltas[t * ${drivingGruDeltaWidth * config.network.hiddenUnits}u + row];
    }
    gradient[id.y * ${projected}u + id.x] = sum;
}`,
    };
}
