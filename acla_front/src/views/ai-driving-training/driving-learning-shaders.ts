import { DRIVING_ANALOG_AXES, DrivingModelConfig } from './driving-model-config';
import { drivingLearningRate } from './driving-update-shaders';
import { DRIVING_PLAN_STATE_OUTPUTS, drivingPlanOutputCount, drivingPlanStepOutputCount } from './driving-plan-state';

export const drivingDemonstrationTargetStride = DRIVING_ANALOG_AXES + 3 + DRIVING_PLAN_STATE_OUTPUTS;
export const drivingRecordedTargetStride = 2 * DRIVING_ANALOG_AXES + 3 + DRIVING_PLAN_STATE_OUTPUTS;
export const drivingPlanStateTargetStride = 1 + DRIVING_PLAN_STATE_OUTPUTS;

/** Learning targets enter from the CPU; predictions and output gradients stay on the GPU. */
export function drivingLearningShaders(config: DrivingModelConfig): Record<string, string> {
    const l = config.learning;
    // Preserve relative actor/critic rates while clipping before the common base rate.
    const rate = drivingLearningRate(config) || 1;
    const constants = `
const ACTIONS = ${config.actions.outputs.length}u;
const PLAN_STRIDE = ${drivingPlanStepOutputCount(config)}u;
const AXES = ${DRIVING_ANALOG_AXES}u;
const GEARS = ACTIONS - AXES;
const CRITIC = ${drivingPlanOutputCount(config) - 1}u;
const EPSILON = ${l.actionEpsilon.toExponential()}f;
const DEMONSTRATION_RATE = ${(l.demonstrationRate / rate).toExponential()}f;
const DEMONSTRATION_LIMIT = ${l.demonstrationGradientLimit.toExponential()}f;
const GEAR_TEMPERATURE = ${l.shiftTemperature.toExponential()}f;
@group(0) @binding(0) var<storage, read> outputs: array<f32>;

fn gearProbability(offset: u32, choice: u32) -> f32 {
    var maximum = outputs[offset];
    for (var i = 1u; i < GEARS; i++) {
        maximum = max(maximum, outputs[offset + i]);
    }
    var total = 0.0;
    for (var i = 0u; i < GEARS; i++) {
        total += exp((outputs[offset + i] - maximum) / GEAR_TEMPERATURE);
    }
    return exp((outputs[offset + choice] - maximum) / GEAR_TEMPERATURE) / total;
}
`;
    const gradient = (recorded: boolean) => constants + (recorded ? `
// Negative logit derivative of the loss for one nonnegative control target:
// logcosh(max(z, 0)) - magnitude * z + magnitude * logcosh(min(z, 0)).
// The last term helps recover from a wrong-way prediction, even at saturation.
fn controlSignal(predicted: f32, magnitude: f32) -> f32 {
    return magnitude - max(predicted, 0.0) - magnitude * min(predicted, 0.0);
}
` : '') + `
// Per slot: weight, ${recorded ? 'throttle, brake, right, left' : 'signed pedal, steering'}, gear index, gear weight, speed, local velocity XYZ.
@group(0) @binding(1) var<storage, read> targets: array<f32>;
@group(0) @binding(2) var<storage, read_write> gradients: array<f32>;
@compute @workgroup_size(64)
fn main(@builtin(global_invocation_id) id: vec3u) {
    if (id.x > CRITIC) { return; }
    gradients[id.x] = 0.0;
    if (id.x == CRITIC) { return; }
    let slot = id.x / PLAN_STRIDE; let axis = id.x % PLAN_STRIDE;
    let base = slot * ${recorded ? drivingRecordedTargetStride : drivingDemonstrationTargetStride}u;
    let weight = targets[base];
    if (weight == 0.0) { return; }
    if (axis >= ACTIONS) {
        let motion = base + ${recorded ? '2u * AXES' : 'AXES'} + 3u;
        let residual = targets[motion + axis - ACTIONS] - outputs[id.x];
        gradients[id.x] = DEMONSTRATION_RATE * clamp(residual, -DEMONSTRATION_LIMIT, DEMONSTRATION_LIMIT) * weight;
    } else if (axis < AXES) {
        ${recorded ? `let control = base + 1u + 2u * axis;
        let predicted = tanh(clamp(outputs[id.x], -10.0, 10.0));
        // Map the two directional loss gradients back onto the shared signed output.
        let residual = controlSignal(predicted, targets[control]) - controlSignal(-predicted, targets[control + 1u]);` : `
        let actionValue = targets[base + 1u + axis];
        let p = clamp(actionValue, EPSILON - 1.0, 1.0 - EPSILON);
        let desired = 0.5 * log(max(EPSILON, 1.0 + p) / max(EPSILON, 1.0 - p));
        let residual = desired - outputs[id.x];`}
        gradients[id.x] = DEMONSTRATION_RATE * clamp(residual, -DEMONSTRATION_LIMIT, DEMONSTRATION_LIMIT) * weight;
    } else {
        let choice = axis - AXES;
        let gear = base + ${recorded ? '2u * AXES' : 'AXES'} + 1u;
        let expected = u32(targets[gear]);
        let gearWeight = targets[gear + 1u];
        if (gearWeight == 0.0) { return; }
        let probability = gearProbability(slot * PLAN_STRIDE + AXES, choice);
        let score = (select(0.0, 1.0, choice == expected) - probability) / GEAR_TEMPERATURE;
        gradients[id.x] = DEMONSTRATION_RATE * clamp(score, -DEMONSTRATION_LIMIT, DEMONSTRATION_LIMIT) * weight * gearWeight;
    }
}`;
    const planStateGradient = constants + `
@group(0) @binding(1) var<storage, read> targets: array<f32>;
@group(0) @binding(2) var<storage, read_write> gradients: array<f32>;
@compute @workgroup_size(64)
fn main(@builtin(global_invocation_id) id: vec3u) {
    if (id.x >= CRITIC) { return; }
    let axis = id.x % PLAN_STRIDE;
    if (axis < ACTIONS) { return; }
    let base = id.x / PLAN_STRIDE * ${drivingPlanStateTargetStride}u;
    let weight = targets[base];
    if (weight == 0.0) { return; }
    let residual = targets[base + 1u + axis - ACTIONS] - outputs[id.x];
    gradients[id.x] += DEMONSTRATION_RATE * clamp(residual, -DEMONSTRATION_LIMIT, DEMONSTRATION_LIMIT) * weight;
}`;
    return { demonstrationGradient: gradient(false), recordedDemonstrationGradient: gradient(true), planStateGradient };
}
