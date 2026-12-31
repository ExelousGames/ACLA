import { DRIVING_ANALOG_AXES, DRIVING_GEAR_COUNT, type DrivingModelConfig } from './driving-model-config';
import { DRIVING_PLAN_STATE_OUTPUTS, drivingPlanStepOutputCount } from './driving-plan-state';
import { drivingSpreadShader } from './driving-sac-shaders';

export function drivingRecordedImitationShaders(config: DrivingModelConfig): Record<string, string> {
    const constants = `
const STEPS = ${config.actions.planTimesSeconds.length}u;
const STRIDE = ${drivingPlanStepOutputCount(config)}u;
const CONTROLS = ${config.actions.outputs.length}u;
const AXES = ${DRIVING_ANALOG_AXES}u;
const GEARS = ${DRIVING_GEAR_COUNT}u;
const MOTION = ${DRIVING_PLAN_STATE_OUTPUTS}u;
const ROWS = STEPS * STRIDE;
const HIDDEN = ${config.network.hiddenUnits}u;
const WEIGHT_STRIDE = HIDDEN + 1u;
// Measured plans start with their length. Policy outputs end with a value slot.
alias PlanRows = array<f32, ROWS + 1u>;
alias MotionRows = array<f32, STEPS * MOTION>;
`;
    const adam = `
const BETA_ONE = 0.9;
const BETA_TWO = 0.999;
const ADAM_EPSILON = 1e-8;
`;
    const applyAdam = (limit: number | 'spread', controlsOnly = false, rate = 'stats[3]') => constants + adam + `
${limit === 'spread' ? drivingSpreadShader(config) : ''}
@group(0) @binding(0) var<storage, read_write> weights: array<f32>;
@group(0) @binding(1) var<storage, read_write> gradient: array<f32>;
@group(0) @binding(2) var<storage, read> stats: array<f32>;
@group(0) @binding(3) var<storage, read_write> first: array<f32>;
@group(0) @binding(4) var<storage, read_write> second: array<f32>;
@group(0) @binding(5) var<storage, read> decay: array<f32>;
@compute @workgroup_size(64)
fn main(@builtin(global_invocation_id) id: vec3u) {
    let row = id.x;
    if (row >= arrayLength(&weights)) { return; }
    ${controlsOnly ? `
    let output = row / WEIGHT_STRIDE;
    if (output >= ROWS || output % STRIDE >= CONTROLS) { return; }` : ''}
    if (stats[5] == 0.0 || stats[3] == 0.0) {
        gradient[row] = 0.0;
        return;
    }
    let g = gradient[row] * stats[1];
    let m = BETA_ONE * first[row] + (1.0 - BETA_ONE) * g;
    let v = BETA_TWO * second[row] + (1.0 - BETA_TWO) * g * g;
    first[row] = m;
    second[row] = v;
    let mean = m / (1.0 - decay[0]);
    let variance = v / (1.0 - decay[1]);
    let previous = weights[row];
    let proposed = previous + ${rate} * mean / (sqrt(variance) + ADAM_EPSILON);
    let next = ${limit === 'spread' ? 'spreadWeight(row, proposed)' : `clamp(proposed, -${limit.toExponential()}f, ${limit.toExponential()}f)`};
    weights[row] = next;
    // The reduction after this dispatch measures the actual, bounded Adam step.
    gradient[row] = next - previous;
}`;
    return {
        recordedMotionGradient: constants + `
@group(0) @binding(0) var<storage, read> motion: array<MotionRows>;
@group(0) @binding(1) var<storage, read> targets: array<PlanRows>;
@group(0) @binding(2) var<storage, read_write> motionGradient: array<MotionRows>;
@compute @workgroup_size(64)
fn main(@builtin(global_invocation_id) id: vec3u) {
    let row = id.x;
    if (row >= STEPS * MOTION) { return; }
    let step = row / MOTION;
    motionGradient[id.y][row] = 0.0;
    if (step < u32(targets[id.y][0])) {
        let targetRow = 1u + step * STRIDE + CONTROLS + row % MOTION;
        let residual = clamp(targets[id.y][targetRow] - motion[id.y][row], -1.0, 1.0);
        motionGradient[id.y][row] = residual / f32(STEPS * MOTION);
    }
}`,
        recordedImitationGradient: constants + `
@group(0) @binding(0) var<storage, read> outputs: array<PlanRows>;
@group(0) @binding(1) var<storage, read> targets: array<PlanRows>;
@group(0) @binding(2) var<storage, read> scales: array<f32>;
@group(0) @binding(3) var<storage, read_write> controlGradient: array<PlanRows>;

fn gearProbability(batch: u32, row: u32, component: u32) -> f32 {
    let first = row - component + AXES;
    var largest = outputs[batch][first];
    for (var gear = 1u; gear < GEARS; gear++) {
        largest = max(largest, outputs[batch][first + gear]);
    }
    var total = 0.0;
    for (var gear = 0u; gear < GEARS; gear++) {
        total += exp(outputs[batch][first + gear] - largest);
    }
    return exp(outputs[batch][row] - largest) / total;
}
@compute @workgroup_size(64)
fn main(@builtin(global_invocation_id) id: vec3u) {
    let row = id.x;
    let step = row / STRIDE;
    let component = row % STRIDE;
    if (component >= CONTROLS || step >= u32(targets[id.y][0])) { return; }
    let measured = targets[id.y][1u + row];
    // Keep the full-horizon denominator when only a prefix has measured targets.
    if (component < AXES) {
        let estimate = tanh(clamp(outputs[id.y][row], -10.0, 10.0));
        let scale = scales[component];
        let residual = clamp((measured - estimate) / scale, -1.0, 1.0);
        controlGradient[id.y][row] = residual * (1.0 - estimate * estimate) / (scale * f32(STEPS * AXES));
    } else {
        controlGradient[id.y][row] = (measured - gearProbability(id.y, row, component)) / f32(STEPS);
    }
}`,
        recordedPlanHiddenGradient: constants + `
@group(0) @binding(0) var<storage, read> controlWeights: array<f32>;
@group(0) @binding(1) var<storage, read> motionWeights: array<f32>;
@group(0) @binding(2) var<storage, read> controlGradient: array<PlanRows>;
@group(0) @binding(3) var<storage, read> motionGradient: array<MotionRows>;
@group(0) @binding(4) var<storage, read_write> upstream: array<array<f32, HIDDEN>>;
@compute @workgroup_size(64)
fn main(@builtin(global_invocation_id) id: vec3u) {
    if (id.x >= HIDDEN) { return; }
    var sum = 0.0;
    for (var step = 0u; step < STEPS; step++) {
        for (var control = 0u; control < CONTROLS; control++) {
            let row = step * STRIDE + control;
            sum += controlGradient[id.y][row] * controlWeights[row * WEIGHT_STRIDE + id.x];
        }
        for (var axis = 0u; axis < MOTION; axis++) {
            let row = step * MOTION + axis;
            sum += motionGradient[id.y][row] * motionWeights[row * WEIGHT_STRIDE + id.x];
        }
    }
    upstream[id.y][id.x] = sum;
}`,
        decodeRecordedPlan: constants + `
@group(0) @binding(0) var<storage, read> motion: array<f32>;
@group(0) @binding(1) var<storage, read> origin: array<f32>;
@group(0) @binding(2) var<storage, read> scales: array<f32>;
@group(0) @binding(3) var<storage, read_write> outputs: array<f32>;
@compute @workgroup_size(64)
fn main(@builtin(global_invocation_id) id: vec3u) {
    let row = id.x;
    if (row > ROWS) { return; }
    if (row == ROWS) {
        // Match the existing policy output layout. This head does not predict a critic value.
        outputs[row] = 0.0;
        return;
    }
    let component = row % STRIDE;
    if (component >= CONTROLS) {
        let axis = component - CONTROLS;
        let motionRow = row / STRIDE * MOTION + axis;
        outputs[row] = origin[axis] + motion[motionRow] * scales[AXES + axis];
    }
}`,
        advanceRecordedAdam: adam + `
@group(0) @binding(0) var<storage, read> stats: array<f32>;
@group(0) @binding(1) var<storage, read_write> decay: array<f32>;
@compute @workgroup_size(1)
fn main() {
    if (stats[5] != 0.0 && stats[3] != 0.0) {
        decay[0] *= BETA_ONE;
        decay[1] *= BETA_TWO;
    }
}`,
        applyRecordedActorAdam: applyAdam(config.learning.weightLimit, true, config.learning.actorRate.toExponential() + 'f'),
        applyQrSpreadAdam: applyAdam('spread', false, config.learning.actorRate.toExponential() + 'f'),
        applyRecordedAdam: applyAdam(config.learning.weightLimit),
        applyRecordedControlsAdam: applyAdam(config.learning.weightLimit, true),
        applyRecordedAdamNorm: applyAdam(Math.max(1, config.learning.weightLimit)),
        recordedAdamStepNorm: `
@group(0) @binding(0) var<storage, read> partials: array<f32>;
@group(0) @binding(1) var<storage, read_write> stats: array<f32>;
var<workgroup> squares: array<f32, 64>;
@compute @workgroup_size(64)
fn main(@builtin(local_invocation_index) local: u32) {
    var total = 0.0;
    for (var i = local; i < arrayLength(&partials); i += 64u) {
        total += partials[i] * partials[i];
    }
    squares[local] = total;
    workgroupBarrier();
    for (var stride = 32u; stride > 0u; stride /= 2u) {
        if (local < stride) { squares[local] += squares[local + stride]; }
        workgroupBarrier();
    }
    if (local == 0u) { stats[2] = sqrt(squares[0]); }
}`,
    };
}
