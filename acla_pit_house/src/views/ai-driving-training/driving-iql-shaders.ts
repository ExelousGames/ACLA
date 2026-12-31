import type { DrivingModelConfig } from './driving-model-config';
import { drivingPlanCostShader } from './driving-plan-cost-shaders';
import { drivingPlanStepOutputCount } from './driving-plan-state';

// Replay Q1/Q2/V, target Q1/Q2 and policy Q1/Q2, all at the same observation.
export function iqlHiddenFloats(config: DrivingModelConfig): number {
    return 7 * (config.actions.planTimesSeconds.length + 1) * config.network.hiddenUnits;
}

// Each network has a shared nonlinear projection and a readout for the plan
// followed by one per control interval. The policy still predicts all steps at once.
export function drivingIqlShaders(config: DrivingModelConfig): Record<string, string> {
    const constants = `
const H = ${config.network.hiddenUnits}u;
const STEPS = ${config.actions.planTimesSeconds.length}u;
const STRIDE = ${drivingPlanStepOutputCount(config)}u;
const HEADS = STEPS + 1u;
const COLS = H + 4u * STEPS + 1u;
const READOUT = H * COLS;
const SIZE = READOUT + HEADS * (H + 1u);
const TEMP = ${config.learning.shiftTemperature.toExponential()}f;
const LIMIT = ${config.learning.policyGradientLimit.toExponential()}f;
alias PolicyPlan = array<vec4f, STEPS>;
alias PlanRows = array<f32, STEPS * STRIDE + 1u>;
alias Transition = array<vec2f, HEADS>;
alias States = array<f32, H>;
// Replay Q1, Q2, V, target Q1, target Q2, then online Q1 and Q2 on the policy plan.
const POLICY_Q = 5u;
const NETWORKS = POLICY_Q + 2u;
alias Hidden = array<f32, NETWORKS * HEADS * H>;
alias Values = array<f32, NETWORKS * HEADS>;
// Backpropagation skips the two target networks.
const ACTOR = 3u;
alias Errors = array<f32, (ACTOR + 2u) * HEADS>;
alias Deltas = array<f32, (ACTOR + 2u) * HEADS * H>;
`;
    const networks = `
@group(0) @binding(0) var<storage, read> weights: array<f32>;
@group(0) @binding(1) var<storage, read> targets: array<f32>;
fn weight(network: u32, index: u32) -> f32 {
    if (network >= POLICY_Q) { return weights[(network - POLICY_Q) * SIZE + index]; }
    if (network >= 3u) { return targets[(network - 3u) * SIZE + index]; }
    return weights[network * SIZE + index];
}
`;
    return {
        iqlPolicyPlan: constants + `
@group(0) @binding(0) var<storage, read> outputs: array<PlanRows>;
@group(0) @binding(1) var<storage, read> measured: array<PlanRows>;
@group(0) @binding(2) var<storage, read_write> policy: array<PolicyPlan>;
@compute @workgroup_size(64)
fn main(@builtin(global_invocation_id) id: vec3u) {
    let step = id.x;
    if (step >= STEPS) { return; }
    // Use only the replay length. No control target enters the policy plan.
    if (step >= u32(measured[id.y][0])) {
        policy[id.y][step] = vec4f(0.0);
        return;
    }
    let row = step * STRIDE;
    let analog = vec2f(outputs[id.y][row], outputs[id.y][row + 1u]);
    let difference = (outputs[id.y][row + 3u] - outputs[id.y][row + 2u]) / TEMP;
    let reverse = 1.0 / (1.0 + exp(clamp(difference, -80.0, 80.0)));
    policy[id.y][step] = vec4f(tanh(clamp(analog, vec2f(-10.0), vec2f(10.0))), reverse, 1.0 - reverse);
}`,
        iqlHidden: constants + networks + `
@group(0) @binding(2) var<storage, read> states: array<States>;
@group(0) @binding(3) var<storage, read> measured: array<PlanRows>;
@group(0) @binding(4) var<storage, read> policy: array<PolicyPlan>;
@group(0) @binding(5) var<storage, read_write> hidden: array<Hidden>;
@compute @workgroup_size(64)
fn main(@builtin(global_invocation_id) id: vec3u) {
    if (id.x >= NETWORKS * H) { return; }
    let network = id.x / H;
    let unit = id.x % H;
    let row = unit * COLS;
    var sum = weight(network, row + COLS - 1u);
    for (var col = 0u; col < H; col++) {
        sum += weight(network, row + col) * states[id.y][col];
    }
    let start = network * HEADS * H + unit;
    let value = network == 2u;
    let origin = sum;
    // V sees only the controls preceding this action. Q also sees this action.
    // Each Q evaluation uses its own prefix throughout the plan.
    for (var step = 0u; step < STEPS; step++) {
        let before = sum;
        for (var axis = 0u; axis < 4u; axis++) {
            let action = select(measured[id.y][1u + STRIDE * step + axis], policy[id.y][step][axis], network >= POLICY_Q);
            sum += weight(network, row + H + 4u * step + axis) * action;
        }
        hidden[id.y][start + (step + 1u) * H] = tanh(clamp(select(sum, before, value), -10.0, 10.0));
    }
    hidden[id.y][start] = tanh(clamp(select(sum, origin, value), -10.0, 10.0));
}`,
        iqlValues: constants + networks + `
@group(0) @binding(2) var<storage, read> hidden: array<Hidden>;
@group(0) @binding(3) var<storage, read_write> values: array<Values>;
@compute @workgroup_size(64)
fn main(@builtin(global_invocation_id) id: vec3u) {
    if (id.x >= NETWORKS * HEADS) { return; }
    let network = id.x / HEADS;
    let row = READOUT + (id.x % HEADS) * (H + 1u);
    let start = id.x * H;
    var sum = weight(network, row + H);
    for (var unit = 0u; unit < H; unit++) {
        sum += weight(network, row + unit) * hidden[id.y][start + unit];
    }
    values[id.y][id.x] = sum;
}`,
        iqlLoss: constants + `
@group(0) @binding(0) var<storage, read> values: array<Values>;
@group(0) @binding(1) var<storage, read> transition: array<Transition>;
@group(0) @binding(2) var<storage, read> measured: array<PlanRows>;
@group(0) @binding(3) var<storage, read_write> errors: array<Errors>;
@compute @workgroup_size(64)
fn main(@builtin(global_invocation_id) id: vec3u) {
    let head = id.x;
    let b = id.y;
    if (head >= HEADS) { return; }
    let count = u32(measured[b][0]);
    if (head > count) {
        for (var channel = 0u; channel < ACTOR + 2u; channel++) { errors[b][channel * HEADS + head] = 0.0; }
        return;
    }
    let plan = head == 0u;
    let interval = transition[b][head];
    // The plan and its last measured step terminate with their observed returns.
    var backup = interval.x;
    if (!plan && head < count) {
        backup += interval.y * values[b][2u * HEADS + head + 1u];
    }
    // Detached Bellman targets and expectile regression. Keep the full horizon
    // denominator for short clips, as for the control and motion losses.
    let scale = select(0.5 / f32(STEPS), 0.5, plan);
    let a = min(values[b][3u * HEADS + head], values[b][4u * HEADS + head]) - values[b][2u * HEADS + head];
    errors[b][head] = scale * (backup - values[b][head]);
    errors[b][HEADS + head] = scale * (backup - values[b][HEADS + head]);
    errors[b][2u * HEADS + head] = scale * select(0.3, 0.7, a >= 0.0) * a;
    // Maximize the lower online Q for the policy plan and each policy prefix.
    // These derivatives flow only to the actor, never into critic parameter updates.
    let first = values[b][POLICY_Q * HEADS + head] <= values[b][(POLICY_Q + 1u) * HEADS + head];
    errors[b][ACTOR * HEADS + head] = select(0.0, scale, first);
    errors[b][(ACTOR + 1u) * HEADS + head] = select(scale, 0.0, first);
}`,
        iqlDeltas: constants + `
@group(0) @binding(0) var<storage, read> weights: array<f32>;
@group(0) @binding(1) var<storage, read> hidden: array<Hidden>;
@group(0) @binding(2) var<storage, read> errors: array<Errors>;
@group(0) @binding(3) var<storage, read_write> deltas: array<Deltas>;
fn delta(b: u32, channel: u32, head: u32, unit: u32) -> f32 {
    let network = channel % ACTOR;
    let projection = select(channel, POLICY_Q + network, channel >= ACTOR);
    let h = hidden[b][(projection * HEADS + head) * H + unit];
    let readout = weights[network * SIZE + READOUT + head * (H + 1u) + unit];
    return errors[b][channel * HEADS + head] * readout * (1.0 - h * h);
}
@compute @workgroup_size(64)
fn main(@builtin(global_invocation_id) id: vec3u) {
    if (id.x >= (ACTOR + 2u) * H) { return; }
    let channel = id.x / H;
    let unit = id.x % H;
    let start = channel * HEADS * H + unit;
    let value = channel == 2u;
    let plan = delta(id.y, channel, 0u, unit);
    // Reverse the prefix sums. Only Q includes this action and all plan actions.
    var sum = select(plan, 0.0, value);
    for (var head = STEPS; head > 0u; head--) {
        let before = sum;
        sum += delta(id.y, channel, head, unit);
        deltas[id.y][start + head * H] = select(sum, before, value);
    }
    deltas[id.y][start] = sum + select(0.0, plan, value);
}`,
        iqlCriticGradient: constants + `
@group(0) @binding(0) var<storage, read> states: array<States>;
@group(0) @binding(1) var<storage, read> measured: array<PlanRows>;
@group(0) @binding(2) var<storage, read> hidden: array<Hidden>;
@group(0) @binding(3) var<storage, read> errors: array<Errors>;
@group(0) @binding(4) var<storage, read> deltas: array<Deltas>;
@group(0) @binding(5) var<storage, read_write> gradients: array<f32>;
@group(0) @binding(6) var<storage, read> count: array<u32>;
@compute @workgroup_size(64)
fn main(@builtin(global_invocation_id) id: vec3u) {
    if (id.x >= 3u * SIZE) { return; }
    let network = id.x / SIZE;
    let index = id.x % SIZE;
    var gradient = gradients[id.x];
    for (var b = 0u; b < arrayLength(&count); b++) {
        if (index < READOUT) {
            let col = index % COLS;
            var feature = 1.0;
            var head = 0u;
            if (col < H) { feature = states[b][col]; }
            else if (col < COLS - 1u) {
                let step = (col - H) / 4u;
                feature = measured[b][1u + step * STRIDE + (col - H) % 4u];
                head = step + 1u;
            }
            gradient += deltas[b][(network * HEADS + head) * H + index / COLS] * feature;
        } else {
            let channel = network * HEADS + (index - READOUT) / (H + 1u);
            let col = (index - READOUT) % (H + 1u);
            var activation = 1.0;
            if (col < H) { activation = hidden[b][channel * H + col]; }
            gradient += errors[b][channel] * activation;
        }
    }
    gradients[id.x] = gradient;
}`,
        iqlActorGradient: constants + `
@group(0) @binding(0) var<storage, read> weights: array<f32>;
@group(0) @binding(1) var<storage, read> policy: array<PolicyPlan>;
@group(0) @binding(2) var<storage, read> deltas: array<Deltas>;
@group(0) @binding(3) var<storage, read_write> control: array<PlanRows>;
${drivingPlanCostShader(config, 'iql')}
@compute @workgroup_size(64)
fn main(@builtin(global_invocation_id) id: vec3u) {
    let step = id.x;
    if (step >= STEPS) { return; }
    let action = policy[id.y][step];
    if (action.z + action.w == 0.0) { return; }
    // The reverse scan includes the plan and every prefix containing this action.
    var dq = vec4f(0.0);
    for (var q = 0u; q < 2u; q++) {
        let start = ((ACTOR + q) * HEADS + step + 1u) * H;
        for (var unit = 0u; unit < H; unit++) {
            let col = q * SIZE + unit * COLS + H + step * 4u;
            dq += deltas[id.y][start + unit] * vec4f(weights[col], weights[col + 1u], weights[col + 2u], weights[col + 3u]);
        }
    }
    let row = step * STRIDE;
    dq -= vec4f(planCostGradient(id.y, step + 1u), 0.0, 0.0);
    let gear = clamp((dq.z - dq.w) * action.z * action.w / TEMP
        - reverseLogitCostGradient(id.y, step, action.z), -LIMIT, LIMIT);
    control[id.y][row] = clamp(dq.x * (1.0 - action.x * action.x), -LIMIT, LIMIT);
    control[id.y][row + 1u] = clamp(dq.y * (1.0 - action.y * action.y), -LIMIT, LIMIT);
    control[id.y][row + 2u] = gear;
    control[id.y][row + 3u] = -gear;
}`,
        iqlEncoderGradient: constants + `
@group(0) @binding(0) var<storage, read> weights: array<f32>;
@group(0) @binding(1) var<storage, read> deltas: array<Deltas>;
@group(0) @binding(2) var<storage, read_write> upstream: array<array<f32, H>>;
@compute @workgroup_size(64)
fn main(@builtin(global_invocation_id) id: vec3u) {
    if (id.x >= H) { return; }
    var sum = 0.0;
    for (var i = 0u; i < 3u * H; i++) {
        let network = i / H;
        let unit = i % H;
        sum += deltas[id.y][network * HEADS * H + unit] * weights[network * SIZE + unit * COLS + id.x];
    }
    upstream[id.y][id.x] += sum;
}`,
    };
}
