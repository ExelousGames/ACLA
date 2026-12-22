import type { DrivingModelConfig } from './driving-model-config';
import { drivingPlanStepOutputCount } from './driving-plan-state';
import { CQL_PENALTY_WEIGHT } from './driving-reward-settings';

// Compare replay with the policy and four uniformly sampled plans. Each has
// two online Q scores. The last pair holds target values or actor gradients.
export const CQL_CANDIDATES = 2 + 4;
export const CQL_CHANNELS = 2 * (CQL_CANDIDATES + 1);

export function drivingCqlShaders(config: DrivingModelConfig): Record<string, string> {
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
const ALPHA = ${CQL_PENALTY_WEIGHT.toExponential()}f;
const CANDIDATES = ${CQL_CANDIDATES}u;
const ONLINE = CANDIDATES * 2u;
const CHANNELS = ONLINE + 2u;
alias Plans = array<vec4f, (CANDIDATES + 1u) * STEPS>;
alias PlanRows = array<f32, STEPS * STRIDE + 1u>;
alias Transition = array<vec2f, HEADS>;
alias States = array<f32, 2u * H>;
alias Hidden = array<f32, CHANNELS * HEADS * H>;
alias Values = array<f32, CHANNELS * HEADS>;
`;
    const networks = `
@group(0) @binding(0) var<storage, read> weights: array<f32>;
@group(0) @binding(1) var<storage, read> targets: array<f32>;
fn weight(channel: u32, index: u32) -> f32 {
    let offset = (channel % 2u) * SIZE + index;
    if (channel >= ONLINE) { return targets[offset]; }
    return weights[offset];
}
`;
    return {
        cqlPlans: constants + `
@group(0) @binding(0) var<storage, read> outputs: array<PlanRows>;
@group(0) @binding(1) var<storage, read> nextOutputs: array<PlanRows>;
@group(0) @binding(2) var<storage, read> measured: array<PlanRows>;
@group(0) @binding(3) var<storage, read_write> plans: array<Plans>;
fn policy(logits: vec4f) -> vec4f {
    let difference = (logits.w - logits.z) / TEMP;
    let reverse = 1.0 / (1.0 + exp(clamp(difference, -80.0, 80.0)));
    return vec4f(tanh(clamp(logits.xy, vec2f(-10.0), vec2f(10.0))), reverse, 1.0 - reverse);
}
@compute @workgroup_size(64)
fn main(@builtin(global_invocation_id) id: vec3u) {
    let step = id.x;
    let b = id.y;
    // The upload zero-pads every candidate past the end of a measured prefix.
    if (step >= u32(measured[b][0])) { return; }
    let row = step * STRIDE;
    plans[b][step] = vec4f(measured[b][row + 1u], measured[b][row + 2u], measured[b][row + 3u], measured[b][row + 4u]);
    plans[b][STEPS + step] = policy(vec4f(outputs[b][row], outputs[b][row + 1u], outputs[b][row + 2u], outputs[b][row + 3u]));
    plans[b][CANDIDATES * STEPS + step] = policy(vec4f(nextOutputs[b][row], nextOutputs[b][row + 1u],
        nextOutputs[b][row + 2u], nextOutputs[b][row + 3u]));
}`,
        cqlHidden: constants + networks + `
@group(0) @binding(2) var<storage, read> states: array<States>;
@group(0) @binding(3) var<storage, read> plans: array<Plans>;
@group(0) @binding(4) var<storage, read_write> hidden: array<Hidden>;
fn project(b: u32, channel: u32, row: u32, offset: u32) -> f32 {
    var sum = weight(channel, row + COLS - 1u);
    for (var col = 0u; col < H; col++) {
        sum += weight(channel, row + col) * states[b][offset + col];
    }
    return sum;
}
fn activate(sum: f32) -> f32 { return tanh(clamp(sum, -10.0, 10.0)); }
@compute @workgroup_size(64)
fn main(@builtin(global_invocation_id) id: vec3u) {
    if (id.x >= CHANNELS * H) { return; }
    let b = id.y;
    let channel = id.x / H;
    let unit = id.x % H;
    let row = unit * COLS;
    let start = channel * HEADS * H + unit;
    var sum = project(b, channel, row, 0u);
    var endpoint = 0.0;
    if (channel >= ONLINE) { endpoint = project(b, channel, row, H); }
    for (var step = 0u; step < STEPS; step++) {
        let col = row + H + step * 4u;
        let w = vec4f(weight(channel, col), weight(channel, col + 1u), weight(channel, col + 2u), weight(channel, col + 3u));
        let index = start + (step + 1u) * H;
        if (channel < ONLINE) {
            // Each online score sees the candidate's own prefix through this action.
            sum += dot(w, plans[b][channel / 2u * STEPS + step]);
            hidden[b][index] = activate(sum);
        } else {
            // Bootstrap an interior interval from the replay prefix followed by
            // the next policy action. Head 1 and head 0 instead start a new plan.
            endpoint += dot(w, plans[b][CANDIDATES * STEPS + step]);
            let continuation = sum + dot(w, plans[b][STEPS + step]);
            hidden[b][index] = activate(select(continuation, endpoint, step == 0u));
            sum += dot(w, plans[b][step]);
        }
    }
    hidden[b][start] = activate(select(sum, endpoint, channel >= ONLINE));
}`,
        cqlValues: constants + networks + `
@group(0) @binding(2) var<storage, read> hidden: array<Hidden>;
@group(0) @binding(3) var<storage, read_write> values: array<Values>;
@compute @workgroup_size(64)
fn main(@builtin(global_invocation_id) id: vec3u) {
    if (id.x >= CHANNELS * HEADS) { return; }
    let channel = id.x / HEADS;
    let row = READOUT + (id.x % HEADS) * (H + 1u);
    var sum = weight(channel, row + H);
    for (var unit = 0u; unit < H; unit++) {
        sum += weight(channel, row + unit) * hidden[id.y][id.x * H + unit];
    }
    values[id.y][id.x] = sum;
}`,
        cqlLoss: constants + `
@group(0) @binding(0) var<storage, read> values: array<Values>;
@group(0) @binding(1) var<storage, read> transition: array<Transition>;
@group(0) @binding(2) var<storage, read> measured: array<PlanRows>;
@group(0) @binding(3) var<storage, read_write> errors: array<Values>;
@compute @workgroup_size(64)
fn main(@builtin(global_invocation_id) id: vec3u) {
    let head = id.x;
    let b = id.y;
    if (head >= HEADS) { return; }
    let count = u32(measured[b][0]);
    if (head > count) {
        for (var c = 0u; c < CHANNELS; c++) { errors[b][c * HEADS + head] = 0.0; }
        return;
    }
    let plan = head == 0u;
    let interval = transition[b][head];
    var nextHead = 0u;
    if (!plan) { nextHead = select(1u, head + 1u, head < count); }
    let next = ONLINE * HEADS + nextHead;
    let nextQ = min(values[b][next], values[b][next + HEADS]);
    let backup = interval.x + interval.y * nextQ;
    let scale = select(0.5 / f32(STEPS), 0.5, plan);

    // Negative derivatives of 0.5 * (Q_data - backup)^2 +
    // alpha * (logsumexp(Q_candidates) - Q_data), separately for each critic.
    for (var q = 0u; q < 2u; q++) {
        let first = q * HEADS + head;
        let replay = values[b][first];
        var maximum = replay;
        for (var p = 1u; p < CANDIDATES; p++) {
            maximum = max(maximum, values[b][first + 2u * p * HEADS]);
        }
        var total = 0.0;
        for (var p = 0u; p < CANDIDATES; p++) {
            total += exp(values[b][first + 2u * p * HEADS] - maximum);
        }
        for (var p = 0u; p < CANDIDATES; p++) {
            let index = first + 2u * p * HEADS;
            let probability = exp(values[b][index] - maximum) / total;
            let td = select(0.0, backup - replay, p == 0u);
            errors[b][index] = scale * (td + ALPHA * (select(0.0, 1.0, p == 0u) - probability));
        }
    }
    // Detached proposals for the critic loss. Only the lower online policy Q
    // contributes to the actor, separately for the plan and each prefix.
    let first = values[b][2u * HEADS + head] <= values[b][3u * HEADS + head];
    errors[b][ONLINE * HEADS + head] = select(0.0, scale, first);
    errors[b][(ONLINE + 1u) * HEADS + head] = select(scale, 0.0, first);
}`,
        cqlDeltas: constants + `
@group(0) @binding(0) var<storage, read> weights: array<f32>;
@group(0) @binding(1) var<storage, read> hidden: array<Hidden>;
@group(0) @binding(2) var<storage, read> errors: array<Values>;
@group(0) @binding(3) var<storage, read_write> deltas: array<Hidden>;
fn delta(b: u32, channel: u32, head: u32, unit: u32) -> f32 {
    let q = channel % 2u;
    let projection = select(channel, 2u + q, channel >= ONLINE);
    let h = hidden[b][(projection * HEADS + head) * H + unit];
    let readout = weights[q * SIZE + READOUT + head * (H + 1u) + unit];
    return errors[b][channel * HEADS + head] * readout * (1.0 - h * h);
}
@compute @workgroup_size(64)
fn main(@builtin(global_invocation_id) id: vec3u) {
    if (id.x >= CHANNELS * H) { return; }
    let channel = id.x / H;
    let unit = id.x % H;
    let start = channel * HEADS * H + unit;
    // Every action affects the plan and all prefixes that contain it.
    var sum = delta(id.y, channel, 0u, unit);
    for (var head = STEPS; head > 0u; head--) {
        sum += delta(id.y, channel, head, unit);
        deltas[id.y][start + head * H] = sum;
    }
    deltas[id.y][start] = sum;
}`,
        cqlCriticGradient: constants + `
@group(0) @binding(0) var<storage, read> states: array<States>;
@group(0) @binding(1) var<storage, read> plans: array<Plans>;
@group(0) @binding(2) var<storage, read> hidden: array<Hidden>;
@group(0) @binding(3) var<storage, read> errors: array<Values>;
@group(0) @binding(4) var<storage, read> deltas: array<Hidden>;
@group(0) @binding(5) var<storage, read_write> gradients: array<f32>;
@group(0) @binding(6) var<storage, read> count: array<u32>;
@compute @workgroup_size(64)
fn main(@builtin(global_invocation_id) id: vec3u) {
    if (id.x >= 2u * SIZE) { return; }
    let q = id.x / SIZE;
    let index = id.x % SIZE;
    var gradient = gradients[id.x];
    for (var b = 0u; b < arrayLength(&count); b++) {
        for (var p = 0u; p < CANDIDATES; p++) {
            let start = (2u * p + q) * HEADS;
            if (index < READOUT) {
                let col = index % COLS;
                var feature = 1.0;
                var head = 0u;
                if (col < H) { feature = states[b][col]; }
                else if (col < COLS - 1u) {
                    let step = (col - H) / 4u;
                    feature = plans[b][p * STEPS + step][(col - H) % 4u];
                    head = step + 1u;
                }
                gradient += deltas[b][(start + head) * H + index / COLS] * feature;
            } else {
                let channel = start + (index - READOUT) / (H + 1u);
                let col = (index - READOUT) % (H + 1u);
                var activation = 1.0;
                if (col < H) { activation = hidden[b][channel * H + col]; }
                gradient += errors[b][channel] * activation;
            }
        }
    }
    gradients[id.x] = gradient;
}`,
        cqlActorGradient: constants + `
@group(0) @binding(0) var<storage, read> weights: array<f32>;
@group(0) @binding(1) var<storage, read> plans: array<Plans>;
@group(0) @binding(2) var<storage, read> deltas: array<Hidden>;
@group(0) @binding(3) var<storage, read_write> control: array<PlanRows>;
@compute @workgroup_size(64)
fn main(@builtin(global_invocation_id) id: vec3u) {
    let step = id.x;
    if (step >= STEPS) { return; }
    let action = plans[id.y][STEPS + step];
    if (action.z + action.w == 0.0) { return; }
    // The reverse scan includes the plan and every prefix containing this action.
    var dq = vec4f(0.0);
    for (var q = 0u; q < 2u; q++) {
        let start = ((ONLINE + q) * HEADS + step + 1u) * H;
        for (var unit = 0u; unit < H; unit++) {
            let col = q * SIZE + unit * COLS + H + step * 4u;
            dq += deltas[id.y][start + unit] * vec4f(weights[col], weights[col + 1u], weights[col + 2u], weights[col + 3u]);
        }
    }
    let row = step * STRIDE;
    let gear = clamp((dq.z - dq.w) * action.z * action.w / TEMP, -LIMIT, LIMIT);
    control[id.y][row] = clamp(dq.x * (1.0 - action.x * action.x), -LIMIT, LIMIT);
    control[id.y][row + 1u] = clamp(dq.y * (1.0 - action.y * action.y), -LIMIT, LIMIT);
    control[id.y][row + 2u] = gear;
    control[id.y][row + 3u] = -gear;
}`,
        cqlEncoderGradient: constants + `
@group(0) @binding(0) var<storage, read> weights: array<f32>;
@group(0) @binding(1) var<storage, read> deltas: array<Hidden>;
@group(0) @binding(2) var<storage, read_write> upstream: array<array<f32, H>>;
@compute @workgroup_size(64)
fn main(@builtin(global_invocation_id) id: vec3u) {
    if (id.x >= H) { return; }
    var sum = 0.0;
    for (var channel = 0u; channel < ONLINE; channel++) {
        for (var unit = 0u; unit < H; unit++) {
            let col = (channel % 2u) * SIZE + unit * COLS + id.x;
            sum += deltas[id.y][channel * HEADS * H + unit] * weights[col];
        }
    }
    upstream[id.y][id.x] += sum;
}`,
    };
}
