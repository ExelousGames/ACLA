import { drivingExplorationSigmas, type DrivingModelConfig } from './driving-model-config';
import { DRIVING_QR_QUANTILES, drivingPlanStepOutputCount, drivingQrCriticWeightCount, drivingQrPlanCriticWeightCount,
    drivingQrStepUnits } from './driving-plan-state';

// Replay, online policy and next policy each supply one plan for all critic pairs.
// The last four fields hold the analog perturbations, reverse probability and log density.
export const QR_SAMPLE_FLOATS = 8;

export function drivingQrSacShaders(config: DrivingModelConfig): Record<string, string> {
    const { learning } = config;
    const constants = `
const H = ${config.network.hiddenUnits}u;
const STEPS = ${config.actions.planTimesSeconds.length}u;
const HEADS = STEPS + 1u;
const STRIDE = ${drivingPlanStepOutputCount(config)}u;
const M = ${DRIVING_QR_QUANTILES}u;
const D = ${drivingQrStepUnits(config)}u;
const UNITS = H + STEPS * D;
const PLAN_SIZE = ${drivingQrPlanCriticWeightCount(config)}u;
const SIZE = ${drivingQrCriticWeightCount(config)}u;
const TEMP = ${learning.shiftTemperature.toExponential()}f;
const ALPHA = ${learning.entropyTemperature.toExponential()}f;
const PLAN_ALPHA = ALPHA / f32(STEPS);
const LIMIT = ${learning.policyGradientLimit.toExponential()}f;
struct Sample {
    action: vec4f,
    perturbation: vec2f,
    reverse: f32,
    logDensity: f32,
}
// Head zero scores the plan. Head k owns an independent MLP for the first k controls.
alias PlanRows = array<f32, STEPS * STRIDE + 1u>;
alias Transition = array<f32, 2u * HEADS + 6u * STEPS>;
alias States = array<f32, 3u * H>;
alias Plans = array<Sample, 3u * STEPS>;
alias Hidden = array<f32, 6u * UNITS>;
alias Values = array<array<f32, 6u * M>, HEADS>;
alias Errors = array<array<f32, 2u * M + 2u>, HEADS>;
alias Deltas = array<f32, 3u * UNITS>;
fn scale(head: u32) -> f32 { return select(0.5 / f32(STEPS), 0.5, head == 0u); }
fn width(head: u32) -> u32 { return select(D, H, head == 0u); }
fn cols(head: u32) -> u32 { return H + select(head, STEPS, head == 0u) * 4u + 1u; }
fn headOf(unit: u32) -> u32 {
    if (unit < H) { return 0u; }
    return 1u + (unit - H) / D;
}
fn firstUnit(head: u32) -> u32 {
    if (head == 0u) { return 0u; }
    return H + (head - 1u) * D;
}
fn firstWeight(head: u32) -> u32 {
    if (head == 0u) { return 0u; }
    // The preceding step networks contain 4 * (1 + ... + head - 1) action columns.
    return PLAN_SIZE + (head - 1u) * (D * (H + 1u + 2u * head) + M * (D + 1u));
}
fn readout(head: u32) -> u32 { return firstWeight(head) + width(head) * cols(head); }
`;
    const inputs = `
fn feature(batch: u32, evaluation: u32, head: u32, col: u32) -> f32 {
    // The plan and first interval restart at the endpoint. Interior targets
    // take one policy action following the replay prefix at the origin.
    let interior = evaluation == 2u && head > 1u;
    if (col < H) {
        let state = select(0u, select(1u, 2u, interior), evaluation == 2u);
        return states[batch][state * H + col];
    }
    if (col == cols(head) - 1u) { return 1.0; }
    let step = (col - H) / 4u;
    let plan = select(evaluation, select(0u, 1u, step + 1u == head), interior);
    return plans[batch][plan * STEPS + step].action[(col - H) % 4u];
}`;
    const critics = `
fn weight(pair: u32, index: u32) -> f32 {
    let offset = (pair % 2u) * SIZE + index;
    if (pair >= 4u) { return targets[offset]; }
    return weights[offset];
}`;
    return {
        qrSample: constants + `
@group(0) @binding(0) var<storage, read> outputs: array<PlanRows>;
@group(0) @binding(1) var<storage, read> nextOutputs: array<PlanRows>;
@group(0) @binding(2) var<storage, read> logStds: array<f32>;
@group(0) @binding(3) var<storage, read> measured: array<PlanRows>;
@group(0) @binding(4) var<storage, read> transition: array<Transition>;
@group(0) @binding(5) var<storage, read_write> plans: array<Plans>;
const OFFSETS = vec2f(${drivingExplorationSigmas(config).map(sigma => Math.log(sigma / 0.05).toExponential() + 'f').join(', ')});
fn output(batch: u32, next: bool, row: u32) -> f32 {
    if (next) { return nextOutputs[batch][row]; }
    return outputs[batch][row];
}
@compute @workgroup_size(64)
fn main(@builtin(global_invocation_id) id: vec3u) {
    let step = id.x;
    if (step >= STEPS) { return; }
    let row = step * STRIDE;
    // Zero padding has no direction bit and cannot be confused with a measured action.
    plans[id.y][step].action = vec4f(0.0);
    if (step < u32(measured[id.y][0])) {
        plans[id.y][step].action = vec4f(measured[id.y][row+1u], measured[id.y][row+2u],
            measured[id.y][row+3u], measured[id.y][row+4u]);
    }
    for (var k = 0u; k < 2u; k++) {
        let next = k == 1u;
        let index = (1u + k) * STEPS + step;
        plans[id.y][index] = Sample(vec4f(0.0), vec2f(0.0), 0.0, 0.0);
        if (!next && step >= u32(measured[id.y][0])) { continue; }
        let base = 2u * HEADS + (k * STEPS + step) * 3u;
        var logDensity = 0.0;
        for (var axis = 0u; axis < 2u; axis++) {
            let noise = transition[id.y][base + axis];
            let logStd = clamp(logStds[step * 2u + axis], -7.0, 1.0) + OFFSETS[axis];
            let perturbation = exp(logStd) * noise;
            let latent = output(id.y, next, row + axis) + perturbation;
            plans[id.y][index].perturbation[axis] = perturbation;
            plans[id.y][index].action[axis] = tanh(clamp(latent, -10.0, 10.0));
            let magnitude = abs(latent);
            logDensity += -0.5 * noise * noise - logStd - 0.9189385332
                - 2.0 * (0.6931471806 - magnitude - log(1.0 + exp(-2.0 * magnitude)));
        }
        let p = 1.0 / (1.0 + exp(clamp((output(id.y, next, row+3u) - output(id.y, next, row+2u)) / TEMP, -80.0, 80.0)));
        let reverse = transition[id.y][base + 2u] < p;
        plans[id.y][index].action.z = select(0.0, 1.0, reverse);
        plans[id.y][index].action.w = select(1.0, 0.0, reverse);
        plans[id.y][index].reverse = p;
        plans[id.y][index].logDensity = logDensity + log(max(1e-30, select(1.0 - p, p, reverse)));
    }
}`,
        qrHidden: constants + `
@group(0) @binding(0) var<storage, read> weights: array<f32>;
@group(0) @binding(1) var<storage, read> targets: array<f32>;
@group(0) @binding(2) var<storage, read> states: array<States>;
@group(0) @binding(3) var<storage, read> plans: array<Plans>;
@group(0) @binding(4) var<storage, read_write> hidden: array<Hidden>;
${inputs}
${critics}
@compute @workgroup_size(64)
fn main(@builtin(global_invocation_id) id: vec3u) {
    if (id.x >= 6u * UNITS) { return; }
    let pair = id.x / UNITS;
    let unit = id.x % UNITS;
    let head = headOf(unit);
    let row = firstWeight(head) + (unit - firstUnit(head)) * cols(head);
    var sum = 0.0;
    for (var col = 0u; col < cols(head); col++) {
        sum += weight(pair, row + col) * feature(id.y, pair / 2u, head, col);
    }
    hidden[id.y][id.x] = tanh(clamp(sum, -10.0, 10.0));
}`,
        qrValues: constants + `
@group(0) @binding(0) var<storage, read> weights: array<f32>;
@group(0) @binding(1) var<storage, read> targets: array<f32>;
@group(0) @binding(2) var<storage, read> hidden: array<Hidden>;
@group(0) @binding(3) var<storage, read_write> values: array<Values>;
${critics}
@compute @workgroup_size(64)
fn main(@builtin(global_invocation_id) id: vec3u) {
    let head = id.x / (6u * M);
    if (head >= HEADS) { return; }
    let pair = (id.x / M) % 6u;
    let row = readout(head) + (id.x % M) * (width(head) + 1u);
    var value = weight(pair, row + width(head));
    let offset = pair * UNITS + firstUnit(head);
    for (var unit = 0u; unit < width(head); unit++) {
        value += weight(pair, row + unit) * hidden[id.y][offset + unit];
    }
    values[id.y][head][pair * M + id.x % M] = value;
}`,
        qrLoss: constants + `
@group(0) @binding(0) var<storage, read> values: array<Values>;
@group(0) @binding(1) var<storage, read> plans: array<Plans>;
@group(0) @binding(2) var<storage, read> transition: array<Transition>;
@group(0) @binding(3) var<storage, read_write> errors: array<Errors>;
@group(0) @binding(4) var<storage, read> measured: array<PlanRows>;
fn mean(batch: u32, head: u32, pair: u32) -> f32 {
    var sum = 0.0;
    for (var i = 0u; i < M; i++) { sum += values[batch][head][pair * M + i]; }
    return sum / f32(M);
}
// One workgroup per return. Both twins regress against the same 32 target quantiles.
var<workgroup> backups: array<f32, M>;
@compute @workgroup_size(2u * M)
fn main(@builtin(workgroup_id) group: vec3u, @builtin(local_invocation_index) index: u32) {
    let head = group.x;
    let b = group.y;
    let count = u32(measured[b][0]);
    if (head > count) {
        errors[b][head][index] = 0.0;
        if (index < 2u) { errors[b][head][2u * M + index] = 0.0; }
        return;
    }
    if (index == 0u) {
        let first = mean(b, head, 2u); let second = mean(b, head, 3u);
        errors[b][head][2u * M] = select(0.0, 1.0, second < first);
        // The replay prefix is independent of the policy sample, so it is a valid score baseline.
        let baseline = min(mean(b, head, 0u), mean(b, head, 1u));
        errors[b][head][2u * M + 1u] = scale(head) * (min(first, second) - baseline);
    }
    if (index < M) {
        var nextHead = 0u;
        var logDensity = 0.0;
        if (head == 0u) {
            for (var step = 0u; step < STEPS; step++) { logDensity += plans[b][2u * STEPS + step].logDensity; }
            logDensity /= f32(STEPS);
        } else if (head < count) {
            nextHead = head + 1u;
            logDensity = plans[b][STEPS + head].logDensity;
        } else {
            nextHead = 1u;
            logDensity = plans[b][2u * STEPS].logDensity;
        }
        // Select one whole distribution by its mean, never mix individual quantiles.
        let lower = select(4u, 5u, mean(b, nextHead, 5u) < mean(b, nextHead, 4u));
        let next = values[b][nextHead][lower * M + index] - ALPHA * logDensity;
        backups[index] = transition[b][2u * head] + transition[b][2u * head + 1u] * next;
    }
    workgroupBarrier();
    let tau = (f32(index % M) + 0.5) / f32(M);
    var gradient = 0.0;
    for (var i = 0u; i < M; i++) {
        let residual = backups[i] - values[b][head][index];
        gradient += select(tau, 1.0 - tau, residual < 0.0) * clamp(residual, -1.0, 1.0);
    }
    errors[b][head][index] = scale(head) * gradient / f32(M * M);
}`,
        qrDeltas: constants + `
@group(0) @binding(0) var<storage, read> weights: array<f32>;
@group(0) @binding(1) var<storage, read> hidden: array<Hidden>;
@group(0) @binding(2) var<storage, read> errors: array<Errors>;
@group(0) @binding(3) var<storage, read_write> deltas: array<Deltas>;
@group(0) @binding(4) var<storage, read> measured: array<PlanRows>;
@compute @workgroup_size(64)
fn main(@builtin(global_invocation_id) id: vec3u) {
    if (id.x >= 3u * UNITS) { return; }
    let slot = id.x % UNITS;
    let head = headOf(slot);
    if (head > u32(measured[id.y][0])) {
        deltas[id.y][id.x] = 0.0;
        return;
    }
    let actor = id.x >= 2u * UNITS;
    let critic = select(id.x / UNITS, u32(errors[id.y][head][2u * M]), actor);
    let h = hidden[id.y][select(critic, 2u + critic, actor) * UNITS + slot];
    let col = critic * SIZE + readout(head) + slot - firstUnit(head);
    var sum = 0.0;
    for (var j = 0u; j < M; j++) {
        let g = select(errors[id.y][head][critic * M + j], scale(head) / f32(M), actor);
        sum += g * weights[col + j * (width(head) + 1u)];
    }
    deltas[id.y][id.x] = sum * (1.0 - h * h);
}`,
        qrCriticGradient: constants + `
@group(0) @binding(0) var<storage, read> states: array<States>;
@group(0) @binding(1) var<storage, read> plans: array<Plans>;
@group(0) @binding(2) var<storage, read> hidden: array<Hidden>;
@group(0) @binding(3) var<storage, read> errors: array<Errors>;
@group(0) @binding(4) var<storage, read> deltas: array<Deltas>;
@group(0) @binding(5) var<storage, read_write> gradients: array<f32>;
@group(0) @binding(6) var<storage, read> count: array<u32>;
${inputs}
@compute @workgroup_size(64)
fn main(@builtin(global_invocation_id) id: vec3u, @builtin(num_workgroups) groups: vec3u) {
    let critic = id.y / HEADS;
    let head = id.y % HEADS;
    let start = critic * SIZE + firstWeight(head);
    let units = critic * UNITS + firstUnit(head);
    let projection = width(head) * cols(head);
    let size = projection + M * (width(head) + 1u);
    // One invocation owns each parameter and sums examples in training order.
    for (var index = id.x; index < size; index += groups.x * 64u) {
        var gradient = gradients[start + index];
        for (var b = 0u; b < arrayLength(&count); b++) {
            if (index < projection) {
                gradient += deltas[b][units + index / cols(head)] * feature(b, 0u, head, index % cols(head));
            } else {
                let col = (index - projection) % (width(head) + 1u);
                var activation = 1.0;
                if (col < width(head)) { activation = hidden[b][units + col]; }
                let j = (index - projection) / (width(head) + 1u);
                gradient += errors[b][head][critic * M + j] * activation;
            }
        }
        gradients[start + index] = gradient;
    }
}`,
        qrActorGradient: constants + `
@group(0) @binding(0) var<storage, read> weights: array<f32>;
@group(0) @binding(1) var<storage, read> plans: array<Plans>;
@group(0) @binding(2) var<storage, read> errors: array<Errors>;
@group(0) @binding(3) var<storage, read> deltas: array<Deltas>;
@group(0) @binding(4) var<storage, read_write> control: array<PlanRows>;
@group(0) @binding(5) var<storage, read_write> spread: array<array<vec2f, STEPS>>;
@compute @workgroup_size(64)
fn main(@builtin(global_invocation_id) id: vec3u) {
    let step = id.x;
    let batch = id.y;
    if (step >= STEPS) { return; }
    let sample = plans[batch][STEPS + step];
    if (sample.action.z + sample.action.w == 0.0) {
        spread[batch][step] = vec2f(0.0);
        return;
    }
    let row = step * STRIDE;
    var dq = vec2f(0.0);
    var advantage = 0.0;
    // This action affects the full plan and every prefix that includes it.
    for (var head = 0u; head < HEADS; head++) {
        if (head > 0u && head <= step) { continue; }
        let critic = u32(errors[batch][head][2u * M]);
        let start = critic * SIZE + firstWeight(head) + H + step * 4u;
        for (var unit = 0u; unit < width(head); unit++) {
            let col = start + unit * cols(head);
            let delta = deltas[batch][2u * UNITS + firstUnit(head) + unit];
            dq += delta * vec2f(weights[col], weights[col + 1u]);
        }
        advantage += errors[batch][head][2u * M + 1u];
    }
    for (var axis = 0u; axis < 2u; axis++) {
        let a = sample.action[axis];
        let g = dq[axis] * (1.0 - a * a) - PLAN_ALPHA * 2.0 * a;
        control[batch][row + axis] = clamp(g, -LIMIT, LIMIT);
        spread[batch][step][axis] = clamp(g * sample.perturbation[axis] + PLAN_ALPHA, -LIMIT, LIMIT);
    }
    let p = sample.reverse;
    let entropy = p * (1.0 - p) * log(max(1e-30, 1.0 - p) / max(1e-30, p));
    let gear = clamp(((sample.action.z - p) * advantage + PLAN_ALPHA * entropy) / TEMP, -LIMIT, LIMIT);
    control[batch][row + 2u] = gear;
    control[batch][row + 3u] = -gear;
}`,
        qrEncoderGradient: constants + `
@group(0) @binding(0) var<storage, read> weights: array<f32>;
@group(0) @binding(1) var<storage, read> deltas: array<Deltas>;
@group(0) @binding(2) var<storage, read_write> upstream: array<array<f32, H>>;
@compute @workgroup_size(64)
fn main(@builtin(global_invocation_id) id: vec3u) {
    if (id.x >= H) { return; }
    var sum = 0.0;
    for (var q = 0u; q < 2u; q++) {
        for (var head = 0u; head < HEADS; head++) {
            let col = q * SIZE + firstWeight(head) + id.x;
            let start = q * UNITS + firstUnit(head);
            for (var unit = 0u; unit < width(head); unit++) {
                sum += deltas[id.y][start + unit] * weights[col + unit * cols(head)];
            }
        }
    }
    upstream[id.y][id.x] += sum;
}`,
    };
}
