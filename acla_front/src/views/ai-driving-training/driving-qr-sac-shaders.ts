import { drivingExplorationSigmas, type DrivingModelConfig } from './driving-model-config';
import { DRIVING_QR_QUANTILES, drivingPlanStepOutputCount } from './driving-plan-state';

// Replay, online policy and next policy each supply one whole plan to two critics.
// The last four fields hold the analog perturbations, reverse probability and log density.
export const QR_SAMPLE_FLOATS = 8;

export function drivingQrSacShaders(config: DrivingModelConfig): Record<string, string> {
    const { learning } = config;
    const constants = `
const H = ${config.network.hiddenUnits}u;
const STEPS = ${config.actions.planTimesSeconds.length}u;
const STRIDE = ${drivingPlanStepOutputCount(config)}u;
const M = ${DRIVING_QR_QUANTILES}u;
const COLS = H + STEPS * 4u + 1u;
const READOUT = H * COLS;
const SIZE = READOUT + M * (H + 1u);
const TEMP = ${learning.shiftTemperature.toExponential()}f;
const ALPHA = ${learning.entropyTemperature.toExponential()}f / f32(STEPS);
const LIMIT = ${learning.policyGradientLimit.toExponential()}f;
struct Sample {
    action: vec4f,
    perturbation: vec2f,
    reverse: f32,
    logDensity: f32,
}
// Each row holds one training example, including all timesteps and both critics.
alias PlanRows = array<f32, STEPS * STRIDE + 1u>;
alias Transition = array<f32, 2u + 6u * STEPS>;
alias States = array<f32, 2u * H>;
alias Plans = array<Sample, 3u * STEPS>;
alias Hidden = array<f32, 6u * H>;
alias Values = array<f32, 6u * M>;
alias Errors = array<f32, 2u * M + 2u>;
alias Deltas = array<f32, 3u * H>;
`;
    const inputs = `
fn feature(batch: u32, evaluation: u32, col: u32) -> f32 {
    if (col < H) { return states[batch][select(0u, H, evaluation == 2u) + col]; }
    if (col == COLS - 1u) { return 1.0; }
    return plans[batch][evaluation * STEPS + (col - H) / 4u].action[(col - H) % 4u];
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
        let base = 2u + (k * STEPS + step) * 3u;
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
    if (id.x >= 6u * H) { return; }
    let pair = id.x / H;
    var sum = 0.0;
    for (var col = 0u; col < COLS; col++) {
        sum += weight(pair, (id.x % H) * COLS + col) * feature(id.y, pair / 2u, col);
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
    if (id.x >= 6u * M) { return; }
    let pair = id.x / M;
    let row = READOUT + (id.x % M) * (H + 1u);
    var value = weight(pair, row + H);
    for (var unit = 0u; unit < H; unit++) {
        value += weight(pair, row + unit) * hidden[id.y][pair * H + unit];
    }
    values[id.y][id.x] = value;
}`,
        qrLoss: constants + `
@group(0) @binding(0) var<storage, read> values: array<Values>;
@group(0) @binding(1) var<storage, read> plans: array<Plans>;
@group(0) @binding(2) var<storage, read> transition: array<Transition>;
@group(0) @binding(3) var<storage, read_write> errors: array<Errors>;
fn mean(batch: u32, pair: u32) -> f32 {
    var sum = 0.0;
    for (var i = 0u; i < M; i++) { sum += values[batch][pair * M + i]; }
    return sum / f32(M);
}
@compute @workgroup_size(64)
fn main(@builtin(global_invocation_id) id: vec3u) {
    if (id.x >= 2u * M) { return; }
    if (id.x == 0u) {
        let first = mean(id.y, 2u); let second = mean(id.y, 3u);
        errors[id.y][2u * M] = select(0.0, 1.0, second < first);
        // The replay plan is independent of the current policy sample, so it is a valid score baseline.
        errors[id.y][2u * M + 1u] = min(first, second) - min(mean(id.y, 0u), mean(id.y, 1u));
    }
    // Select one whole distribution by its mean, never mix individual quantiles.
    let offset = select(4u, 5u, mean(id.y, 5u) < mean(id.y, 4u)) * M;
    var logDensity = 0.0;
    for (var step = 0u; step < STEPS; step++) { logDensity += plans[id.y][2u * STEPS + step].logDensity; }
    let tau = (f32(id.x % M) + 0.5) / f32(M);
    var gradient = 0.0;
    for (var i = 0u; i < M; i++) {
        let backup = transition[id.y][0] + transition[id.y][1] * (values[id.y][offset + i] - ALPHA * logDensity);
        let residual = backup - values[id.y][id.x];
        gradient += select(tau, 1.0 - tau, residual < 0.0) * clamp(residual, -1.0, 1.0);
    }
    errors[id.y][id.x] = gradient / f32(M * M);
}`,
        qrDeltas: constants + `
@group(0) @binding(0) var<storage, read> weights: array<f32>;
@group(0) @binding(1) var<storage, read> hidden: array<Hidden>;
@group(0) @binding(2) var<storage, read> errors: array<Errors>;
@group(0) @binding(3) var<storage, read_write> deltas: array<Deltas>;
@compute @workgroup_size(64)
fn main(@builtin(global_invocation_id) id: vec3u) {
    if (id.x >= 3u * H) { return; }
    let actor = id.x >= 2u * H;
    let critic = select(id.x / H, u32(errors[id.y][2u * M]), actor);
    let unit = id.x % H;
    let h = hidden[id.y][select(critic, 2u + critic, actor) * H + unit];
    var sum = 0.0;
    for (var j = 0u; j < M; j++) {
        let g = select(errors[id.y][critic * M + j], 1.0 / f32(M), actor);
        sum += g * weights[critic * SIZE + READOUT + j * (H + 1u) + unit];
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
fn main(@builtin(global_invocation_id) id: vec3u) {
    if (id.x >= 2u * SIZE) { return; }
    let critic = id.x / SIZE;
    let index = id.x % SIZE;
    // One invocation owns each shared parameter and sums examples in training order.
    var gradient = gradients[id.x];
    for (var b = 0u; b < arrayLength(&count); b++) {
        if (index < READOUT) {
            gradient += deltas[b][critic * H + index / COLS] * feature(b, 0u, index % COLS);
        } else {
            let col = (index - READOUT) % (H + 1u);
            var activation = 1.0;
            if (col < H) { activation = hidden[b][critic * H + col]; }
            gradient += errors[b][critic * M + (index - READOUT) / (H + 1u)] * activation;
        }
    }
    gradients[id.x] = gradient;
}`,
        qrActorGradient: constants + `
@group(0) @binding(0) var<storage, read> weights: array<f32>;
@group(0) @binding(1) var<storage, read> plans: array<Plans>;
@group(0) @binding(2) var<storage, read> errors: array<Errors>;
@group(0) @binding(3) var<storage, read> deltas: array<Deltas>;
@group(0) @binding(4) var<storage, read_write> control: array<PlanRows>;
@group(0) @binding(5) var<storage, read_write> spread: array<f32>;
@group(0) @binding(6) var<storage, read> count: array<u32>;
fn actorGradient(batch: u32, step: u32) {
    let sample = plans[batch][STEPS + step];
    if (sample.action.z + sample.action.w == 0.0) { return; }
    let row = step * STRIDE;
    let critic = u32(errors[batch][2u * M]);
    for (var axis = 0u; axis < 2u; axis++) {
        var dq = 0.0;
        for (var unit = 0u; unit < H; unit++) {
            dq += deltas[batch][2u * H + unit] * weights[critic * SIZE + unit * COLS + H + step * 4u + axis];
        }
        let a = sample.action[axis];
        let g = dq * (1.0 - a * a) - ALPHA * 2.0 * a;
        control[batch][row + axis] = clamp(g, -LIMIT, LIMIT);
        spread[step * 2u + axis] += clamp(g * sample.perturbation[axis] + ALPHA, -LIMIT, LIMIT);
    }
    let p = sample.reverse;
    let entropy = p * (1.0 - p) * log(max(1e-30, 1.0 - p) / max(1e-30, p));
    let gear = clamp(((sample.action.z - p) * errors[batch][2u * M + 1u] + ALPHA * entropy) / TEMP, -LIMIT, LIMIT);
    control[batch][row + 2u] = gear;
    control[batch][row + 3u] = -gear;
}
@compute @workgroup_size(64)
fn main(@builtin(global_invocation_id) id: vec3u) {
    if (id.x >= STEPS) { return; }
    // All examples at this step contribute to the same two spread gradients.
    for (var b = 0u; b < arrayLength(&count); b++) { actorGradient(b, id.x); }
}`,
        qrEncoderGradient: constants + `
@group(0) @binding(0) var<storage, read> weights: array<f32>;
@group(0) @binding(1) var<storage, read> deltas: array<Deltas>;
@group(0) @binding(2) var<storage, read_write> upstream: array<array<f32, H>>;
@compute @workgroup_size(64)
fn main(@builtin(global_invocation_id) id: vec3u) {
    if (id.x >= H) { return; }
    var sum = 0.0;
    for (var i = 0u; i < 2u * H; i++) {
        sum += deltas[id.y][i] * weights[(i / H) * SIZE + (i % H) * COLS + id.x];
    }
    upstream[id.y][id.x] += sum;
}`,
    };
}
