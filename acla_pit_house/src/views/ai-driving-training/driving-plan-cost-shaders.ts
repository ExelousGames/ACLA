import { CONTROL_CHANGE_REFERENCE_MS } from './driving-control-changes';
import type { DrivingModelConfig } from './driving-model-config';
import { DRIVING_REWARD as r } from './driving-reward-settings';

/** Differentiate drivingPlanCosts once per policy plan, outside all critic heads.
 * Each lane follows the same movement boundaries, accumulating only its own
 * partial derivatives. Index zero is the observation, followed by controls 1 through count. */
export function drivingPlanCostShader(config: DrivingModelConfig, method: 'qr-sac' | 'iql') {
    const qr = method === 'qr-sac';
    const binding = qr ? 6 : 4;
    return `
struct CostOrigin { pedal: f32, steering: f32, count: f32, overlapRate: f32, reverseCosts: array<f32, STEPS> }
@group(0) @binding(${binding}) var<storage, read> origins: array<CostOrigin>;
// Per-interval duration in milliseconds and discount from the plan origin.
@group(0) @binding(${binding + 1}) var<storage, read> timing: array<vec2f>;
const FIRST = ${config.observation.features.includes('controls') ? 1 : 2}u;
const REFERENCE_MS = ${CONTROL_CHANGE_REFERENCE_MS}.0;
const REVERSAL_WINDOW_MS = ${r.pedalReversalWindowMs}.0;

// Differentiate the expected discounted cost C * P(reverse) even when QR-SAC sampled forward.
fn reverseLogitCostGradient(b: u32, step: u32, p: f32) -> f32 {
    return origins[b].reverseCosts[step] * p * (1.0 - p) / TEMP;
}

fn command(b: u32, i: u32) -> vec2f {
    if (i == 0u) { return vec2f(origins[b].pedal, origins[b].steering); }
    return ${qr ? 'plans[b][STEPS + i - 1u].action.xy' : 'policy[b][i - 1u].xy'};
}

fn indicator(i: u32, k: u32) -> f32 { return select(0.0, 1.0, i == k); }

fn planCostGradient(b: u32, k: u32) -> vec2f {
    var g = vec2f(0.0);
    var runStart = FIRST - 1u;
    var runEnd = runStart;
    var direction = 0.0;
    var lastTurn = 0.0;
    var reversals = 0.0;
    var durationMs = 0.0;
    var pedalDirection = 0.0;
    var sinceReversal = REVERSAL_WINDOW_MS;
    var pedalRun = 0.0;
    for (var i = FIRST; i <= u32(origins[b].count); i++) {
        let t = timing[i - 1u];
        durationMs += t.x;
        let delta = command(b, i) - command(b, i - 1u);

        // Charge the endpoints of the preceding steering run on interruption.
        let turn = sign(delta.y);
        if (turn != 0.0) {
            if (turn * lastTurn < 0.0) { reversals += 1.0; }
            lastTurn = turn;
            if (turn != direction) {
                let travel = command(b, runEnd).y - command(b, runStart).y;
                g.y += 2.0 * t.y * ${r.steeringChangeWeight} * travel * (indicator(runEnd, k) - indicator(runStart, k));
                runStart = i - 1u;
            }
            runEnd = i;
        }
        direction = turn;

        sinceReversal += t.x;
        let pedal = sign(delta.x);
        if (pedal != 0.0) {
            if (pedal == -pedalDirection) {
                if (sinceReversal < REVERSAL_WINDOW_MS) {
                    g.x += t.y * ${r.pedalChangeWeight} * pedalRun;
                }
                sinceReversal = 0.0;
                pedalRun = 0.0;
            }
            pedalDirection = pedal;
            let edge = indicator(i, k) - indicator(i - 1u, k);
            pedalRun += 2.0 * delta.x * edge * REFERENCE_MS / t.x;
        }
    }
    // The reversal count is constant within each pattern of steering directions.
    // Apply the plan's frequency multiplier once to the steering derivative.
    if (durationMs > 0.0) { g.y *= 1.0 + reversals * REFERENCE_MS / durationMs; }
    // Differentiate |pedal| * |steering| once per step, independent of movement and reversals.
    let action = command(b, k);
    let interval = timing[k - 1u];
    let overlap = origins[b].overlapRate * interval.x * interval.y / 1000.0;
    return g + overlap * sign(action) * abs(action.yx);
}`;
}
