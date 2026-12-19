// Synthetic matched-start test. Run with Node from the checkout. No model export.
'use strict';
const fs = require('node:fs'), path = require('node:path'), assert = require('node:assert/strict');
const ts = require('typescript');
const root = path.resolve(__dirname, '../../../src');
const src = new Map();
function load(id) {
    if (id === 'contexts/DesktopGameContext') return { isDesktopGame: g => ['acc', 'iracing'].includes(g) };
    if (src.has(id)) return src.get(id).exports;
    const file = ['.ts', '.tsx', '.js', '.json'].map(ext => path.join(root, id + ext)).find(fs.existsSync);
    if (!file) return require(id);
    if (file.endsWith('.json')) return require(file);
    const mod = { exports: {} };
    src.set(id, mod);
    const js = ts.transpileModule(fs.readFileSync(file, 'utf8'), { compilerOptions: {
        module: ts.ModuleKind.CommonJS, target: ts.ScriptTarget.ES2020, esModuleInterop: true
    } }).outputText;
    const fromHere = child => load((child.startsWith('.') ?
        path.posix.normalize(path.posix.join(path.posix.dirname(id), child)) : child).replace(/\.json$/, ''));
    new Function('require', 'module', 'exports', js)(fromHere, mod, mod.exports);
    return mod.exports;
}
const training = name => load('views/ai-driving-training/' + name);
const { drivingReward } = training('driving-observation');
const { DrivingBlockedMotionMonitor } = training('driving-blocked-motion');
const { DrivingControlChanges } = training('driving-control-changes');
const { recordedForecastTimes } = training('driving-model-config');
const checkpoint = process.argv.slice(2).find(arg => !arg.startsWith('--')) || 'F:/self driving model training/kestrel-self-driving-model-v0.4.4.0-IQL.json';
const logged = process.argv.includes('--logged-only');
const { configuration: config } = JSON.parse(fs.readFileSync(checkpoint, 'utf8'));
const times = recordedForecastTimes(config);
assert.equal(times.length, 51);
times.forEach((t, i) => assert(Math.abs(t - 0.1 * (i + 1)) < 1e-6));
const gamma = config.learning.discount ** (0.1 / config.learning.discountIntervalSeconds);
const reverseSteps = [0, 5, 9, 13, 17, 21];
const plans = reverseSteps.map(n => times.map((_, i) => {
    const f = i - (n ? n + 6 : 0);
    if (i < n) return { gear: -1, throttle: 0.8, brake: 0, steering: 0 };
    if (f < 0) return { gear: -1, throttle: 0, brake: 0.8, steering: 0 };
    return { gear: 1, throttle: 0.8, brake: 0, steering: f < 15 ? 0.9 : f < 21 ? -0.9 : 0 };
}));
const sum = a => a.reduce((s, x) => s + x, 0);
function rollout(start, plan) {
    const { gap, width, target } = start;
    const reference = {points: [{position: 0, speed: target}, {position: 1, speed: target}],
        targetSpeeds: () => [target, target]};
    const blocked = new DrivingBlockedMotionMonitor(), changes = new DrivingControlChanges();
    let speed = 0, heading = 0, remaining = gap, clearance = width, hit = false, passed = false;
    function sample(i, control, yawRate) {
        const { gear, ...controls } = control;
        return {measuredAt: i * 100, capturedAt: i * 100, session: 'synthetic', context: {game:'acc'},
            offTrack: false, aggression: config.aggression, reference, gear, controls, yawRate,
            normalizedPosition: 0.5 + (gap - remaining) / 5800,
            speed: 3.6 * Math.abs(speed), localVelocity: [0, speed, 0]};
    }
    let prev = sample(0, {gear: 1, throttle: 0, brake: 0, steering: 0}, 0);
    blocked.observe(prev);
    const rewards = [], penalties = [];
    for (const control of plan) {
        const old = speed;
        if (!hit) {
            if (control.brake) speed = Math.min(0, speed + 0.1 * 6.25 * control.brake);
            else speed = control.gear === -1 ? Math.max(-3, speed - 0.1 * 3.125 * control.throttle)
                : Math.min(10, speed + 0.1 * 3.75 * control.throttle);
        }
        // Relative gap to an obstacle. A point bicycle must pass its open right edge.
        const pathLength = (speed + old) * 0.05;
        const turn = pathLength * Math.tan(0.55 * control.steering) / 2.6;
        const advance = pathLength * Math.cos(heading + turn / 2);
        const offset = pathLength * Math.sin(heading + turn / 2);
        const fraction = !passed && !hit && advance >= remaining ? remaining / advance : 1;
        clearance -= fraction * offset;
        if (!passed && !hit && advance >= remaining) {
            hit = clearance > 0;
            passed = !hit;
        }
        remaining -= hit ? fraction * advance : advance;
        if (hit) speed = 0;
        heading += fraction * turn;
        const obs = sample(rewards.length + 1, control, hit ? 0 : 10 * turn);
        blocked.observe(obs);
        const cost = changes.record(prev.controls, obs.controls, 100, config.reward.pedalReversalWindowMs);
        const r = drivingReward(prev, obs, config, undefined, cost, blocked.penaltyBetween(prev.measuredAt, obs.measuredAt));
        rewards.push(r.total);
        penalties.push(-sum([r.timing, r.progress, r.impact, r.blockedMotion.vertical, r.blockedMotion.horizontal,
            r.offTrack, r.steeringChange, r.pedalChange].map(x => Math.min(0, x))));
        prev = obs;
    }
    const discounted = rewards.map((r, i) => r * gamma ** i);
    return { rewards, penalties, passed: +passed, hit: +hit,
        near: sum(rewards.slice(0, 7)), late: sum(rewards.slice(31)), latePenalty: sum(penalties.slice(31)),
        total: sum(rewards), discounted: sum(discounted),
        objectives: [sum(discounted.slice(0, 7)), sum(discounted), sum(discounted) + sum(discounted.slice(31)), sum(discounted.slice(31))] };
}
function generator(seed) {
    return () => ((seed = (Math.imul(seed, 1664525) + 1013904223) >>> 0) / 4294967296);
}
function starts(count, seed) {
    const random = generator(seed);
    const uniform = (a, b) => a + (b - a) * random();
    return Array.from({length: count}, (_, index) => {
        const gap = uniform(1.15, 5.8), width = uniform(0.65, 1.55), target = uniform(30, 55);
        // Synthetic current depth/edge observations, with noise. Never expose true geometry or outcomes.
        const input = [gap + uniform(-0.2, 0.2), width + uniform(-0.12, 0.12), target];
        return {index, input, gap, width, target};
    });
}
const train = starts(1600, 70291), test = starts(800, 891520);
// Nonparametric Monte Carlo value regression, one output per fixed complete plan.
const logDraw = generator(72301);
const memory = train.map(s => {
    const assigned = Math.floor(plans.length * logDraw());
    return {input: s.input, values: plans.map((p,i) => logged && i !== assigned ? null : rollout(s, p).objectives)};
});
function predict([g, w, speed]) {
    const distance = ([a, b, c]) => ((a - g)/0.5)**2 + ((b - w)/0.25)**2 + ((c - speed)/20)**2;
    const sorted = memory.map(row => [distance(row.input), row.values]).sort((a,b) => a[0] - b[0]);
    // With only one observation per start, use fewer neighbors per plan to limit the increase in radius.
    const neighbors = plans.map((_, p) => sorted.filter(([,v]) => v[p]).slice(0, logged ? 6 : 24));
    return [0,1,2,3].map(j => {
        const estimates = plans.map((_, p) => sum(neighbors[p].map(([, v]) => v[p][j])) / neighbors[p].length);
        return estimates.indexOf(Math.max(...estimates));
    });
}
const names = ['near_0.7s','all_5.1s','double_last_2s','last_2s_only','always_forward','oracle_full'];
const decisions = [], curves = [];
for (const s of test) {
    const choices = predict(s.input);
    const outcomes = plans.map(p => rollout(s, p));
    assert(outcomes.some(out => out.passed));
    const returns = outcomes.map(r => r.discounted);
    const oracle = returns.indexOf(Math.max(...returns));
    const group = outcomes[0].passed ? 'forward_clear' : 'reverse_needed';
    choices.push(0, oracle);
    choices.forEach((p, j) => {
        const r = outcomes[p];
        decisions.push({start:s.index, group, method:names[j], observed_gap:s.input[0], observed_width:s.input[1],
            target_kmh:s.input[2], reverse_steps:reverseSteps[p], reversed:+(p > 0), cleared:r.passed,
            contact:r.hit, near_reward:r.near, late_reward:r.late, late_penalty:r.latePenalty, total_reward:r.total,
            discounted_return:r.discounted, regret:returns[oracle]-r.discounted, best_plan:+(oracle === p),
            costly_win:+(r.near < outcomes[0].near && r.late > outcomes[0].late && r.discounted > outcomes[0].discounted)});
        curves.push({group, method:names[j], rewards:r.rewards, penalties:r.penalties});
    });
}
const summary = [], steps = [];
function mean(rows, fn) { return sum(rows.map(fn)) / rows.length; }
for (const group of ['all','reverse_needed','forward_clear']) for (const method of names) {
    const match = d => (group === 'all' || d.group === group) && d.method === method;
    const rows = decisions.filter(match), paths = curves.filter(match);
    const row = {group,method,starts:rows.length};
    for (const key of Object.keys(decisions[0]).slice(6)) row[key] = mean(rows, d => d[key]);
    summary.push(row);
    times.forEach((time, i) => {
        const reward = mean(paths, r => r.rewards[i]);
        const penalty = mean(paths, r => r.penalties[i]);
        steps.push({group, method, step:i+1, time, reward, penalty, cumulative:mean(paths, r => sum(r.rewards.slice(0,i+1)))});
    });
}
function csv(file, rows) {
    const columns = Object.keys(rows[0]);
    fs.writeFileSync(path.join(__dirname,(logged ? 'logged-' : '')+file), [columns.join(','),...rows.map(row =>
        columns.map(k => typeof row[k] === 'number' ? +row[k].toFixed(7) : row[k]).join(','))].join('\n') + '\n');
}
csv('summary.csv', summary);
csv('decisions.csv', decisions);
csv('steps.csv', steps);
console.table(summary.map(({group,method,starts,cleared,near_reward,late_reward,total_reward,costly_win}) => ({
    group,method,starts,cleared,near_reward,late_reward,total_reward,costly_win})));
