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
const { drivingReward, drivingControllerAction } = training('driving-observation');
const { DrivingBlockedMotionMonitor } = training('driving-blocked-motion');
const { DrivingControlChanges } = training('driving-control-changes');
const { recordedForecastTimes } = training('driving-model-config');
const checkpoint = process.argv.slice(2).find(arg => !arg.startsWith('--')) || 'F:/self driving model training/kestrel-self-driving-model-v0.4.4.0-IQL.json';
const { configuration: config } = JSON.parse(fs.readFileSync(checkpoint, 'utf8'));
const times = recordedForecastTimes(config);
assert.equal(times.length, 51);
times.forEach((t, i) => assert(Math.abs(t - 0.1 * (i + 1)) < 1e-6));

function rollout([gap, edge, target], plan, scale) {
    const reference = {points: [{position: 0, speed: target}, {position: 1, speed: target}],
        targetSpeeds: () => [target, target]};
    const blocked = new DrivingBlockedMotionMonitor(), changes = new DrivingControlChanges();
    let speed = 0, heading = 0, along = 0, across = 0, status = 0;
    function sample(i, pedal, steering, gear, yawRate) {
        const controls = drivingControllerAction({pedal, steering});
        return {measuredAt: i * 100, capturedAt: i * 100, session: 'synthetic', context: {game:'acc'},
            offTrack: false, aggression: config.aggression, reference, gear, controls, yawRate,
            normalizedPosition: 0.5 + along / 5800,
            speed: 3.6 * Math.abs(speed), localVelocity: [0, speed, 0]};
    }
    let prev = sample(0,0,0,1,0);
    blocked.observe(prev);
    const out = new Float64Array(51 * 5 + 1);
    for (let t=0; t<51; t++) {
        const pedal = plan[t], steer = plan[51+t], gear = plan[102+t];
        assert(Math.abs(pedal)<=1 && Math.abs(steer)<=1 && Math.abs(gear)===1);
        const old = speed;
        if (status!==-1) {
            if (pedal < 0) speed = Math.sign(speed)*Math.max(0,Math.abs(speed)+.625*scale*pedal);
            else speed = Math.min(10, Math.max(-3, speed + .375*scale*pedal*gear));
        }
        const dist = (old+speed)*.05, turn = dist * Math.tan(.55*steer)/2.6;
        const forward = dist*Math.cos(heading+turn/2), lateral = dist*Math.sin(heading+turn/2);
        let fraction = 1;
        if (status===0 && along+forward >= gap) {
            const f = (gap-along)/forward;
            if ((across+f*lateral)*Math.sign(edge) < Math.abs(edge)) {
                fraction = f;
                speed = 0;
                status = -1;
            } else status = 1;
        }
        along += fraction*forward;
        across += fraction*lateral;
        heading += fraction*turn;
        const obs = sample(t+1,pedal,steer,gear,status===-1 ? 0 : 10*turn);
        blocked.observe(obs);
        const change = changes.record(prev.controls, obs.controls, 100, config.reward.pedalReversalWindowMs);
        const r = drivingReward(prev, obs, config, undefined, change, blocked.penaltyBetween(prev.measuredAt,obs.measuredAt));
        const terms = [r.timing,r.progress,r.impact,r.blockedMotion.vertical,r.blockedMotion.horizontal,
            r.onTrack,r.offTrack,r.steeringChange,r.pedalChange];
        const penalty = terms.reduce((s,v)=>s-Math.min(0,v),0);
        const good = terms.reduce((s,v)=>s+Math.max(0,v),0);
        assert(Math.abs(r.total-good+penalty)<1e-6);
        out.set([r.total,penalty,good,speed,along],5*t);
        prev = obs;
    }
    out[255] = status;
    return out;
}
const msg = JSON.parse(fs.readFileSync(0,'utf8'));
const buf = Buffer.from(msg.plans,'base64');
const vals = new Float64Array(buf.buffer,buf.byteOffset,buf.length/8);
assert(vals.length===msg.truth.length*msg.runs*153);
const out = new Float64Array(msg.truth.length*msg.runs*256);
for(let i=0; i<out.length/256; i++) {
    out.set(rollout(msg.truth[i%msg.truth.length],vals.subarray(i*153,(i+1)*153),msg.scale),i*256);
}
const bytes=Buffer.from(out.buffer);
for (let pos=0;pos<bytes.length;) pos+=fs.writeSync(1,bytes,pos,bytes.length-pos);
