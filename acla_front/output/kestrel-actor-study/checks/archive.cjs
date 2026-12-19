// Read telemetry and selected sets of four camera frames from KDSP0001.
// Expose the private reward helper in memory. Leave its arithmetic unchanged.
const assert = require('node:assert/strict');
const { createHash } = require('node:crypto');
const fs = require('node:fs');
const path = require('node:path');
const { deserialize } = require('node:v8');
const { inflateRawSync } = require('node:zlib');
const ts = require('typescript');
const root = path.resolve(__dirname, '../../..');
const folder = 'F:/self driving model training';
const data = path.join(folder, 'prepared-driving-samples');
const generation = fs.readFileSync(path.join(data, 'samples.current'), 'utf8').trim();
const fd = fs.openSync(path.join(data, 'samples.' + generation + '.bin'), 'r');
const checkpoint = fs.readFileSync(path.join(folder, 'kestrel-self-driving-model-v0.4.4.0-IQL.json'));
const { configuration: config } = JSON.parse(checkpoint);
const cameras = JSON.parse(fs.readFileSync(0, 'utf8'));
const digest = bytes => createHash('sha256').update(bytes).digest('hex');
function read(offset, count) {
    const bytes = Buffer.allocUnsafe(count);
    for (let n = 0; n < count;) {
        const len = fs.readSync(fd, bytes, n, count - n, offset + n);
        assert(len > 0);
        n += len;
    }
    return bytes;
}
const size = fs.fstatSync(fd).size;
const trailer = read(size - 12, 12);
assert.equal(trailer.toString('utf8', 0, 8), 'KDSP0001');
const length = trailer.readUInt32LE(8);
const index = read(size - 12 - length, length);
const { metadata, batchEnds } = deserialize(index);
assert.equal(metadata.format, 'recorded-driving-clips');
assert.equal(metadata.version, 1);
assert.deepEqual(metadata.labels, config.segmentationLabels);
function batch(i) {
    const start = batchEnds[i - 1] ?? 0;
    const bytes = read(start, batchEnds[i] - start);
    return deserialize(bytes[0] ? inflateRawSync(bytes.subarray(1)) : bytes.subarray(1));
}
const loaded = new Map();
function load(id) {
    if (id === 'contexts/DesktopGameContext') return { isDesktopGame: g => ['acc', 'iracing'].includes(g) };
    if (loaded.has(id)) return loaded.get(id).exports;
    const file = ['.ts', '.tsx', '.json', '.js'].map(e => path.join(root, 'src', id + e)).find(fs.existsSync);
    if (!file) return require(id);
    if (file.endsWith('.json')) return require(file);
    const entry = { exports: {} };
    loaded.set(id, entry);
    let source = fs.readFileSync(file, 'utf8');
    if (id.endsWith('/driving-prepare-recorded-training')) source += '\nexport { recordedRewards };';
    const js = ts.transpileModule(source, { compilerOptions: {
        target: ts.ScriptTarget.ES2020, module: ts.ModuleKind.CommonJS, esModuleInterop: true,
    } }).outputText;
    const child = next => load((next.startsWith('.') ? path.posix.join(path.posix.dirname(id), next) : next).replace(/\.json$/, ''));
    new Function('require', 'exports', 'module', js)(child, entry.exports, entry);
    return entry.exports;
}
const local = file => load('views/ai-driving-training/' + file);
const { recordedRewards } = local('driving-prepare-recorded-training');
const { resolveRecordedDriveDirections } = local('driving-recorded-directions');
const { isConsecutiveRecordedObservation } = local('recorded-driving-replay');
const { recordedFrameRequests, readRecordedDrivingObservation, projectRecordedReplayRow,
        findRecordedFrameTelemetry } = local('recorded-driving-session');
const { encodeDrivingAction, drivingReward } = local('driving-observation');
const { selectLiveMapReference } = load('views/live-session/live-map-reference');
const rawRef = fs.readFileSync(path.join(root, '.tmp/kestrel-0441-reference.json'));
const reference = JSON.parse(rawRef);
const maps = ['f_002a0d', 'f_002a2f'].map(name => {
    const raw = fs.readFileSync(path.join(process.env.APPDATA, 'acla_front/Cache/Cache_Data', name));
    return { map: JSON.parse(raw), hash: digest(raw) };
});
function emit(record) {
    const bytes = Buffer.from(JSON.stringify(record) + '\n');
    for (let p = 0; p < bytes.length;) p += fs.writeSync(1, bytes, p, bytes.length - p);
}
emit({ generation, sha256: digest(checkpoint), bytes: size, manifest_sha256: digest(index),
    clips: metadata.clips.length, reference_sha256: digest(rawRef),
    maps: maps.map(({ map }) => [map.source_track_key, map.id, map.updated_at]),
    map_sha256: maps.map(({ hash }) => hash) });

// Search frame batch timestamps directly. The raw tensor layout is channel-major float32.
function rawFrame(first, n, session, row) {
    const time = session.rows[row - session.rows[0].index].timeSeconds;
    let lo = 0, hi = n;
    while (lo < hi) {
        const i = (lo + hi) >> 1;
        const group = batch(first + 2 * i);
        const frame = group.find(f => findRecordedFrameTelemetry(session, f.videoSampleTime)?.index === row);
        if (frame) {
            assert.equal(frame.vision.byteLength, 4 * 36 * 64 * (config.segmentationLabels.length + 1));
            return Buffer.from(frame.vision).toString('base64');
        }
        if (time > group.at(-1).videoSampleTime) lo = i + 1;
        else hi = i;
    }
    throw Error('Missing native capture ' + row);
}
let offset = 0;
for (const [clip, item] of metadata.clips.entries()) {
    assert.equal(item.split.cut, undefined);
    const [bounds] = batch(offset++);
    const rows = [];
    for (let i = 0; i < item.rowBatches; i++) {
        for (const raw of batch(offset++)) {
            const { trajectory, ...record } = projectRecordedReplayRow(raw, bounds.session.game);
            rows.push(record);
        }
    }
    const session = { ...bounds.session, rows };
    const frames = [], next = new Map(), consecutive = new Set();
    for (const request of recordedFrameRequests(session, bounds.startSeconds, bounds.endSeconds)) {
        if (request.replayRole !== 'origin') continue;
        const row = rows[request.rowIndex - rows[0].index], t = row.sample;
        const ref = selectLiveMapReference(reference, session.game, t.Static_track, t.Static_car_model, t.Graphics_track_grip_status);
        const circuit = maps.find(({ map }) => map.source_track_key === t.Static_track).map;
        const { observation } = readRecordedDrivingObservation(session, row, undefined, ref, config.aggression, config, circuit, { requireVision: false });
        const i = frames.length, prior = frames[i - 1];
        if (observation && prior?.observation && prior.segment === row.segment
            && isConsecutiveRecordedObservation(prior.observation, observation, config)) {
            next.set(i - 1, i);
            consecutive.add(i);
        }
        frames.push({ row: row.index, observation, segment: row.segment });
    }
    const reward = recordedRewards(frames, next, config);
    // The resolver requires the train marker. Resolve each clip in isolation, including validation.
    const direction = resolveRecordedDriveDirections(frames, consecutive, frames.map(() => 'train'));
    const ticks = frames.map(({ row, observation: o }, i) => {
        if (!o) return [row];
        const { pedal, steering } = encodeDrivingAction(o.controls, o.gear);
        const on = consecutive.has(i) && drivingReward(frames[i - 1].observation, o, config).onTrack > 0;
        return [row, o.measuredAt, reward.get(i), on, pedal, steering, direction.get(i), o.speed, ...o.localVelocity,
            Buffer.from(Float32Array.from(o.features).buffer).toString('base64')];
    });
    const images = (cameras[clip] ?? []).map(row => [row, [-3, -2, -1, 0].map(delta =>
        rawFrame(offset, item.frameBatches, session, row + delta))]);
    emit({ clip, source: bounds.sourceId, telemetry: bounds.telemetrySourceId, partition: item.split.prefix,
        label: item.label, outcome: item.outcome, ticks, images });
    offset += item.frameBatches * 2;
}
assert.equal(offset, batchEnds.length);
fs.closeSync(fd);
