const assert = require('node:assert/strict');
const { execFileSync, spawnSync } = require('node:child_process');
const { EventEmitter, once } = require('node:events');
const fs = require('node:fs/promises');
const os = require('node:os');
const path = require('node:path');
const { test } = require('node:test');
const { setTimeout: delay } = require('node:timers/promises');
const { registerAcTraining } = require('../../electron/ac-training/session');
const { registerPreparedDrivingSamples } = require('../../electron/prepared-driving-samples');
const { registerSessionVideo } = require('../../electron/session-video');

function resolution(file) {
    const output = execFileSync('ffmpeg', ['-v', 'error', '-i', file, '-frames:v', '1', '-f', 'framecrc', '-'], { encoding: 'utf8' });
    return output.match(/#dimensions 0: (\d+x\d+)/)[1];
}

async function setup(t) {
    const documents = await fs.mkdtemp(path.join(os.tmpdir(), 'pit-house-ac-'));
    t.after(() => fs.rm(documents, { recursive: true, force: true }));
    const destination = path.join(documents, 'working folder');
    await fs.mkdir(destination);
    const handlers = {};
    const owner = Object.assign(new EventEmitter(), { mainFrame: {}, send(channel, data) { this.emit(channel, data); } });
    const event = { sender: owner, senderFrame: owner.mainFrame };
    const props = {
        getMainWindow: () => ({ webContents: owner, isDestroyed: () => false }),
        ipcMain: { handle: (channel, fn) => { handlers[channel] = fn; } },
        dialog: { showOpenDialog: async () => ({ filePaths: [destination] }) },
        app: { getPath: () => documents },
    };
    const { writeTrainingAnnotation, serveTrainingMedia } = registerSessionVideo(props);
    const requireWorkingFolder = registerPreparedDrivingSamples(props);
    registerAcTraining({ ...props, writeTrainingAnnotation, requireWorkingFolder, detectGame: async () => 'ac' });
    const call = (channel, ...args) => handlers[channel](event, ...args);
    const root = await call('prepared-driving-samples-choose-folder');
    const state = path.join(documents, 'Assetto Corsa', 'cfg', 'extension', 'state', 'KestrelSegmentation');
    return { call, owner, root, state, serveTrainingMedia };
}

async function waitForCommand(state, command) {
    for (let i = 0; i < 200; i++) {
        const content = await fs.readFile(path.join(state, 'kestrel.txt'), 'utf8').catch(() => '');
        if (content.endsWith(' ' + command)) return path.join(state, content.split(' ')[0]);
        await delay(20);
    }
    assert.fail('No CSP command: ' + command);
}

async function report(exchange, phase, episode, frames) {
    await fs.writeFile(path.join(exchange, 'new'), JSON.stringify({ phase, episode, frames, tick: Date.now() }));
    await fs.rename(path.join(exchange, 'new'), path.join(exchange, 'status'));
}

function frame(index, episode) {
    return {
        episode, timeUs: 100000 * index, Static: { track: 'monza', carModel: 'test', numberOfSessions: episode },
        Graphics: { status: 2, normalizedCarPosition: index / 200, isInPitLane: 0 },
        Physics: { packetId: index, gas: 0.6, steerAngle: 0, brake: 0, gear: 3, rpms: 5000,
            isAIControlled: 0, speedKmh: 100, localVelocity: [1, 2, 28], localAngularVel: [0, -0.2, 0],
            numberOfTyresOut: 0, accG: [0.2, 0.1, 0] },
    };
}

function saveFrame(exchange, header, jpeg) {
    return fs.writeFile(path.join(exchange, String(header.Physics.packetId + 1)),
        Buffer.concat([Buffer.from(JSON.stringify(header) + '\n'), jpeg]));
}

test('AC accepts only an authorized working folder and revokes it on reload', async t => {
    const { call, root, owner } = await setup(t);
    await assert.rejects(call('ac-training-start', path.dirname(root)), /working folder again/);
    owner.emit('did-start-navigation', {}, '', false, true);
    await assert.rejects(call('ac-training-start', root), /working folder again/);
});

test('timed AC exploration requires at least six whole seconds', async t => {
    const { call, root } = await setup(t);
    for (const duration of [0, 5, 6.5, '10', Infinity]) {
        await assert.rejects(call('ac-training-start', root, duration), /at least 6 whole seconds/);
    }
});

const ffmpeg = { skip: spawnSync('ffmpeg', ['-version']).error?.code === 'ENOENT' && 'FFmpeg is unavailable' };

test('a cancelled Kestrel drive clears its own lease without activating legacy CSP autopilot', ffmpeg, async t => {
    const { call, state, root } = await setup(t);
    const rename = fs.rename;
    let locked = true;
    t.mock.method(fs, 'rename', async (from, to) => {
        if (locked && to === path.join(state, 'kestrel.txt')) {
            locked = false;
            throw Object.assign(new Error('CSP reading lease'), { code: 'EPERM' });
        }
        return rename(from, to);
    });
    const run = call('ac-training-start', root);
    await assert.rejects(call('ac-training-start', root), /already in progress/);
    const exchange = await waitForCommand(state, 'drive 1');
    assert.equal(locked, false);
    assert.deepEqual((await fs.readdir(state)).sort(), [path.basename(exchange), 'kestrel.txt'].sort());
    await call('ac-training-cancel');
    await assert.rejects(run, { name: 'AbortError' });
    assert.deepEqual(await fs.readdir(state), []);
    assert.deepEqual(await fs.readdir(root), []);
});

test('cancelling flushes the captured JPEG at the live resolution with its matching telemetry', ffmpeg, async t => {
    const { call, state, root, owner } = await setup(t);
    const jpeg = execFileSync('ffmpeg', ['-v', 'error', '-f', 'lavfi', '-i', 'color=s=2560x1440',
        '-frames:v', '1', '-c:v', 'mjpeg', '-f', 'image2pipe', '-']);
    const run = call('ac-training-start', root);
    const exchange = await waitForCommand(state, 'drive 1');
    await saveFrame(exchange, frame(0, 1), jpeg);
    const progress = once(owner, 'ac-training-progress');
    await report(exchange, 'driving', 1, 1);
    await progress;
    await call('ac-training-cancel');
    await assert.rejects(run, { name: 'AbortError' });
    const [drive] = await fs.readdir(root);
    const frames = path.join(root, drive, 'frames');
    assert.equal(resolution(path.join(frames, '1.jpg')), '1280x720');
    assert.equal(JSON.parse(await fs.readFile(path.join(frames, 'session.ndjson'), 'utf8')).timeUs, 0);
    assert.deepEqual(await fs.readdir(state), []);
});

test('a failed JPEG conversion stops capture and releases the CSP lease', ffmpeg, async t => {
    const { call, state, root } = await setup(t);
    const run = call('ac-training-start', root);
    const exchange = await waitForCommand(state, 'drive 1');
    await saveFrame(exchange, frame(0, 1), Buffer.from([0xff, 0xd8, 0xff, 0xd9]));
    await report(exchange, 'done', 1, 1);
    await assert.rejects(run, /AC video export failed/);
    assert.deepEqual(await fs.readdir(state), []);
});

for (const [name, change] of [
    ['AC autopilot', header => { header.Physics.isAIControlled = 1; }],
    ['missing control ownership', header => { delete header.Physics.isAIControlled; }],
    ['mismatched episode', header => { header.Static.numberOfSessions = 2; }],
    ['car coordinates', header => { header.Graphics.carCoordinates = [1, 2, 3]; }],
]) {
    test('AC training rejects ' + name, ffmpeg, async t => {
        const { call, state, root } = await setup(t);
        const run = call('ac-training-start', root);
        const exchange = await waitForCommand(state, 'drive 1');
        const header = frame(0, 1);
        change(header);
        await saveFrame(exchange, header, Buffer.from([0xff, 0xd8]));
        await report(exchange, 'driving', 1, 1);
        await assert.rejects(run, /Kestrel driving sample/);
        assert.deepEqual(await fs.readdir(state), []);
    });
}

test('AC retains the drive, waits for finish, then opens its verified pair in Recorded session', ffmpeg, async t => {
    const { call, state, root, owner, serveTrainingMedia } = await setup(t);
    const jpeg = execFileSync('ffmpeg', ['-v', 'error', '-f', 'lavfi', '-i', 'testsrc2=s=64x48',
        '-frames:v', '1', '-c:v', 'mjpeg', '-f', 'image2pipe', '-']);
    const run = call('ac-training-start', root);
    const exchange = await waitForCommand(state, 'drive 1');
    const frames = 63;
    for (let i = 0; i < frames; i++) await saveFrame(exchange, frame(i, 1), jpeg);
    const progress = once(owner, 'ac-training-progress');
    await report(exchange, 'driving', 1, frames);
    assert.equal((await progress)[0].phase, 'driving');
    const [subfolder] = await fs.readdir(root);
    const folder = path.join(root, subfolder);
    assert.deepEqual(await fs.readdir(folder), ['frames']);
    await call('ac-training-finish');
    assert.equal(await waitForCommand(state, 'finish 1'), exchange);
    await report(exchange, 'done', 1, frames);
    const result = await run;
    assert.equal(resolution(path.join(folder, 'frames', '1.jpg')), '1280x720');
    assert.equal(resolution(path.join(folder, 'frames', '63.jpg')), '1280x720');
    assert.equal(resolution(path.join(folder, subfolder + '.mp4')), '1280x720');
    const [reopened] = await call('session-video-training-scan', [path.join(folder, result.name)]);
    assert.deepEqual(reopened, result);
    assert.equal(result.selection.game, 'ac');
    assert.deepEqual(result.selection.ranges, [{ start: 0, end: 6.2, labels: { cornerType: 'Sweeper' } }]);
    const response = await serveTrainingMedia(new Request(result.telemetryUrl));
    const rows = (await response.text()).trim().split('\n').map(JSON.parse);
    assert.equal(rows.length, frames);
    assert.equal(rows[0].Physics_local_velocity_y, 28);
    assert.equal(rows[0].Physics_local_angular_vel_z, 0.2);
    assert.equal(rows[0].Physics_is_ai_controlled, false);
    assert.equal(rows[0].Static_number_of_session, 1);
    assert.equal(rows[0].Graphics_car_coordinates, undefined);
    assert.deepEqual(await fs.readdir(state), []);
    assert.deepEqual(await call('prepared-driving-samples-list-sessions', root), []);
});

test('timed AC exploration automatically finishes and exports once the drive reaches the limit', ffmpeg, async t => {
    const { call, state, root, owner } = await setup(t);
    const jpeg = execFileSync('ffmpeg', ['-v', 'error', '-f', 'lavfi', '-i', 'testsrc2=s=64x48',
        '-frames:v', '1', '-c:v', 'mjpeg', '-f', 'image2pipe', '-']);
    const run = call('ac-training-start', root, 7);
    const exchange = await waitForCommand(state, 'drive 1');
    for (let i = 0; i <= 70; i++) await saveFrame(exchange, frame(i, 1), jpeg);
    const progress = once(owner, 'ac-training-progress');
    await report(exchange, 'driving', 1, 61);
    const [driving] = await progress;
    assert.equal(driving.elapsedSeconds, 6);
    assert.equal(driving.canFinish, true);
    await report(exchange, 'driving', 1, 71);
    assert.equal(await waitForCommand(state, 'finish 1'), exchange);
    await report(exchange, 'done', 1, 71);
    const result = await run;
    const [drive] = await fs.readdir(root);
    assert.equal(resolution(path.join(root, drive, drive + '.mp4')), '1280x720');
    assert.deepEqual(result.selection.ranges, [{ start: 0, end: 7, labels: { cornerType: 'Sweeper' } }]);
    assert.deepEqual(await fs.readdir(state), []);
});

test('timed AC exploration excludes placement delays and fails when no episode covers a full plan', ffmpeg, async t => {
    const { call, state, root, owner } = await setup(t);
    const run = call('ac-training-start', root, 6);
    const exchange = await waitForCommand(state, 'drive 1');
    const jpeg = execFileSync('ffmpeg', ['-v', 'error', '-f', 'lavfi', '-i', 'testsrc2=s=64x48',
        '-frames:v', '1', '-c:v', 'mjpeg', '-f', 'image2pipe', '-']);
    for (let i = 0; i <= 61; i++) {
        const header = frame(i, i <= 30 ? 1 : 2);
        if (i > 30) header.timeUs += 10000000;
        await saveFrame(exchange, header, jpeg);
    }
    const next = async () => (await once(owner, 'ac-training-progress', { signal: AbortSignal.timeout(3000) }))[0];
    await report(exchange, 'reset', 2, 31);
    assert.equal((await next()).elapsedSeconds, 3);
    await call('ac-training-acknowledge', 'reset', 2);
    await waitForCommand(state, 'place 2');
    await report(exchange, 'placed', 2, 31);
    assert.equal((await next()).elapsedSeconds, 3);
    await call('ac-training-acknowledge', 'placed', 2);
    await waitForCommand(state, 'drive 2');
    await report(exchange, 'driving', 2, 61);
    assert.equal((await next()).elapsedSeconds, 5.9);
    await report(exchange, 'driving', 2, 62);
    assert.equal(await waitForCommand(state, 'finish 2'), exchange);
    await report(exchange, 'done', 2, 62);
    await assert.rejects(run, /No uninterrupted drive covered a full driving plan/);
    assert.deepEqual(await fs.readdir(state), []);
});

test('an unexpected end of AC practice interrupts automatic training', ffmpeg, async t => {
    const { call, state, root } = await setup(t);
    const run = call('ac-training-start', root, 60);
    const exchange = await waitForCommand(state, 'drive 1');
    await report(exchange, 'done', 1, 0);
    await assert.rejects(run, /AC session ended before/);
    assert.deepEqual(await fs.readdir(state), []);
});

test('repositioning waits for neutral controls and a fresh plan, and never joins short episodes', ffmpeg, async t => {
    const { call, state, root, owner, serveTrainingMedia } = await setup(t);
    const jpeg = execFileSync('ffmpeg', ['-v', 'error', '-f', 'lavfi', '-i', 'testsrc2=s=64x48',
        '-frames:v', '1', '-c:v', 'mjpeg', '-f', 'image2pipe', '-']);
    const run = call('ac-training-start', root);
    const exchange = await waitForCommand(state, 'drive 1');
    const next = async () => (await once(owner, 'ac-training-progress', { signal: AbortSignal.timeout(3000) }))[0];
    const acknowledge = (phase, episode) => call('ac-training-acknowledge', phase, episode);
    await acknowledge('reset', 2);
    for (let i = 0; i < 31; i++) await saveFrame(exchange, frame(i, 1), jpeg);
    await report(exchange, 'reset', 2, 31);
    const reset = await next();
    assert.equal(reset.phase, 'reset');
    assert.equal(reset.episode, 2);
    assert.equal(reset.canFinish, false);
    await acknowledge('reset', 1);
    await acknowledge('placed', 2);
    assert.deepEqual(await next(), reset);
    await acknowledge('reset', 2);
    assert.equal(await waitForCommand(state, 'place 2'), exchange);
    await acknowledge('placed', 2);
    await report(exchange, 'placed', 2, 31);
    const placed = await next();
    assert.equal(placed.phase, 'placed');
    assert.equal(placed.episode, 2);
    await acknowledge('reset', 2);
    await acknowledge('placed', 3);
    assert.deepEqual(await next(), placed);
    await acknowledge('placed', 2);
    assert.equal(await waitForCommand(state, 'drive 2'), exchange);

    for (let i = 31; i < 63; i++) await saveFrame(exchange, frame(i, 2), jpeg);
    await report(exchange, 'driving', 2, 63);
    const waiting = await next();
    assert.equal(waiting.phase, 'waiting');
    assert.equal(waiting.canFinish, false);
    for (let i = 63; i < 92; i++) await saveFrame(exchange, frame(i, 2), jpeg);
    await report(exchange, 'reset', 3, 92);
    let ready = await next();
    while (ready.frames < 92) ready = await next();
    assert.equal(ready.phase, 'reset');
    assert.equal(ready.canFinish, true);
    await acknowledge('reset', 3);
    assert.equal(await waitForCommand(state, 'place 3'), exchange);
    await report(exchange, 'placed', 3, 92);
    const final = await next();
    assert.equal(final.phase, 'placed');
    assert.equal(final.canFinish, true);
    await call('ac-training-finish');
    await acknowledge('placed', 3);
    assert.equal(await waitForCommand(state, 'finish 3'), exchange);
    await report(exchange, 'done', 3, 92);
    const result = await run;
    const response = await serveTrainingMedia(new Request(result.telemetryUrl));
    const rows = (await response.text()).trim().split('\n').map(JSON.parse);
    assert.equal(rows[30].Static_number_of_session, 1);
    assert.equal(rows[31].Static_number_of_session, 2);
    assert.deepEqual(result.selection.ranges, [{ start: 3.1, end: 9.1, labels: { cornerType: 'Sweeper' } }]);
    assert.deepEqual(await fs.readdir(state), []);
});
