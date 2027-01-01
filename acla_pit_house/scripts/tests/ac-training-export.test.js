const assert = require('node:assert/strict');
const { execFileSync, spawnSync } = require('node:child_process');
const fs = require('node:fs/promises');
const os = require('node:os');
const path = require('node:path');
const { test } = require('node:test');
const { checkFfmpeg, exportDrive, trainingRanges } = require('../../electron/ac-training/export');
const { verifyVideoPairs } = require('../../electron/recording/verify-video-pairs');
const { assertLiveTelemetryRow } = require('../../src/data/live-telemetry-dataset');

const requiresFfmpeg = { skip: spawnSync('ffmpeg', ['-version']).error?.code === 'ENOENT' && 'FFmpeg is unavailable' };

async function driveFolder(t, count = 0) {
    const folder = await fs.mkdtemp(path.join(os.tmpdir(), 'AC drive '));
    t.after(() => fs.rm(folder, { recursive: true, force: true }));
    if (count) {
        const jpeg = execFileSync('ffmpeg', ['-v', 'error', '-f', 'lavfi', '-i', 'testsrc2=s=64x48',
            '-frames:v', '1', '-c:v', 'mjpeg', '-f', 'image2pipe', '-']);
        await fs.mkdir(path.join(folder, 'frames'));
        for (let i = 1; i <= count; i++) await fs.writeFile(path.join(folder, 'frames', `${i}.jpg`), jpeg);
    }
    return folder;
}

function frame(timeUs, yaw = 0) {
    return { timeUs, sample: {
        Graphics_status: 2, Graphics_normalized_car_position: 0.1, Graphics_is_in_pit_lane: false,
        Static_track: 'monza', Static_car_model: 'test', Static_number_of_session: 1, Physics_gear: 3, Physics_speed_kmh: 100,
        Physics_is_ai_controlled: false, Physics_number_of_tyres_out: 0, Physics_local_angular_vel_z: yaw,
        Physics_local_velocity_x: 0, Physics_local_velocity_y: 28, Physics_local_velocity_z: 0,
        Physics_g_force_x: 0, Physics_g_force_y: 0, Physics_g_force_z: 1,
        Physics_steer_angle: 0.01, Physics_gas: 0.4, Physics_brake: 0,
    } };
}

test('AC export matches irregular JPEG capture times with canonical JSONL and a verified MP4', requiresFfmpeg, async t => {
    await checkFfmpeg();
    const frames = Array.from({ length: 101 }, (_, i) => frame(i * 58001 + (i % 3) * 13));
    const nextDrive = Array.from({ length: 55 }, (_, i) => {
        const capture = frame(6845001 + 100000 * i, 0.2);
        capture.sample.Static_number_of_session = 2;
        capture.sample.Graphics_is_in_pit_lane = true;
        return capture;
    });
    frames.push(...nextDrive);
    const folder = await driveFolder(t, frames.length);
    const { videoPath, telemetryPath, ranges } = await exportDrive(folder, frames);
    const stem = path.join(folder, path.basename(folder));
    assert.equal(videoPath, stem + '.mp4');
    assert.equal(telemetryPath, stem + '.jsonl');
    const rows = (await fs.readFile(telemetryPath, 'utf8')).trim().split('\n').map(line => assertLiveTelemetryRow(JSON.parse(line)));
    assert.deepEqual(rows, frames.map(({ sample, timeUs }) => ({ ...sample, Graphics_analyst_session_time: timeUs / 1e6 })));
    await verifyVideoPairs(videoPath, rows.map(row => row.Graphics_analyst_session_time));
    assert.deepEqual(ranges, [
        { start: 0, end: 5.800113, labels: { cornerType: 'Straight' } },
        { start: 6.845001, end: 12.245001, labels: { cornerType: 'Sweeper' } },
    ]);
    assert.deepEqual((await fs.readdir(folder)).sort(), [path.basename(telemetryPath), path.basename(videoPath), 'frames']);
    assert.equal((await fs.readdir(path.join(folder, 'frames'))).length, frames.length);
});

test('AC resets never combine short attempts or count pre-reset frames toward the next plan', () => {
    const frames = Array.from({ length: 164 }, (_, i) => {
        const capture = frame(i * 100000);
        capture.sample.Static_number_of_session = i < 54 ? 1 : i < 109 ? 2 : i < 163 ? 3 : 4;
        return capture;
    });
    assert.deepEqual(trainingRanges(frames), [
        { start: 5.4, end: 10.8, labels: { cornerType: 'Straight' } },
    ]);
});

test('AC training excludes a capture gap longer than the driving transition limit', () => {
    const frames = Array.from({ length: 110 }, (_, i) => frame(i * 100000 + (i >= 55 ? 2000000 : 0)));
    assert.deepEqual(trainingRanges(frames), [
        { start: 0, end: 5.4, labels: { cornerType: 'Straight' } },
        { start: 7.5, end: 12.9, labels: { cornerType: 'Straight' } },
    ]);
});

test('AC annotations integrate turns, mark pit transitions and keep short tails with a full plan', () => {
    const frames = Array.from({ length: 261 }, (_, i) => frame(i * 100000, i > 80 && i < 160 ? 0.42 : 0));
    frames.at(-1).sample.Graphics_is_in_pit_lane = true;
    assert.deepEqual(trainingRanges(frames), [
        { start: 0, end: 8, labels: { cornerType: 'Straight' } },
        { start: 8, end: 16, labels: { cornerType: 'Hairpin' } },
        { start: 16, end: 26, labels: { action: 'Pit entry' } },
    ]);
});

test('AC annotations distinguish launch corrections on a straight from a chicane and ignore stationary clips', () => {
    const frames = Array.from({ length: 241 }, (_, i) => {
        const yaw = i < 40 ? 0.022 : i <= 80 ? -0.022 : i < 120 ? 0.3 : i < 160 ? -0.3 : 0;
        const capture = frame(i * 100000, yaw);
        if (i > 160) capture.sample.Physics_speed_kmh = 0;
        return capture;
    });
    assert.deepEqual(trainingRanges(frames), [
        { start: 0, end: 8, labels: { cornerType: 'Straight' } },
        { start: 8, end: 16, labels: { cornerType: 'Chicane' } },
    ]);
});

test('AC export refuses missing, unordered and cancelled captures before writing', async t => {
    const folder = await driveFolder(t);
    await assert.rejects(exportDrive(folder, []), /at least two paired frames/);
    await assert.rejects(exportDrive(folder, [frame(1), frame(2)]), /timestamps/);
    await assert.rejects(exportDrive(folder, [frame(0), frame(1), frame(1)]), /timestamps/);
    await assert.rejects(exportDrive(folder, Array.from({ length: 54 }, (_, i) => frame(i * 100000))), /full driving plan/);
    const shortRuns = Array.from({ length: 90 }, (_, i) => frame(i * 100000));
    shortRuns.slice(40).forEach(({ sample }) => { sample.Static_number_of_session = 2; });
    await assert.rejects(exportDrive(folder, shortRuns), /full driving plan/);
    await assert.rejects(exportDrive(folder, [frame(0), frame(1)], AbortSignal.abort()), { name: 'AbortError' });
    assert.deepEqual(await fs.readdir(folder), []);
});

test('AC export refuses to publish telemetry when a captured JPEG is missing', requiresFfmpeg, async t => {
    const folder = await driveFolder(t, 1);
    const frames = Array.from({ length: 55 }, (_, i) => frame(i * 100000));
    await assert.rejects(exportDrive(folder, frames), /AC video export failed|frame counts/);
    assert.deepEqual(await fs.readdir(folder), ['frames']);
    assert.deepEqual(await fs.readdir(path.join(folder, 'frames')), ['1.jpg']);
});
