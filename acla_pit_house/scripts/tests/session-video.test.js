const assert = require('node:assert/strict');
const fs = require('node:fs/promises');
const os = require('node:os');
const path = require('node:path');
const { test } = require('node:test');
const { registerSessionVideo } = require('../../electron/session-video');

test('training annotations retain legacy labels and discard manual outcomes on read and write', async t => {
    const folder = await fs.mkdtemp(path.join(os.tmpdir(), 'kestrel-ranges-'));
    t.after(() => fs.rm(folder, { recursive: true, force: true }));
    const video = path.join(folder, 'drive.mp4');
    const telemetry = path.join(folder, 'drive.jsonl');
    const sidecar = video + '.training-ranges.json';
    const ranges = [
        { start: 0, end: 1, label: 'Hairpin', outcome: 'success' },
        { start: 1, end: 2, labels: { action: 'Overtake' }, outcome: 'failed' },
    ];
    await fs.writeFile(video, '');
    await fs.writeFile(telemetry, '');
    await fs.writeFile(sidecar, JSON.stringify({ version: 1, ranges }));
    const handlers = {};
    const sender = { mainFrame: {}, on() {} };
    const event = { sender, senderFrame: sender.mainFrame };
    registerSessionVideo({
        ipcMain: { handle(name, handler) { handlers[name] = handler; } },
        getMainWindow: () => ({ webContents: sender, isDestroyed: () => false }),
    });
    const expected = [
        { start: 0, end: 1, labels: { cornerType: 'Hairpin' } },
        { start: 1, end: 2, labels: { action: 'Overtake' } },
    ];
    assert.deepEqual((await handlers['session-video-training-read'](event, video)).ranges, expected);
    await handlers['session-video-training-write'](event, video, telemetry, { ranges });
    assert.deepEqual(JSON.parse(await fs.readFile(sidecar, 'utf8')).ranges, expected);
});
