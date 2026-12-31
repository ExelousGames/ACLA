const assert = require('node:assert/strict');
const fs = require('node:fs');
const { createRequire } = require('node:module');
const { test } = require('node:test');
const vm = require('node:vm');
const { registerDrivingModelFiles } = require('../../electron/driving-model-files');
const { registerSessionVideo } = require('../../electron/session-video');

test('Analyst exposes recording and model files without training controls', () => {
    const api = {};
    const electron = {
        contextBridge: { exposeInMainWorld(name, value) { api[name] = value; } },
        ipcRenderer: { on() {}, invoke: channel => channel },
    };
    const filename = require.resolve('../../src/common/preload');
    const local = createRequire(filename);
    vm.runInNewContext(fs.readFileSync(filename, 'utf8'), {
        require: name => name === 'electron' ? electron : local(name),
    }, { filename });

    assert.equal(typeof api.electronAPI.startRecordingSession, 'function');
    assert.equal(api.electronAPI.stopRecordingSession(), 'recording-session-stop');
    assert.equal(api.sessionVideo.create(), 'session-video-create');
    assert.equal(api.drivingModelFiles.read(), 'driving-model-read');
    assert.equal(api.recordedTrainingRanges, undefined);
    assert.equal(api.preparedDrivingSamples, undefined);
    assert.equal(api.drivingValidationFiles, undefined);
});

test('Analyst keeps recording and model IPC while disabling training handlers', () => {
    const channels = new Set();
    const ipcMain = { handle: name => channels.add(name) };
    registerSessionVideo({ ipcMain, trainingEnabled: false });
    registerDrivingModelFiles({ ipcMain, trainingEnabled: false });
    assert.ok(channels.has('session-video-create'));
    assert.ok(channels.has('driving-model-read'));
    assert.ok(![...channels].some(name => /session-video-training|driving-model-validation/.test(name)));
});
