const assert = require('node:assert/strict');
const fs = require('node:fs');
const { createRequire } = require('node:module');
const { test } = require('node:test');
const vm = require('node:vm');
const { registerDrivingModelFiles } = require('../../electron/driving-model-files');
const { registerSessionVideo } = require('../../electron/session-video');
const { registerPreparedDrivingSamples } = require('../../electron/prepared-driving-samples');
const { registerAcTraining } = require('../../electron/ac-training/session');
const { registerSegmentationCapture } = require('../../electron/segmentation/capture');

test('Pit House connects the recording and training preloads to local IPC handlers', async () => {
    const channels = new Set();
    const ipcMain = { handle: name => channels.add(name) };
    registerSessionVideo({ ipcMain });
    registerDrivingModelFiles({ ipcMain });
    registerPreparedDrivingSamples({ ipcMain });
    registerAcTraining({ ipcMain });
    registerSegmentationCapture({ ipcMain });

    const api = {};
    const electron = {
        contextBridge: { exposeInMainWorld(name, value) { api[name] = value; } },
        ipcRenderer: { on() {}, invoke: channel => channel },
        webUtils: { getPathForFile: file => file.name },
    };
    const shared = require.resolve('../../src/common/preload');
    function load(filename) {
        const local = createRequire(filename);
        vm.runInNewContext(fs.readFileSync(filename, 'utf8'), {
            require(name) {
                if (name === 'electron') return electron;
                return local.resolve(name) === shared ? load(shared) : local(name);
            },
        }, { filename });
    }
    load(require.resolve('../../electron/training-preload'));
    assert.equal(typeof api.electronAPI.startRecordingSession, 'function');
    assert.equal(api.electronAPI.stopRecordingSession(), 'recording-session-stop');
    for (const channel of [
        api.sessionVideo.create(), api.drivingModelFiles.read(),
        api.segmentationCapture.chooseFolder(), api.segmentationCapture.install(),
        api.segmentationCapture.frame(), api.segmentationCapture.stop(),
        api.drivingValidationFiles.read(), api.preparedDrivingSamples.read(),
        api.acSessionTraining.install(), api.acSessionTraining.chooseFolder(),
        api.acSessionTraining.start(), api.acSessionTraining.finish(), api.acSessionTraining.cancel(),
        await api.recordedTrainingRanges.read({ name: 'recording.mp4' }),
    ]) {
        assert.ok(channels.has(channel), channel);
    }
});
