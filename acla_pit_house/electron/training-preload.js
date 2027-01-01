require('../src/common/preload');
const { contextBridge, ipcRenderer, webUtils } = require('electron');

contextBridge.exposeInMainWorld('acSessionTraining', {
    chooseFolder: () => ipcRenderer.invoke('prepared-driving-samples-choose-folder'),
    install: () => ipcRenderer.invoke('segmentation-install'),
    start: (folder, durationSeconds) => ipcRenderer.invoke('ac-training-start', folder, durationSeconds),
    acknowledge: (phase, episode) => ipcRenderer.invoke('ac-training-acknowledge', phase, episode),
    finish: () => ipcRenderer.invoke('ac-training-finish'),
    cancel: () => ipcRenderer.invoke('ac-training-cancel'),
    onProgress(listener) {
        const notify = (_event, progress) => listener(progress);
        ipcRenderer.on('ac-training-progress', notify);
        return () => { ipcRenderer.removeListener('ac-training-progress', notify); };
    },
});

contextBridge.exposeInMainWorld('drivingValidationFiles', {
    begin: (modelPath) => ipcRenderer.invoke('driving-model-validation-begin', modelPath),
    append: (token, clipId, plan) => ipcRenderer.invoke('driving-model-validation-append', token, clipId, plan),
    finish: (token, metadata) => ipcRenderer.invoke('driving-model-validation-finish', token, metadata),
    abort: (token) => ipcRenderer.invoke('driving-model-validation-abort', token),
    read: (filePath, offset, length) => ipcRenderer.invoke('driving-model-validation-read', filePath, offset, length),
});
contextBridge.exposeInMainWorld('preparedDrivingSamples', {
    selectWorkingFolder: (file, relativePath = file.webkitRelativePath) =>
        ipcRenderer.invoke('prepared-driving-samples-select-folder', webUtils.getPathForFile(file), relativePath),
    listSessions: (folder) => ipcRenderer.invoke('prepared-driving-samples-list-sessions', folder),
    begin: (folder, sessionKey) => ipcRenderer.invoke('prepared-driving-samples-begin', folder, sessionKey),
    append: (token, samples) => ipcRenderer.invoke('prepared-driving-samples-append', token, samples),
    commit: (token, metadata) => ipcRenderer.invoke('prepared-driving-samples-commit', token, metadata),
    cancel: (token) => ipcRenderer.invoke('prepared-driving-samples-cancel', token),
    open: (folder, sessionKey) => ipcRenderer.invoke('prepared-driving-samples-open', folder, sessionKey),
    read: (token, index) => ipcRenderer.invoke('prepared-driving-samples-read', token, index),
    close: (token) => ipcRenderer.invoke('prepared-driving-samples-close', token),
});

contextBridge.exposeInMainWorld('recordedTrainingRanges', {
    read: async (file) => ipcRenderer.invoke('session-video-training-read', webUtils.getPathForFile(file)),
    open: async (file) => ipcRenderer.invoke('session-video-training-open', webUtils.getPathForFile(file)),
    scan: async (files) => ipcRenderer.invoke('session-video-training-scan', files.map((file) => webUtils.getPathForFile(file))),
    update: async (id, selection) => ipcRenderer.invoke('session-video-training-update', id, selection),
    write: async (video, telemetry, selection) => ipcRenderer.invoke('session-video-training-write',
        webUtils.getPathForFile(video), webUtils.getPathForFile(telemetry), selection),
});
