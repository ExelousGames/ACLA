const { app, BrowserWindow, ipcMain, utilityProcess, MessageChannelMain, dialog, desktopCapturer, shell, protocol, nativeImage } = require('electron');
const { Worker } = require('worker_threads');
const { PythonShell } = require('python-shell');
const path = require('path');
const { pathToFileURL } = require('url');
const { execFile } = require('child_process');
const fs = require('fs');
const os = require('os');
const crypto = require('crypto');
const { detectSupportedDesktopGame } = require('./desktop-game-detection');
const { RecordingSessionManager } = require('../electron/recording/recording-session-manager');
const { registerScreenCapture } = require('../electron/screen-capture');
const { registerSessionVideo, TRAINING_MEDIA_SCHEME } = require('../electron/session-video');
const { registerTrackVisionModels } = require('../electron/track-vision-models');
const { registerVirtualController } = require('../electron/virtual-controller');
const { registerDrivingModelFiles } = require('../electron/driving-model-files');
const { registerPreparedDrivingSamples } = require('../electron/prepared-driving-samples');
const { registerAcTraining } = require('../electron/ac-training/session');
const { registerSegmentationCapture } = require('../electron/segmentation/capture');
const { productName } = require('../package.json');
const {
  DESKTOP_GAME_SET,
  recordingStartFailure,
  validateRecordingStartConfig,
} = require('../electron/recording/recording-protocol');

function getPythonExecutable() {
  const manualOverride = process.env.ACLA_PYTHON_PATH;
  if (manualOverride && fs.existsSync(manualOverride)) {
    return manualOverride;
  }

  const envDir = app.isPackaged
    ? path.join(process.resourcesPath, 'python-env')
    : path.join(__dirname, '../.venv/py-scripts');

  const candidates = process.platform === 'win32'
    ? [
      path.join(envDir, 'Scripts', 'python.exe'),
      path.join(envDir, 'Scripts', 'python3.exe')
    ]
    : [
      path.join(envDir, 'bin', 'python3'),
      path.join(envDir, 'bin', 'python')
    ];

  for (const candidate of candidates) {
    if (candidate && fs.existsSync(candidate)) {
      return candidate;
    }
  }

  // Fall back to system Python if the managed environments are not available.
  return process.platform === 'win32' ? 'python' : 'python3';
}

const devMode = !app.isPackaged && process.env.ELECTRON_IS_DEV !== '0';
const rendererURL = devMode
  ? 'http://localhost:3001'
  : pathToFileURL(path.join(__dirname, '../build/index.html')).href;
const sharedPreload = path.join(__dirname, '../src/common/preload.js');
if (process.platform === 'win32') app.setAppUserModelId('com.kestrelmotorsport.pithouse');
if (!app.isPackaged) {
  app.setPath('userData', path.join(app.getPath('appData'), productName + ' Dev'));
}
let mainWindow;
let recordingManager = null;
const configureScreenCapture = registerScreenCapture({ ipcMain, desktopCapturer, getMainWindow: () => mainWindow });
protocol.registerSchemesAsPrivileged([{ scheme: TRAINING_MEDIA_SCHEME,
  privileges: { standard: true, secure: true, stream: true, supportFetchAPI: true, corsEnabled: true } }]);
const { serveTrainingMedia, writeTrainingAnnotation } = registerSessionVideo({
  ipcMain,
  getMainWindow: () => mainWindow,
  getRecordingDirectory,
  shell,
  recordVideoFrame: (request) => {
    if (!recordingManager) throw new Error('No recording session is active.');
    return recordingManager.recordVideoFrame(request);
  },
  waitForVideoFrames: (request) => {
    if (!recordingManager) throw new Error('No recording session is active.');
    return recordingManager.waitForVideoFrames(request);
  },
});
registerTrackVisionModels({ app, ipcMain, getMainWindow: () => mainWindow });
registerVirtualController({ app, ipcMain, getMainWindow: () => mainWindow, getPythonExecutable });
registerDrivingModelFiles({ app, ipcMain, dialog, getMainWindow: () => mainWindow });
const requireWorkingFolder = registerPreparedDrivingSamples({ ipcMain, dialog, getMainWindow: () => mainWindow });
registerAcTraining({
  app, ipcMain, getMainWindow: () => mainWindow, requireWorkingFolder, writeTrainingAnnotation,
  detectGame: async () => detectSupportedDesktopGame(await getWindowsTasklist()),
});
registerSegmentationCapture({
  app, ipcMain, dialog, nativeImage, getMainWindow: () => mainWindow,
  detectGame: async () => detectSupportedDesktopGame(await getWindowsTasklist()),
});
let isAppQuitting = false;
let latestDetectedGame = null;
let recordingIpcRegistered = false;
let quitAfterRecordingShutdown = false;
const recordedFileReads = new Map();
let iracingImportInFlight = false;

function getRecordingDirectory() {
  return path.join(app.getPath('userData'), 'acla-temp');
}

function isCurrentMainRenderer(sender) {
  return Boolean(
    sender
    && mainWindow
    && !mainWindow.isDestroyed()
    && mainWindow.webContents === sender
    && !sender.isDestroyed?.(),
  );
}

function isPathInside(parentDirectory, candidatePath) {
  const relative = path.relative(path.resolve(parentDirectory), path.resolve(candidatePath));
  return relative !== '' && !relative.startsWith('..') && !path.isAbsolute(relative);
}

function isRegularFileSync(filePath) {
  try {
    return path.isAbsolute(filePath) && fs.statSync(filePath).isFile();
  } catch {
    return false;
  }
}

async function getReaderLaunchConfig(game) {
  const readerDirectory = path.join(app.getAppPath(), 'electron', 'recording', 'readers', game);
  const readerEntryPath = path.join(readerDirectory, `${game}-reader-worker.js`);
  if (!isRegularFileSync(readerEntryPath)) {
    return recordingStartFailure(
      'unsupported-recording-game',
      `Live recording for ${game} is not installed yet.`,
    );
  }
  const configPath = path.join(readerDirectory, `${game}-reader-config.js`);
  if (!isRegularFileSync(configPath)) {
    return recordingStartFailure(
      'unsupported-recording-game',
      `The launch configuration for ${game} is unavailable.`,
    );
  }
  try {
    const producer = require(configPath);
    if (typeof producer.getReaderLaunchConfig !== 'function') {
      return recordingStartFailure('unsupported-recording-game', `The ${game} reader cannot be launched.`);
    }
    return await producer.getReaderLaunchConfig({ app, readerEntryPath });
  } catch (error) {
    return recordingStartFailure(
      'unsupported-recording-game',
      `The ${game} reader cannot be launched: ${error?.message || String(error)}`,
    );
  }
}

function getOrCreateRecordingManager() {
  if (!recordingManager) {
    recordingManager = new RecordingSessionManager({
      utilityProcess,
      MessageChannelMain,
      getMainWindow: () => mainWindow,
      getReaderLaunchConfig,
      recordingDirectory: getRecordingDirectory(),
    });
  }
  return recordingManager;
}

function getWindowsTasklist() {
  return new Promise((resolve, reject) => {
    execFile('tasklist', ['/FO', 'CSV', '/NH'], { encoding: 'utf8', windowsHide: true }, (error, stdout) => {
      if (error) {
        reject(error);
        return;
      }

      resolve(stdout);
    });
  });
}

ipcMain.handle('detect-desktop-game', async () => {
  if (process.platform !== 'win32') {
    return { supported: false, detectedGame: null };
  }

  const tasklistOutput = await getWindowsTasklist();
  latestDetectedGame = detectSupportedDesktopGame(tasklistOutput);
  return {
    supported: true,
    detectedGame: latestDetectedGame,
  };
});

function cleanupRecordedFileRead(readId, { kill = true } = {}) {
  const entry = recordedFileReads.get(readId);
  if (!entry) return;
  recordedFileReads.delete(readId);
  entry.utility.off?.('message', entry.onMessage);
  entry.utility.off?.('exit', entry.onExit);
  entry.utility.off?.('error', entry.onError);
  if (kill) {
    try { entry.utility.kill(); } catch { /* already exited */ }
  }
}

function cancelRecordedFileReadsForOwner(ownerWebContentsId) {
  for (const [readId, entry] of Array.from(recordedFileReads.entries())) {
    if (entry.ownerWebContentsId !== ownerWebContentsId) continue;
    try { entry.utility.postMessage({ type: 'cancel', readId }); } catch { /* utility failed */ }
    cleanupRecordedFileRead(readId);
  }
}

function waitForRecordedReadSignal(entry, key, timeoutMs = 5000) {
  return new Promise((resolve, reject) => {
    const timer = setTimeout(() => {
      entry.waiters.delete(key);
      reject(new Error(`Recorded-file reader ${key} handshake timed out.`));
    }, timeoutMs);
    entry.waiters.set(key, {
      resolve: (value) => {
        clearTimeout(timer);
        entry.waiters.delete(key);
        resolve(value);
      },
      reject: (error) => {
        clearTimeout(timer);
        entry.waiters.delete(key);
        reject(error);
      },
    });
  });
}

function registerRecordingIpc() {
  if (recordingIpcRegistered) return;
  recordingIpcRegistered = true;

  ipcMain.handle('recording-session-start', async (event, config) => {
    if (!isCurrentMainRenderer(event.sender)) throw new Error('Recording requests are allowed only from the active workspace.');
    const failure = validateRecordingStartConfig(config);
    if (failure) return failure;

    const tasklistOutput = process.platform === 'win32' ? await getWindowsTasklist() : '';
    latestDetectedGame = process.platform === 'win32'
      ? detectSupportedDesktopGame(tasklistOutput)
      : latestDetectedGame;
    if (latestDetectedGame !== config.game) {
      throw new Error('The requested recording game does not match the active simulator.');
    }
    return getOrCreateRecordingManager().startSession({
      game: config.game,
      video: config.video,
      ownerWebContentsId: event.sender.id,
    });
  });

  ipcMain.handle('recording-session-stop', async (event) => {
    if (!isCurrentMainRenderer(event.sender)) throw new Error('Recording stop is allowed only from the active workspace.');
    if (!recordingManager) throw new Error('No recording session is active.');
    return recordingManager.stopSession(event.sender.id);
  });

  ipcMain.handle('import-local-iracing-telemetry', async (event) => {
    if (!isCurrentMainRenderer(event.sender)) throw new Error('Telemetry import is allowed only from the active workspace.');
    if (recordingManager?.hasActiveSession()) throw new Error('Stop recording before importing iRacing telemetry.');
    if (iracingImportInFlight) throw new Error('An iRacing telemetry import is already running.');
    iracingImportInFlight = true;
    let worker;
    let outputPath;
    try {
      const selection = await dialog.showOpenDialog(mainWindow, {
        title: 'Open iRacing recorded telemetry',
        defaultPath: path.join(app.getPath('documents'), 'iRacing', 'telemetry'),
        filters: [{ name: 'iRacing telemetry', extensions: ['ibt'] }],
        properties: ['openFile'],
      });
      if (selection.canceled || !selection.filePaths.length) return null;
      if (!isCurrentMainRenderer(event.sender)) throw new Error('The analysis workspace was closed.');
      await fs.promises.mkdir(getRecordingDirectory(), { recursive: true });
      outputPath = path.join(getRecordingDirectory(), `iracing_local_${crypto.randomUUID()}.jsonl`);
      worker = new Worker(path.join(app.getAppPath(), 'electron', 'recording', 'readers', 'iracing', 'iracing-local-import-worker.js'), {
        workerData: { sourcePath: selection.filePaths[0], outputPath },
      });
      const result = await new Promise((resolve, reject) => {
        worker.on('error', reject);
        worker.on('exit', () => reject(new Error('iRacing telemetry import ended before completion.')));
        worker.on('message', (message) => {
          if (message.type === 'complete') resolve(message);
          else if (message.type === 'error') reject(new Error(message.message));
        });
      });
      if (!isCurrentMainRenderer(event.sender)) throw new Error('The analysis workspace was closed.');
      return { filePath: result.filePath, fileName: path.basename(selection.filePaths[0]), rowCount: result.rowCount, track: result.track, car: result.car };
    } catch (error) {
      await worker?.terminate();
      if (outputPath) {
        await fs.promises.unlink(outputPath).catch(() => undefined);
        await fs.promises.unlink(`${outputPath}.partial`).catch(() => undefined);
      }
      throw error;
    } finally {
      await worker?.terminate();
      iracingImportInFlight = false;
    }
  });

  ipcMain.handle('recorded-file-read-start', async (event, request) => {
    if (!isCurrentMainRenderer(event.sender)) throw new Error('Recorded-file reads are allowed only from the active workspace.');
    if (!request || typeof request !== 'object' || Array.isArray(request)
      || Object.keys(request).length !== 3
      || typeof request.filePath !== 'string' || !path.isAbsolute(request.filePath)
      || !DESKTOP_GAME_SET.has(request.game)
      || (request.purpose !== 'validate' && request.purpose !== 'consume')) {
      throw new TypeError('Recorded-file read request is invalid.');
    }
    const recordingDirectory = getRecordingDirectory();
    let resolvedPath;
    let resolvedRecordingDirectory;
    try {
      resolvedPath = fs.realpathSync(path.resolve(request.filePath));
      resolvedRecordingDirectory = fs.realpathSync(recordingDirectory);
    } catch {
      throw new Error('Recorded file is outside the authorized recording directory or is not a regular file.');
    }
    if (!isPathInside(resolvedRecordingDirectory, resolvedPath) || !isRegularFileSync(resolvedPath)) {
      throw new Error('Recorded file is outside the authorized recording directory or is not a regular file.');
    }
    const committedRowLimit = recordingManager?.hasActiveSession()
      ? recordingManager.getActiveRecordedFileReadLimit({
        ownerWebContentsId: event.sender.id,
        game: request.game,
        filePath: resolvedPath,
      })
      : null;

    const readId = crypto.randomUUID();
    const workerPath = path.join(app.getAppPath(), 'electron', 'recording', 'workers', 'recorded-file-reader-worker.js');
    if (!isRegularFileSync(workerPath)) throw new Error('Recorded-file reader is not installed.');
    const utility = utilityProcess.fork(workerPath, [], {
      serviceName: 'ACLA Recorded File Reader',
      stdio: 'pipe',
    });
    const channel = new MessageChannelMain();
    const entry = {
      readId,
      utility,
      ownerWebContentsId: event.sender.id,
      waiters: new Map(),
      onMessage: null,
      onExit: null,
      onError: null,
    };
    entry.onMessage = (rawMessage) => {
      const message = rawMessage?.data ?? rawMessage;
      if (message?.readId !== readId) return;
      entry.waiters.get(message.type)?.resolve(message);
      if (message.type === 'failed') {
        for (const waiter of entry.waiters.values()) {
          waiter.reject(new Error(message.error || 'Recorded-file reader failed.'));
        }
      }
      if (message.type === 'complete' || message.type === 'failed') cleanupRecordedFileRead(readId, { kill: false });
    };
    entry.onExit = () => {
      for (const waiter of entry.waiters.values()) waiter.reject(new Error('Recorded-file reader exited unexpectedly.'));
      cleanupRecordedFileRead(readId, { kill: false });
    };
    entry.onError = (error) => {
      for (const waiter of entry.waiters.values()) waiter.reject(error);
      cleanupRecordedFileRead(readId);
    };
    utility.on?.('message', entry.onMessage);
    utility.on?.('exit', entry.onExit);
    utility.on?.('error', entry.onError);
    recordedFileReads.set(readId, entry);

    try {
      const readyPromise = waitForRecordedReadSignal(entry, 'ready');
      const preloadReadyPromise = waitForRecordedReadSignal(entry, 'preload-ready');
      utility.postMessage({
        type: 'initialize',
        readId,
        filePath: resolvedPath,
        game: request.game,
        purpose: request.purpose,
        recordingDirectory: resolvedRecordingDirectory,
        ...(committedRowLimit !== null ? { rowLimit: committedRowLimit } : {}),
        portRoles: ['eventsToPreload'],
      }, [channel.port1]);
      mainWindow.webContents.postMessage(
        'recorded-file-read-port',
        { readId, game: request.game },
        [channel.port2],
      );
      await readyPromise;
      await preloadReadyPromise;
      setImmediate(() => {
        if (recordedFileReads.get(readId) === entry) {
          try {
            utility.postMessage({ type: 'start', readId });
          } catch (error) {
            entry.onError(error);
          }
        }
      });
      return { readId };
    } catch (error) {
      cleanupRecordedFileRead(readId);
      throw error;
    }
  });

  ipcMain.handle('recorded-file-read-cancel', async (event, readId) => {
    if (!isCurrentMainRenderer(event.sender)) throw new Error('Recorded-file cancellation is allowed only from the active workspace.');
    if (typeof readId !== 'string' || !readId) throw new TypeError('Recorded-file read id is invalid.');
    const entry = recordedFileReads.get(readId);
    if (!entry || entry.ownerWebContentsId !== event.sender.id) throw new Error('Recorded-file read was not found.');
    try { entry.utility.postMessage({ type: 'cancel', readId }); } finally { cleanupRecordedFileRead(readId); }
  });
}

// Store active Python shells, Multiple concurrent Python processes
const activeShells = new Map();
let nextShellId = 0;

function getShellEntry(shellId) {
  return activeShells.get(shellId) || null;
}

function emitPythonStart(shellId, entry) {

  const payload = {
    script: entry.script,
    args: entry.args,
    keepAlive: entry.keepAlive,
    pythonPath: entry.pythonPath,
    startedAt: entry.startedAt,
  };

  mainWindow.webContents.send('python-start', shellId, payload);
}

function finalizeShell(shellId, extra = {}) {
  const entry = activeShells.get(shellId);
  if (!entry || entry.finalized) {
    return;
  }

  entry.finalized = true;
  activeShells.delete(shellId);

  if (entry.pyshell && typeof entry.pyshell.removeAllListeners === 'function') {
    entry.pyshell.removeAllListeners();
  }
  entry.pyshell = null;

  const finishedAt = Date.now();
  const payload = {
    script: entry.script,
    args: entry.args,
    keepAlive: entry.keepAlive,
    pythonPath: entry.pythonPath,
    startedAt: entry.startedAt,
    finishedAt,
    durationMs: finishedAt - entry.startedAt,
    lastMessageAt: entry.lastMessageAt,
    messageCount: entry.messageCount,
    stopRequestedBy: entry.stopRequestedBy || null,
    reason: extra.reason || 'unknown',
    exitCode: extra.exitCode ?? null,
    signal: extra.signal ?? null,
    error: extra.error,
  };

  const logMessage = `Python shell ${shellId} (${entry.script}) ended [reason=${payload.reason}]`;
  if (payload.error) {
    console.error(logMessage, payload);
  } else if (devMode) {
    console.info(logMessage, payload);
  }

  if (mainWindow) {
    mainWindow.webContents.send('python-end', shellId, payload);
  }
}

function createWindow() {
  mainWindow = new BrowserWindow({
    title: productName,
    width: 1066, height: 720,
    minWidth: 1066,
    minHeight: 720,
    frame: false,
    thickFrame: true,
    backgroundColor: '#0a0a0f',
    show: false,
    webPreferences: {
      //To send messages to the listener created above, you can use the ipcRenderer.send API. 
      // By default, the renderer process has no Node.js or Electron module access. 
      // As an app developer, you need to choose which APIs to expose from your preload script using the contextBridge API.
      // !!!!!! We don't directly expose the whole ipcRenderer.send API for security reasons. Make sure to limit the renderer's access to Electron APIs as much as possible.
      preload: path.join(__dirname, '../electron/training-preload.js'),
      contextIsolation: true,
      nodeIntegration: false,
      sandbox: false,
    }
  });

  configureScreenCapture(mainWindow);
  mainWindow.loadURL(rendererURL);
  const ownerWebContentsId = mainWindow.webContents.id;
  mainWindow.webContents.on('destroyed', () => {
    cancelRecordedFileReadsForOwner(ownerWebContentsId);
    if (recordingManager?.isOwnedBy(ownerWebContentsId)) {
      void recordingManager.shutdownAll();
    }
  });

  const sendWindowState = () => {
    if (mainWindow && !mainWindow.isDestroyed()) {
      mainWindow.webContents.send('window-maximized-changed', mainWindow.isMaximized());
    }
  };

  mainWindow.once('ready-to-show', () => {
    mainWindow?.show();
    sendWindowState();
  });
  mainWindow.on('maximize', sendWindowState);
  mainWindow.on('unmaximize', sendWindowState);
  mainWindow.on('closed', () => {
    mainWindow = null;
    if (process.platform !== 'darwin' && !isAppQuitting) app.quit();
  });
}

// start running Python scripts
function resolveScriptDirectory(customPath) {
  if (app.isPackaged) {
    const packagedBase = path.join(process.resourcesPath, 'py-scripts');
    if (customPath && path.isAbsolute(customPath) && fs.existsSync(customPath)) {
      return customPath;
    }
    return packagedBase;
  }

  if (customPath) {
    if (path.isAbsolute(customPath) && fs.existsSync(customPath)) {
      return customPath;
    }

    const viaApp = path.join(app.getAppPath(), customPath);
    if (fs.existsSync(viaApp)) {
      return viaApp;
    }

    const viaCwd = path.resolve(process.cwd(), customPath);
    if (fs.existsSync(viaCwd)) {
      return viaCwd;
    }
  }

  return app.isPackaged
    ? path.join(process.resourcesPath, 'py-scripts')
    : path.join(__dirname, '../src/py-scripts');
}

ipcMain.handle('run-python-script', (event, script, options = {}) => {
  try {
    const shellId = nextShellId++;

    const pythonPath = options.pythonPath || getPythonExecutable();
    const scriptDirectory = resolveScriptDirectory(options.scriptPath);
    const shellOptions = {
      ...options,
      pythonPath,
      scriptPath: scriptDirectory,
    };

    const shellArgs = Array.isArray(options.args) ? [...options.args] : [];
    shellOptions.args = shellArgs;
    const keepAlive = shellArgs.includes('--stream');

    const pyshell = new PythonShell(script, shellOptions);

    const entry = {
      shellId,
      pyshell,
      script,
      args: shellArgs,
      keepAlive,
      pythonPath,
      startedAt: Date.now(),
      lastMessageAt: null,
      messageCount: 0,
      stopRequestedBy: null,
      finalized: false,
    };

    activeShells.set(shellId, entry);
    emitPythonStart(shellId, entry);

    pyshell.on('message', (message) => {
      const shellEntry = getShellEntry(shellId);
      if (shellEntry) {
        shellEntry.lastMessageAt = Date.now();
        shellEntry.messageCount += 1;
      }
      if (mainWindow) {
        mainWindow.webContents.send('python-message', shellId, message);
      }
    });

    if (!keepAlive) {
      pyshell.end((err) => {
        if (err) {
          console.error(`Python shell ${shellId} ended with error:`, err);
        }
      });
    }

    pyshell.on('close', (code, signal) => {
      const shellEntry = getShellEntry(shellId);
      const reason = shellEntry && shellEntry.stopRequestedBy ? 'terminated' : 'close';
      finalizeShell(shellId, {
        reason,
        exitCode: code ?? null,
        signal: signal ?? null,
      });
    });

    pyshell.on('error', (error) => {
      console.error(`Python shell ${shellId} error:`, error);
      finalizeShell(shellId, {
        reason: 'error',
        error: error && error.message ? error.message : String(error),
      });
    });

    return {
      shellId,
      metadata: {
        script,
        args: shellArgs,
        keepAlive,
        pythonPath,
        startedAt: entry.startedAt,
      },
    };
  } catch (error) {
    console.error('Failed to start python script', {
      script,
      options,
      error,
    });
    throw error;
  }
});

ipcMain.handle('write-temp-file', async (event, options = {}) => {
  const {
    content,
    directory,
    prefix = 'acla_temp',
    extension = '.json'
  } = options;

  if (typeof content !== 'string') {
    throw new Error('write-temp-file: content must be a string');
  }

  const baseDir = directory
    ? path.resolve(directory)
    : path.join(app.getPath('userData'), 'acla-temp');

  await fs.promises.mkdir(baseDir, { recursive: true });

  const safeExtension = extension.startsWith('.') ? extension : `.${extension}`;
  const fileName = `${prefix}_${Date.now()}_${Math.random().toString(16).slice(2)}${safeExtension}`;
  const fullPath = path.join(baseDir, fileName);

  await fs.promises.writeFile(fullPath, content, 'utf8');

  return {
    success: true,
    path: fullPath
  };
});

ipcMain.handle('delete-temp-file', async (event, filePath) => {
  if (!filePath) {
    return { success: false, error: 'No file path provided' };
  }

  try {
    await fs.promises.unlink(filePath);
    return { success: true };
  } catch (error) {
    if (error.code === 'ENOENT') {
      return { success: true, skipped: true };
    }
    return { success: false, error: error.message };
  }
});

ipcMain.handle('validate-telemetry-file', async (event, filePath) => {
  if (typeof filePath !== 'string' || !filePath || !path.isAbsolute(filePath)) {
    return {
      exists: false,
      readable: false,
      hasData: false,
      size: 0,
      error: 'Telemetry file path must be absolute',
    };
  }

  try {
    const stat = await fs.promises.stat(filePath);
    if (!stat.isFile()) {
      return {
        exists: true,
        readable: false,
        hasData: false,
        size: 0,
        error: 'Telemetry path is not a file',
      };
    }

    const handle = await fs.promises.open(filePath, 'r');
    await handle.close();
    return {
      exists: true,
      readable: true,
      hasData: stat.size > 0,
      size: stat.size,
    };
  } catch (error) {
    const missing = error && error.code === 'ENOENT';
    return {
      exists: !missing,
      readable: false,
      hasData: false,
      size: 0,
      error: error && error.message ? error.message : String(error),
    };
  }
});

//renderer process send message to a python shell
ipcMain.handle('send-message-to-python', async (event, shellId, message) => {
  const shellEntry = getShellEntry(shellId);
  const pyshell = shellEntry && shellEntry.pyshell;
  if (!pyshell) {
    console.warn(`Attempted to send message to missing python shell ${shellId}`);
    return { success: false, error: `Python shell ${shellId} not found` };
  }
  try {
    pyshell.send(message);
    return { success: true };
  } catch (error) {
    console.error(`Failed to send message to python shell ${shellId}:`, error);
    return { success: false, error: error?.message || 'Unknown error sending message' };
  }
});

ipcMain.handle('stop-python-script', async (event, shellId, initiator = 'renderer') => {
  const shellEntry = getShellEntry(shellId);
  const pyshell = shellEntry && shellEntry.pyshell;
  if (!pyshell) {
    return { success: false, error: `Python shell ${shellId} not found` };
  }

  try {
    if (shellEntry) {
      const resolvedInitiator = initiator || (event?.senderFrame?.url ?? 'renderer');
      shellEntry.stopRequestedBy = resolvedInitiator;
    }

    if (typeof pyshell.terminate === 'function') {
      pyshell.terminate();
    } else if (pyshell.childProcess && typeof pyshell.childProcess.kill === 'function') {
      pyshell.childProcess.kill();
    } else {
      return { success: false, error: 'Unable to terminate python shell' };
    }

    return { success: true };
  } catch (error) {
    console.error(`Failed to stop python shell ${shellId}:`, error);
    return { success: false, error: error?.message || 'Unknown error stopping python shell' };
  }
});

function isMainWindowSender(event) {
  return Boolean(
    mainWindow
    && !mainWindow.isDestroyed()
    && event.sender === mainWindow.webContents
  );
}

ipcMain.handle('window-control', (event, action) => {
  if (!isMainWindowSender(event)) return { success: false, isMaximized: false };

  switch (action) {
    case 'minimize':
      mainWindow.minimize();
      break;
    case 'toggle-maximize':
      if (mainWindow.isMaximized()) mainWindow.unmaximize();
      else mainWindow.maximize();
      break;
    case 'close':
      mainWindow.close();
      break;
    case 'is-maximized':
      return mainWindow.isMaximized();
    default:
      return { success: false, isMaximized: mainWindow.isMaximized() };
  }

  return { success: true, isMaximized: mainWindow?.isMaximized() || false };
});

app.on('ready', () => {
  protocol.handle(TRAINING_MEDIA_SCHEME, serveTrainingMedia);
  registerRecordingIpc();
  createWindow();
});

app.on('before-quit', (event) => {
  if (!quitAfterRecordingShutdown && recordingManager?.hasActiveSession()) {
    event.preventDefault();
    isAppQuitting = true;
    for (const readId of Array.from(recordedFileReads.keys())) cleanupRecordedFileRead(readId);
    void recordingManager.shutdownAll().finally(() => {
      quitAfterRecordingShutdown = true;
      app.quit();
    });
    return;
  }
  isAppQuitting = true;
  for (const readId of Array.from(recordedFileReads.keys())) cleanupRecordedFileRead(readId);
});

app.on('window-all-closed', () => {
  if (process.platform !== 'darwin') {
    app.quit();
  }
});

app.on('activate', () => {
  if (mainWindow === null) {
    createWindow();
  }
});
