const { installCompanion, requestFrame } = require('./companion');
const { projectAnnotations, savePair } = require('./export');

function registerSegmentationCapture({ app, ipcMain, dialog, nativeImage, getMainWindow, detectGame }) {
  let folder = null;
  let pending = null;
  function handle(name, operation) {
    ipcMain.handle('segmentation-' + name, event => {
      const window = getMainWindow();
      if (!window || window.isDestroyed() || event.sender !== window.webContents
          || event.senderFrame !== window.webContents.mainFrame) {
        throw new Error('Segmentation capture is available only in the main workspace.');
      }
      return operation(window);
    });
  }

  handle('folder', async window => {
    const result = await dialog.showOpenDialog(window, {
      title: 'Choose segmentation output folder', properties: ['openDirectory', 'createDirectory'],
    });
    if (result.canceled) return null;
    folder = result.filePaths[0];
    return folder;
  });

  handle('install', async window => {
    const result = await dialog.showOpenDialog(window, {
      title: 'Choose the Assetto Corsa folder containing acs.exe',
      buttonLabel: 'Install Kestrel Segmentation', properties: ['openDirectory'],
    });
    return result.canceled ? null : installCompanion(result.filePaths[0]);
  });

  handle('stop', () => pending?.abort());
  handle('frame', async window => {
    if (!folder) throw new Error('Choose an output folder first.');
    if (pending) throw new Error('A capture is already in progress.');
    const output = folder;
    const controller = new AbortController();
    pending = controller;
    const cancel = () => controller.abort();
    const owner = window.webContents;
    owner.once('destroyed', cancel);
    owner.once('render-process-gone', cancel);
    owner.once('did-start-loading', cancel);
    try {
      if (await detectGame() !== 'ac') throw new Error('Assetto Corsa is no longer running.');
      const images = await requestFrame(app.getPath('documents'), controller.signal);
      if (!images || controller.signal.aborted) return null;
      const result = projectAnnotations(nativeImage, images);
      const { frame, previewShapes, width, height } = result;
      const preview = frame.resize({ width: Math.min(width, 960) }).toJPEG(88).toString('base64');
      const stem = await savePair(output, images[0], result);
      return { stem, shapes: previewShapes, width, height, preview };
    } catch (error) {
      if (controller.signal.aborted) return null;
      throw error;
    } finally {
      pending = null;
      owner.removeListener('destroyed', cancel);
      owner.removeListener('render-process-gone', cancel);
      owner.removeListener('did-start-loading', cancel);
    }
  });
}

module.exports = { registerSegmentationCapture };
