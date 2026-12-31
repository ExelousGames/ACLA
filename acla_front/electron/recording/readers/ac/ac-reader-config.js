'use strict';

const { getPythonReaderLaunchConfig } = require('../python-reader-config');
const { recordingStartFailure } = require('../../recording-protocol');

function getReaderLaunchConfig(options = {}) {
  if ((options.platform ?? process.platform) !== 'win32') {
    return recordingStartFailure('unsupported-recording-game', 'Assetto Corsa live telemetry requires Windows.');
  }
  return getPythonReaderLaunchConfig({ game: 'ac', label: 'Assetto Corsa', scriptName: 'ac_shared_memory.py' }, options);
}

module.exports = { getReaderLaunchConfig };
