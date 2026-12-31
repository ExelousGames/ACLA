'use strict';

const { getPythonReaderLaunchConfig } = require('../python-reader-config');

function getReaderLaunchConfig(options) {
  return getPythonReaderLaunchConfig({ game: 'acc', label: 'ACC', scriptName: 'ACCMemoryExtractor.py' }, options);
}

module.exports = { getReaderLaunchConfig };
