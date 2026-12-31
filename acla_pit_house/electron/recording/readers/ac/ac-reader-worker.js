'use strict';

const { AcPythonReader } = require('./ac-python-reader');
const { runPythonStreamWorker } = require('../python-stream-worker');

function runAcReaderWorker(parentPort) {
  runPythonStreamWorker('ac', AcPythonReader, parentPort);
}

runAcReaderWorker();

module.exports = { runAcReaderWorker };
