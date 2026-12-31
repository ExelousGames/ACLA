'use strict';

const { AccPythonReader } = require('./acc-python-reader');
const { runPythonStreamWorker } = require('../python-stream-worker');

function runAccReaderWorker(parentPort) {
  runPythonStreamWorker('acc', AccPythonReader, parentPort);
}

runAccReaderWorker();

module.exports = { runAccReaderWorker };
