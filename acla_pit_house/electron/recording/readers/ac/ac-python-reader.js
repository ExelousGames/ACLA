'use strict';

const { PythonStreamReader } = require('../python-stream-reader');
const { AcAdapter } = require('./ac-adapter');

class AcPythonReader extends PythonStreamReader {
  constructor(options, dependencies) {
    super({ game: 'ac', label: 'Assetto Corsa', adapter: new AcAdapter() }, options, dependencies);
  }
}

module.exports = { AcPythonReader };
