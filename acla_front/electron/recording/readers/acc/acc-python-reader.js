'use strict';

const { PythonStreamReader } = require('../python-stream-reader');
const { AccAdapter } = require('./acc-adapter');

class AccPythonReader extends PythonStreamReader {
  constructor(options, dependencies) {
    super({ game: 'acc', label: 'ACC', adapter: new AccAdapter() }, options, dependencies);
  }
}

module.exports = { AccPythonReader };
