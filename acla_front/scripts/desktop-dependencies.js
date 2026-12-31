// React bundles the renderer. The main process and workers use only the pure JS
// modules listed in build.files, so skip rebuilding and collecting the full web dependency tree.
module.exports = () => false;
