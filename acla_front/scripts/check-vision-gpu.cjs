// Run with: npx electron scripts/check-vision-gpu.cjs
// Exercises the actual WGSL and ONNX IO binding in a hidden Chromium window.
const { app, BrowserWindow } = require('electron');
const fs = require('fs');
const path = require('path');
const http = require('http');
const ts = require('typescript');
const root = path.resolve(__dirname, '..');
const live = 'views/live-session/track-vision/';
const shared = ['vision-gpu-input', 'vision-gpu-depth', 'vision-gpu-segments', 'vision-gpu-queue',
    'vision-decoding', 'vision-config', 'vision-colors', 'yolo-segmentation'];
const files = [...shared.map(name => 'common/vision/' + name), live + 'vision-config', live + 'track-position-model'];
const modules = files.map((id) => `${JSON.stringify(id)}: function(require, exports) {\n${ts.transpileModule(
    fs.readFileSync(path.join(root, 'src', id + '.ts'), 'utf8'), { compilerOptions: { target: ts.ScriptTarget.ES2020, module: ts.ModuleKind.CommonJS } },
).outputText}\n}`).join(',');
// Position checks construct the model with an inspecting session, without fetching backend weights.
const bundle = `const modules = {${modules}, '${live}backend-vision-model': () => {}, 'common/vision/vision-assets': () => {},
    '${live}track-vision-model': (_require, exports) => { exports.GpuInferenceError = Error; }}, cache = {};
    function require(id) {
        if (!cache[id]) {
            const base = id.slice(0, id.lastIndexOf('/') + 1);
            cache[id] = {};
            modules[id](name => require(name.startsWith('./') ? base + name.slice(2) : name), cache[id]);
        }
        return cache[id];
    }`;
const server = http.createServer((req, res) => {
    const relative = decodeURIComponent(new URL(req.url, 'http://localhost').pathname).slice(1);
    const filename = path.resolve(root, relative);
    if (relative === '') { res.end('<!doctype html><title>Vision GPU checks</title>'); return; }
    if (!filename.startsWith(root + path.sep)) { res.writeHead(403).end(); return; }
    res.setHeader('Content-Type', filename.endsWith('.mjs') ? 'text/javascript' : filename.endsWith('.wasm') ? 'application/wasm' : 'application/octet-stream');
    const stream = fs.createReadStream(filename);
    stream.on('error', () => res.writeHead(404).end()); stream.pipe(res);
});
async function checks() {
    const { VisionGpuInput, imageGeometry } = require('common/vision/vision-gpu-input');
    const { GpuDepth, readDepthValues } = require('common/vision/vision-gpu-depth');
    const { GpuSegments, GpuLayeredSegments, readSegmentInstances } = require('common/vision/vision-gpu-segments');
    const { decodeSegments } = require('common/vision/vision-decoding');
    const { TrackPositionModel } = require('views/live-session/track-vision/track-position-model');
    const assert = (condition, text) => { if (!condition) throw new Error(text); };
    const close = (actual, expected, label) => assert(Math.abs(actual - expected) < 0.00001, `${label}: ${actual} != ${expected}`);
    const adapter = await navigator.gpu.requestAdapter({ powerPreference: 'high-performance' });
    assert(adapter, 'A WebGPU adapter is required');
    const device = await adapter.requestDevice();
    const errors = [];
    device.addEventListener('uncapturederror', (event) => errors.push(event.error.message));
    device.pushErrorScope('validation');
    const segmentChecks = [];
    const upload = (value) => {
        const buffer = device.createBuffer({ size: value.data.byteLength, usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST });
        device.queue.writeBuffer(buffer, 0, value.data);
        return { dims: value.dims, type: 'float32', location: 'gpu-buffer', gpuBuffer: buffer };
    };
    const checkSegments = async (name, predictions, prototypes, threshold = 0.5, classCount = 2) => {
        const p = upload(predictions), m = upload(prototypes);
        const gpu = new GpuSegments(device, p, m, 64, threshold, classCount);
        try {
            const expected = decodeSegments(predictions, prototypes, 64, threshold, classCount);
            const actual = await gpu.read();
            const validation = await device.popErrorScope();
            assert(!validation, validation?.message);
            device.pushErrorScope('validation');
            assert(actual.length === expected.instances.length, `${name}: instance count ${actual.length} != ${expected.instances.length}`);
            actual.forEach((item, i) => {
                const reference = expected.instances[i];
                assert(item.classId === reference.classId, `${name}: class/order ${i}`);
                close(item.confidence, reference.confidence, `${name}: confidence ${i}`);
                item.box.forEach((value, c) => close(value, reference.box[c], `${name}: box ${i}/${c}`));
                assert(item.mask.every((value, pixel) => value === reference.mask[pixel]), `${name}: mask ${i}`);
            });
            segmentChecks.push({ name, instances: actual.length });
        } finally { await gpu.dispose(); p.gpuBuffer.destroy(); m.gpuBuffer.destroy(); }
    };
    const prototypes = { dims: [1, 2, 7, 9], data: Float32Array.from({ length: 126 }, (_, i) => (i % 7 - 3) / 4) };
    const rows = [
        [0, 0, 64, 64, 0.9, 0, 1, -1],
        [0, 0, 64, 64, 0.9, 0, -1, 1],
        [0, 0, 64, 64, 0.85, 1, 0.5, 1],
        [8, 16, 40, 48, 0.8, 0, 1, 0.5],
        [16, 8, 48, 40, 0.7, 1, -1, -0.5],
        [0, 0, 64, 64, 0.6, 0, 0, 0],
        [0, 0, 64, 64, 0.1, 0, 1, 1],
        [0, 0, 64, 64, 0.99, 1, NaN, 1],
        [0, 0, 64, 64, NaN, 0, 1, 1],
        [20, 20, 10, 10, 0.98, 0, 1, 1],
        [-8, -8, 80, 80, 1, 1, 1, 1],
    ];
    const e2e = { dims: [1, rows.length, 8], data: new Float32Array(rows.flat()) };
    await checkSegments('end-to-end, ties, crops, invalid values, odd mask dimensions', e2e, prototypes);
    await checkSegments('float32 confidence threshold boundary', e2e, prototypes, 0.9);
    await checkSegments('empty detections', { dims: e2e.dims, data: e2e.data.map((value, i) => i % 8 === 4 ? 0.1 : value) }, prototypes);
    const rawRows = rows.map(([x1, y1, x2, y2, score, label, ...coefficients]) =>
        [(x1 + x2) / 2, (y1 + y2) / 2, x2 - x1, y2 - y1, label === 0 ? score : 0, label === 1 ? score : 0, ...coefficients]);
    const rawPredictions = { dims: [1, 8, rawRows.length], data: Float32Array.from({ length: 8 * rawRows.length }, (_, i) => rawRows[i % rawRows.length][Math.floor(i / rawRows.length)]) };
    await checkSegments('raw class-aware NMS and invalid coefficients', rawPredictions, prototypes);
    const many = Array.from({ length: 350 }, (_, i) => [0, 0, 64, 64, i < 300 ? 0.9 : 0.8, 0, 1, -1]);
    await checkSegments('end-to-end 30-instance cap', { dims: [1, 350, 8], data: new Float32Array(many.flat()) }, prototypes);
    const rawMany = many.map(([x1, y1, x2, y2, score, , a, b], i) => [32, 32, 64, 64, i < 300 ? score : 0, i < 300 ? 0 : score, a, b]);
    await checkSegments('raw top-300 cap and complete suppression', { dims: [1, 8, 350],
        data: Float32Array.from({ length: 8 * 350 }, (_, i) => rawMany[i % 350][Math.floor(i / 350)]) }, prototypes);
    const checkLayeredSegments = async () => {
        const surfaceRect = [0, 0.125, 1, 0.75];
        const routeRect = [0, 0.25, 1, 0.5];
        const buffers = [];
        const layers = [];
        let layered;
        const createLayer = (box, label, resolution, modelSize, rect, classOffset) => {
            const predictions = upload({ dims: [1, 1, 7], data: new Float32Array([...box, 0.9, label, 1]) });
            const prototypes = upload({ dims: [1, 1, resolution, resolution], data: new Float32Array(resolution ** 2).fill(1) });
            buffers.push(predictions.gpuBuffer, prototypes.gpuBuffer);
            layers.push({ gpu: new GpuSegments(device, predictions, prototypes, modelSize, 0.5, 2), rect, classOffset });
        };
        try {
            createLayer([0, 8, 64, 56], 0, 8, 64, surfaceRect, 0);
            createLayer([0, 8, 16, 24], 1, 4, 32, routeRect, 2);
            layered = new GpuLayeredSegments(layers, () => {});
            const frame = { task: 'segment', width: layered.width, height: layered.height, instances: [], gpu: layered };
            const [instances, concurrent] = await Promise.all([readSegmentInstances(frame), readSegmentInstances(frame)]);
            assert(instances === concurrent && instances.length === 2, 'layered segmentation shares a complete readback');
            assert(instances[0].classId === 0 && instances[1].classId === 3, 'layered segmentation class offsets');
            assert(frame.width === 8 && frame.height === 8, 'layered segmentation output dimensions');
            [0, 0.125, 0.5, 0.875].forEach((value, i) => close(instances[1].box[i], value, `layered route box ${i}`));
            for (let i = 0; i < 64; i++) {
                const row = Math.floor(i / 8), column = i % 8;
                const insideSurface = row > 0 && row < 7;
                assert(instances[0].mask[i] === Number(insideSurface), `layered surface mask ${i}`);
                assert(instances[1].mask[i] === Number(insideSurface && column < 4), `layered route mask ${i}`);
            }
            segmentChecks.push({ name: 'layered remap, overlapping coverage and class order', instances: instances.length });
        } finally {
            if (layered) await layered.dispose();
            else await Promise.all(layers.map(({ gpu }) => gpu.dispose()));
            buffers.forEach((buffer) => buffer.destroy());
        }
    };
    await checkLayeredSegments();
    const download = async (buffer, count) => {
        const staging = device.createBuffer({ size: count * 4, usage: GPUBufferUsage.COPY_DST | GPUBufferUsage.MAP_READ });
        try {
            const encoder = device.createCommandEncoder(); encoder.copyBufferToBuffer(buffer, 0, staging, 0, count * 4);
            device.queue.submit([encoder.finish()]); await staging.mapAsync(GPUMapMode.READ);
            return new Float32Array(staging.getMappedRange()).slice();
        } finally { staging.destroy(); }
    };
    const runtime = { Tensor: { fromGpuBuffer: (gpuBuffer, options) => ({ gpuBuffer, ...options }) } };
    const positionRuntime = { Tensor: Object.assign(function (_type, data, dims) {
        return { data, dims, dispose() {} };
    }, { fromGpuBuffer: (gpuBuffer, options) => ({ gpuBuffer, ...options, dispose() {} }) }) };
    const positionChecks = [];
    for (const sequenceLength of [1, 3]) {
        let actualImages, actualReferences;
        const positionSession = {
            inputNames: ['images', 'references'],
            run: async (feeds) => {
                actualImages = await download(feeds.images.gpuBuffer, sequenceLength * 3 * 32 * 32);
                actualReferences = feeds.references.data.slice();
                return { deltas: { dims: [1, 1, 3], data: new Float32Array([1, -2, 3]), dispose() {} } };
            },
            release: async () => {},
        };
        const position = new TrackPositionModel(positionRuntime, positionSession, 'GPU check', 32, {}, sequenceLength, device);
        const capture = document.createElement('canvas');
        const reference = document.createElement('canvas'); reference.width = reference.height = 32;
        const expectedFrames = [];
        for (let step = 0; step < 6; step++) {
            if (step === 4) { position.resetHistory(); expectedFrames.length = 0; }
            // Includes ties-to-even rounding (21.5 -> 22), portrait, and square captures.
            [capture.width, capture.height] = [[64, 43], [43, 64], [32, 32]][step % 3];
            const paint = capture.getContext('2d');
            const gradient = paint.createLinearGradient(0, 0, capture.width, capture.height);
            gradient.addColorStop(0, `rgb(${step * 30}, 240, 120)`); gradient.addColorStop(1, '#402080');
            paint.fillStyle = gradient; paint.fillRect(0, 0, capture.width, capture.height);
            const context = reference.getContext('2d', { willReadFrequently: true });
            const roundEven = (value) => value % 1 === 0.5 ? 2 * Math.round(value / 2) : Math.round(value);
            const ratio = Math.min(32 / capture.width, 32 / capture.height);
            const width = roundEven(capture.width * ratio), height = roundEven(capture.height * ratio);
            context.fillStyle = 'rgb(114, 114, 114)'; context.fillRect(0, 0, 32, 32);
            context.imageSmoothingEnabled = true; context.imageSmoothingQuality = 'high';
            context.drawImage(capture, Math.floor((32 - width) / 2), Math.floor((32 - height) / 2), width, height);
            const rgba = context.getImageData(0, 0, 32, 32).data;
            const chw = Float32Array.from({ length: 3 * 32 * 32 }, (_, i) => rgba[(i % 1024) * 4 + Math.floor(i / 1024)] / 255);
            expectedFrames.push({ chw, step });
            if (expectedFrames.length > sequenceLength) expectedFrames.shift();
            const result = await position.detect(capture, { reference: { x: step, y: -step, z: step * 10 } });
            assert(result.referenceDelta.join(',') === '1,-2,3', 'Position output');
            const padded = [...Array(sequenceLength - expectedFrames.length).fill(expectedFrames[0]), ...expectedFrames];
            padded.forEach(({ chw, step }, index) => {
                chw.forEach((value, pixel) => close(actualImages[index * chw.length + pixel], value, 'Position RGB/history parity'));
                assert(actualReferences[index * 3] === step, 'Position image/reference alignment');
            });
        }
        await position.dispose();
        positionChecks.push({ sequenceLength, checks: 'CPU preprocessing parity, padding, rollover, reset, and image/reference alignment' });
    }
    const frame = document.createElement('canvas'); frame.width = 8; frame.height = 4;
    const paint = frame.getContext('2d'); paint.fillStyle = '#ff8040'; paint.fillRect(0, 0, 8, 4);
    const preprocessor = new VisionGpuInput(device, runtime, 8);
    const geometry = imageGeometry(frame, 8, true);
    preprocessor.prepare(frame, geometry, true);
    const input = await download(preprocessor.tensor.gpuBuffer, 192);
    const offscreen = new OffscreenCanvas(frame.width, frame.height);
    offscreen.getContext('2d').drawImage(frame, 0, 0);
    preprocessor.prepare(offscreen, imageGeometry(offscreen, 8, true), true);
    const workerInput = await download(preprocessor.tensor.gpuBuffer, 192);
    workerInput.forEach((value, index) => close(value, input[index], 'Offscreen recorded frame preprocessing'));
    const mean = [0.485, 0.456, 0.406], std = [0.229, 0.224, 0.225];
    [1, 128 / 255, 64 / 255].forEach((channel, i) => {
        close(input[i * 64 + 24], (channel - mean[i]) / std[i], 'RGB/CHW normalization');
        close(input[i * 64], (114 / 255 - mean[i]) / std[i], 'Letterbox padding');
    });
    const masked = { ...geometry, region: { width: 2, height: 2, mask: new Uint8Array([0, 1, 1, 1]) } };
    preprocessor.prepare(frame, masked, true);
    const excluded = await download(preprocessor.tensor.gpuBuffer, 192);
    close(excluded[16], (114 / 255 - mean[0]) / std[0], 'GPU input mask');
    close(excluded[20], (1 - mean[0]) / std[0], 'Retained input');
    let reads = 0, disposals = 0;
    const raw = new Float32Array([99, 99, 99, 99, 0, 1, 3, 7, 15, 31, -1, NaN, 99, 99, 99, 99]);
    const buffer = device.createBuffer({ size: raw.byteLength, usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST | GPUBufferUsage.COPY_SRC });
    device.queue.writeBuffer(buffer, 0, raw);
    const output = { dims: [1, 4, 4], type: 'float32', location: 'gpu-buffer', gpuBuffer: buffer,
        getData: async () => { reads++; return download(buffer, 16); }, dispose: () => { disposals++; buffer.destroy(); } };
    const gpu = new GpuDepth(device, output, geometry);
    const canvas = document.createElement('canvas'); canvas.width = 4; canvas.height = 2;
    const context = canvas.getContext('2d');
    gpu.draw(context, { x: 0, y: 1, width: 4, height: 2 }, 4, 2);
    assert(reads === 0, 'Rendering must not download depth');
    const range = await gpu.readRange(); close(range.near, 1 / 32, 'GPU minimum'); close(range.far, 1, 'GPU maximum');
    const colors = context.getImageData(0, 0, 4, 2).data;
    assert([59, 130, 246, 255].every((value, i) => colors[i] === value), `Far color: ${Array.from(colors.slice(0, 4))}`);
    assert([239, 68, 68, 255].every((value, i) => colors[20 + i] === value), 'Near color');
    const result = { task: 'depth', width: 4, height: 4, gpu };
    const values = await Promise.all([readDepthValues(result), readDepthValues(result)]);
    assert(reads === 1 && values[0] === values[1], 'Readback must be cached');
    assert(values[0][0] === 0 && values[0][10] === 0 && values[0][11] === 0, 'Padding and invalid values');
    await gpu.dispose(); await gpu.dispose(); assert(disposals === 1, 'Dispose exactly once');
    preprocessor.dispose();
    await device.queue.onSubmittedWorkDone();
    const validation = await device.popErrorScope(); assert(!validation, validation?.message);
    assert(!errors.length, errors.join('\n'));
    // ONNX 1.22 creates its device during session initialization. Borrow that exact device.
    const ort = await import('/node_modules/onnxruntime-web/dist/ort.webgpu.min.mjs');
    ort.env.wasm.wasmPaths = '/public/vision-runtime/'; ort.env.wasm.numThreads = 1;
    const session = await ort.InferenceSession.create('/public/vision-models/depth-anything-v2-small-252.onnx', {
        executionProviders: ['webgpu'], preferredOutputLocation: 'gpu-buffer',
    });
    const modelDevice = await ort.env.webgpu.device;
    modelDevice.addEventListener('uncapturederror', (event) => errors.push(event.error.message));
    const modelInput = new VisionGpuInput(modelDevice, ort, 252);
    const tensor = modelInput.prepare(frame, imageGeometry(frame, 252, true), true);
    const outputs = await session.run({ [session.inputNames[0]]: tensor });
    const modelDepth = new GpuDepth(modelDevice, outputs[session.outputNames[0]], geometry);
    modelDepth.draw(context, { x: 0, y: modelDepth.height / 4, width: modelDepth.width, height: modelDepth.height / 2 }, 4, 2);
    const modelRange = await modelDepth.readRange();
    assert(modelRange.near > 0 && modelRange.far >= modelRange.near, 'ONNX GPU depth range');
    const modelValues = await modelDepth.read();
    const validValues = modelValues.filter((value) => value > 0);
    close(Math.min(...validValues), modelRange.near, 'ONNX GPU/CPU minimum');
    close(Math.max(...validValues), modelRange.far, 'ONNX GPU/CPU maximum');
    modelDepth.draw(context, { x: 0, y: modelDepth.height / 4, width: modelDepth.width, height: modelDepth.height / 2 }, 4, 2);
    await modelDevice.queue.onSubmittedWorkDone();
    await modelDepth.dispose(); modelInput.dispose(); await session.release();
    assert(!errors.length, errors.join('\n'));
    return { adapter: adapter.info, checks: 'GPU segmentation parity, position preprocessing/history parity, masking, reduction, coloring, lazy readback, disposal, and actual ONNX GPU IO binding passed', segmentChecks, positionChecks, modelRange };
}
app.whenReady().then(async () => {
    let window;
    try {
        await new Promise((resolve) => server.listen(0, '127.0.0.1', resolve));
        window = new BrowserWindow({ show: false, webPreferences: { contextIsolation: true, nodeIntegration: false } });
        window.webContents.on('console-message', (_event, _level, message) => process.stderr.write(message + '\n'));
        await window.loadURL(`http://127.0.0.1:${server.address().port}/`);
        const result = await window.webContents.executeJavaScript(`(async () => { ${bundle}\nreturn await (${checks.toString()})(); })()`);
        process.stdout.write(JSON.stringify(result, null, 2) + '\n');
        app.exit(0);
    } catch (error) { process.stderr.write(String(error.stack || error) + '\n'); app.exit(1); }
    finally { server.close(); window?.destroy(); }
});
