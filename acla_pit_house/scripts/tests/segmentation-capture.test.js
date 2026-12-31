const assert = require('node:assert/strict');
const { EventEmitter } = require('node:events');
const fs = require('node:fs/promises');
const os = require('node:os');
const path = require('node:path');
const { test } = require('node:test');
const { setTimeout: delay } = require('node:timers/promises');
const { deflateSync } = require('node:zlib');
const { registerSegmentationCapture } = require('../../electron/segmentation/capture');
const { installCompanion } = require('../../electron/segmentation/companion');
const { projectAnnotations, savePair } = require('../../electron/segmentation/export');

async function temporaryDirectory(t) {
    const root = await fs.mkdtemp(path.join(os.tmpdir(), 'kestrel-capture-'));
    t.after(() => fs.rm(root, { recursive: true, force: true }));
    return root;
}

// The same CSP envelope and R8 DX10 layout as the live Monza captures.
function mask(row, height = 4) {
    const data = Buffer.alloc(148 + row.length * height);
    data.write('DDS ');
    data.writeUInt32LE(height, 12);
    data.writeUInt32LE(row.length, 16);
    data.write('DX10', 84);
    data.writeUInt32LE(61, 128);
    for (let y = 0; y < height; y++) data.set(row, 148 + row.length * y);
    const header = Buffer.alloc(5);
    header[0] = 2;
    header.writeUInt32LE(data.length, 1);
    return Buffer.concat([header, deflateSync(data)]);
}
const nativeImage = {
    createFromBuffer: () => ({
        getSize: () => ({ width: 8, height: 4 }),
        resize: () => ({ toJPEG: () => Buffer.from('preview') }),
    }),
};
const png = Buffer.from('original game frame');
const surface = mask([20, 20, 20, 20, 20, 20, 19, 19]);
const visible = mask([10, 10, 21, 21, 22, 22, 11, 11]);
const empty = mask(Array(8).fill(0));
const grids = mask([0, 0, 6, 6, 6, 6, 15, 15]);

test('retains road under adjacent cars, removes the cockpit and emits overlapping driving-use polygons', () => {
    const { shapes } = projectAnnotations(nativeImage, [png, surface, visible, empty]);
    assert.deepEqual(shapes.map(shape => shape.label), [
        'asphalt road', 'directly drivable', 'asphalt road', 'alternative road',
        'car interior', 'car', 'car', 'white line',
    ]);
    assert.deepEqual(shapes[0].points, [[2, 0], [6, 0], [6, 4], [2, 4]]);
    assert.deepEqual(shapes[1].points, shapes[0].points);
    assert.deepEqual(shapes[5].points, [[2, 0], [4, 0], [4, 4], [2, 4]]);
    assert.deepEqual(shapes[6].points, [[4, 0], [6, 0], [6, 4], [4, 4]]);
});

test('keeps whole fence and truss polygons over the road, cars and markings visible through them', () => {
    const { shapes } = projectAnnotations(nativeImage, [png, surface, visible, grids]);
    const points = label => shapes.find(shape => shape.label === label).points;
    assert.deepEqual(points('fence'), [[2, 0], [6, 0], [6, 4], [2, 4]]);
    assert.deepEqual(points('fence'), points('directly drivable'));
    assert.equal(shapes.filter(shape => shape.label === 'car').length, 2);
    assert.deepEqual(points('overhead truss structure'), points('white line'));
    assert.deepEqual(points('white line'), points('alternative road'));
});

test('traces the sky and buildings behind netting without cutting them into wire-sized patches', () => {
    const background = mask([9, 9, 9, 9, 14, 14, 14, 14]);
    const net = mask([0, 6, 6, 6, 6, 6, 6, 0]);
    const { shapes } = projectAnnotations(nativeImage, [png, background, background, net]);
    assert.deepEqual(shapes.map(({ label, points }) => [label, points[0][0], points[1][0]]), [
        ['sky', 0, 4], ['buildings', 4, 8], ['fence', 1, 7],
    ]);
    assert.throws(() => projectAnnotations(nativeImage, [png, background, background, mask([6, 6])]), /dimensions/);
});

test('rejects mismatched, damaged and empty masks before saving a training example', () => {
    for (const invalid of [mask([1, 1, 1, 1], 8), visible.subarray(0, 10), mask(Array(8).fill(9)), visible]) {
        assert.throws(() => projectAnnotations(nativeImage, [png, invalid, visible, empty]));
    }
});

test('installs only into a CSP game directory and protects modified companion files', async t => {
    const root = await temporaryDirectory(t);
    await assert.rejects(installCompanion(root), /acs.exe/);
    const sdk = path.join(root, 'extension', 'internal', 'lua-sdk', 'ac_apps');
    await fs.mkdir(sdk, { recursive: true });
    await fs.writeFile(path.join(root, 'acs.exe'), '');
    await fs.writeFile(path.join(sdk, 'lib.lua'), '');
    const directory = await installCompanion(root);
    assert.equal(await installCompanion(root), directory);
    const rules = path.join(directory, 'labels.lua');
    await fs.writeFile(rules, 'custom');
    await assert.rejects(installCompanion(root), /differs/);
    assert.equal(await fs.readFile(rules, 'utf8'), 'custom');
});

test('only the main workspace can capture and only into a dialog-selected folder', async t => {
    const root = await temporaryDirectory(t);
    const output = path.join(root, 'selected');
    const exchange = path.join(root, 'Assetto Corsa', 'cfg', 'extension', 'state', 'KestrelSegmentation');
    await fs.mkdir(output);
    const owner = Object.assign(new EventEmitter(), { mainFrame: {} });
    const handlers = {};
    let game = 'acc';
    registerSegmentationCapture({
        app: { getPath: () => root }, getMainWindow: () => ({ webContents: owner, isDestroyed: () => false }),
        ipcMain: { handle: (name, fn) => { handlers[name] = fn; } },
        dialog: { showOpenDialog: async () => ({ filePaths: [output] }) },
        nativeImage, detectGame: async () => game,
    });
    const call = async name => handlers['segmentation-' + name]({ sender: owner, senderFrame: owner.mainFrame }, root);
    assert.throws(() => handlers['segmentation-folder']({ sender: owner, senderFrame: {} }), /main workspace/);
    await assert.rejects(call('frame'), /output folder/);
    assert.equal(await call('folder'), output);
    await assert.rejects(call('frame'), /no longer running/);
    game = 'ac';
    const result = call('frame');
    await assert.rejects(call('frame'), /already in progress/);
    let token;
    for (let i = 0; i < 100 && !token; i++) {
        await delay(10);
        token = await fs.readFile(path.join(exchange, 'request.txt'), 'utf8').catch(() => null);
    }
    assert.match(token, /^[a-f0-9]{32}$/);
    const prefix = path.join(exchange, token);
    await fs.writeFile(prefix + '.png', png);
    await fs.writeFile(prefix + '-surface.z', surface);
    await fs.writeFile(prefix + '-scene.z', visible);
    await fs.writeFile(prefix + '-grid.z', grids);
    await fs.writeFile(prefix + '.txt', 'ready-grid');
    const { stem, shapes } = await result;
    assert.deepEqual(await fs.readdir(exchange), []);
    const base = path.join(output, stem);
    assert.deepEqual(await fs.readFile(base + '.png'), png);
    const data = JSON.parse(await fs.readFile(base + '.json', 'utf8'));
    assert.equal(data.imagePath, stem + '.png');
    assert.equal(data.imageWidth, 8);
    assert.equal(data.imageHeight, 4);
    assert.deepEqual(data.shapes, shapes);
    assert.ok(data.shapes.some(shape => shape.label === 'fence'));
    assert.ok(shapes.every(shape => shape.shape_type === 'polygon' && shape.points.length >= 3));
    const next = call('frame');
    await call('stop');
    assert.equal(await next, null);
    assert.equal((await fs.readdir(output)).length, 2);
});

test('removes the newly created pair on failed image write', async t => {
    const output = await temporaryDirectory(t);
    await assert.rejects(savePair(output, null, { shapes: [], width: 8, height: 4 }));
    assert.deepEqual(await fs.readdir(output), []);
});
