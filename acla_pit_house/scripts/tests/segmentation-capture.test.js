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
    return rowsMask(Array(height).fill(row));
}

function rowsMask(rows) {
    const width = rows[0].length;
    const data = Buffer.alloc(148 + width * rows.length);
    data.write('DDS ');
    data.writeUInt32LE(rows.length, 12);
    data.writeUInt32LE(width, 16);
    data.write('DX10', 84);
    data.writeUInt32LE(61, 128);
    rows.forEach((row, y) => data.set(row, 148 + width * y));
    const header = Buffer.alloc(5);
    header[0] = 2;
    header.writeUInt32LE(data.length, 1);
    return Buffer.concat([header, deflateSync(data)]);
}

function cameraFrame(width, height, brightness) {
    const bitmap = Buffer.alloc(width * height * 4, 255);
    if (brightness) {
        for (let i = 0; i < width * height; i++) {
            bitmap.fill(brightness(i % width, Math.floor(i / width)), i * 4, i * 4 + 3);
        }
    }
    return { createFromBuffer: () => ({
        getSize: () => ({ width, height }),
        toBitmap: () => bitmap,
        toJPEG: () => converted,
        resize: () => ({ toJPEG: () => Buffer.from('preview') }),
    }) };
}

const jpg = Buffer.from('ffd8ffe00001ffd9', 'hex');
const converted = Buffer.from('ffd8ffe00002ffd9', 'hex');
const nativeImage = cameraFrame(8, 4);
const surface = mask([20, 20, 20, 20, 20, 20, 19, 19]);
const visible = mask([10, 10, 21, 21, 22, 22, 11, 11]);
const empty = mask(Array(8).fill(0));
const grids = mask([0, 0, 6, 6, 6, 6, 15, 15]);

test('clips the preview and saved labels to the lit part of each mask', async t => {
    const camera = cameraFrame(8, 4, x => x >= 1 && x < 5 ? 24 : 4);
    const result = projectAnnotations(camera, [jpg, surface, visible, grids]);
    const output = await temporaryDirectory(t);
    const stem = await savePair(output, jpg, result);
    const { shapes } = JSON.parse(await fs.readFile(path.join(output, stem + '.json'), 'utf8'));
    assert.deepEqual(shapes.map(({ label, points }) => [label, points[0][0], points[1][0]]), [
        ['asphalt road', 2, 5], ['directly drivable', 2, 5], ['car interior', 1, 2],
        ['car', 2, 4], ['car', 4, 5], ['fence', 2, 5],
    ]);
    assert.deepEqual(result.previewShapes, shapes.map(({ label, points }) => ({ label, rings: [points] })));
});

test('leaves dark openings in the lit scenery and follows the same lane across a dark gap', () => {
    const camera = cameraFrame(12, 8, (x, y) => y === 4 || (y >= 1 && y <= 2 && x >= 1 && x <= 3) ? 0 : 60);
    const track = mask([13, 13, 13, 13, 13, 11, 1, 1, 1, 1, 1, 1], 8);
    const { shapes, previewShapes } = projectAnnotations(camera, [jpg, track, track, mask(Array(12).fill(0), 8)]);
    const forest = shapes.find(s => s.label === 'forest');
    assert.ok(!covers(forest.points, 2.5, 1.5));
    assert.equal(previewShapes.find(s => s.label === 'forest').rings.length, 2);
    assert.ok(shapes.every(s => !covers(s.points, 6.5, 4.5)));
    assert.equal(shapes.filter(s => s.label === 'directly drivable').length, 2);
    assert.ok(!shapes.some(s => s.label === 'alternative road'));
});

test('a dark frame with valid projected geometry has no visible annotations', () => {
    const { shapes, previewShapes } = projectAnnotations(cameraFrame(8, 4, () => 0), [jpg, surface, visible, grids]);
    assert.deepEqual(shapes, []);
    assert.deepEqual(previewShapes, []);
});

test('keeps a lit one-pixel stripe without spreading its light and smooths a single dark texel', () => {
    const camera = cameraFrame(16, 720, (x, y) => {
        if (x === 3) return 240;
        if (x < 8 || (x === 12 && y === 500)) return 0;
        return 18;
    });
    const road = mask([1, 1, 1, 11, ...Array(12).fill(1)], 720);
    const { shapes } = projectAnnotations(camera, [jpg, road, road, mask(Array(16).fill(0), 720)]);
    assert.deepEqual(shapes.map(s => s.label), ['white line', 'asphalt road', 'directly drivable']);
    assert.deepEqual(shapes[1].points, [[8, 0], [16, 0], [16, 720], [8, 720]]);
});

test('finishes classifying the lane before clipping a dark patch beside a short stripe', () => {
    const camera = cameraFrame(12, 7, (x, y) => y === 2 && x >= 8 ? 0 : 100);
    const rows = Array.from({ length: 7 }, () => Array(12).fill(1));
    rows[3].fill(11, 6, 8);
    const road = rowsMask(rows);
    const { shapes } = projectAnnotations(camera, [jpg, road, road, mask(Array(12).fill(0), 7)]);
    assert.ok(!shapes.some(s => s.label === 'alternative road'));
});

test('continues only the road across a dark car between lit stretches of asphalt', () => {
    const camera = cameraFrame(12, 8, (x, y) => (x >= 3 && x < 7 && y >= 4) || x >= 10 ? 0 : 60);
    const track = rowsMask([...Array(4).fill(Array(12).fill(3)), ...Array(4).fill(Array(12).fill(1))]);
    const cars = mask([0, 0, 0, 21, 21, 21, 21, 0, 0, 0, 22, 22], 8);
    const { shapes } = projectAnnotations(camera, [jpg, track, cars, mask(Array(12).fill(0), 8)]);
    const at = (x, y) => shapes.filter(s => covers(s.points, x + 0.5, y + 0.5)).map(s => s.label);
    assert.deepEqual(at(4, 2), ['car']);
    assert.deepEqual(at(4, 6), ['asphalt road', 'directly drivable']);
    assert.deepEqual(at(10, 6), []);
});

test('retains road under adjacent cars but excludes the cockpit and white line', () => {
    const { shapes } = projectAnnotations(nativeImage, [jpg, surface, visible, empty]);
    assert.deepEqual(shapes.map(shape => shape.label), [
        'asphalt road', 'directly drivable', 'white line', 'car interior', 'car', 'car',
    ]);
    assert.deepEqual(shapes[0].points, [[2, 0], [6, 0], [6, 4], [2, 4]]);
    assert.deepEqual(shapes[1].points, shapes[0].points);
    assert.deepEqual(shapes[2].points, [[6, 0], [8, 0], [8, 4], [6, 4]]);
    assert.deepEqual(shapes[4].points, [[2, 0], [4, 0], [4, 4], [2, 4]]);
    assert.deepEqual(shapes[5].points, [[4, 0], [6, 0], [6, 4], [4, 4]]);
});

test('keeps whole fence and truss polygons over the road, cars and markings visible through them', () => {
    const { shapes } = projectAnnotations(nativeImage, [jpg, surface, visible, grids]);
    const points = label => shapes.find(shape => shape.label === label).points;
    assert.deepEqual(points('fence'), [[2, 0], [6, 0], [6, 4], [2, 4]]);
    assert.deepEqual(points('fence'), points('directly drivable'));
    assert.equal(shapes.filter(shape => shape.label === 'car').length, 2);
    assert.deepEqual(points('overhead truss structure'), points('white line'));
    assert.ok(!shapes.some(shape => shape.label === 'alternative road'));
});

test('asphalt glimpsed only through a fence is not evidence of a second route', () => {
    const road = mask([1, 1, 8, 1, 1, 1, 1, 1]);
    const fence = [6, 6, 0, 0, 0, 0, 0, 0];
    const { shapes } = projectAnnotations(nativeImage, [jpg, road, road, mask(fence)]);
    assert.equal(shapes.filter(s => s.label === 'asphalt road').length, 2);
    assert.equal(shapes.filter(s => s.label === 'directly drivable').length, 1);
    assert.ok(!shapes.some(s => s.label === 'alternative road'));

    const partial = rowsMask([fence, fence, fence, Array(8).fill(0)]);
    const visible = projectAnnotations(nativeImage, [jpg, road, road, partial]);
    assert.deepEqual(visible.shapes.find(s => s.label === 'alternative road').points, [[0, 0], [2, 0], [2, 4], [0, 4]]);

    const nearerFence = mask([0, 0, 0, 6, 6, 6, 6, 6]);
    const open = projectAnnotations(nativeImage, [jpg, road, road, nearerFence]);
    assert.deepEqual(open.shapes.find(s => s.label === 'directly drivable').points, [[0, 0], [2, 0], [2, 4], [0, 4]]);
    assert.ok(!open.shapes.some(s => s.label === 'alternative road'));
});

test('assigns driving use by the closest lane, including pit and generic asphalt on older companions', () => {
    const road = mask([20, 20, 20, 19, 19, 1, 1, 20]);
    const paint = mask([20, 20, 11, 19, 19, 1, 11, 20]);
    const { shapes } = projectAnnotations(nativeImage, [jpg, road, paint, empty]);
    const spans = label => shapes.filter(s => s.label === label).map(s => [s.points[0][0], s.points[1][0]]);
    assert.deepEqual(spans('asphalt road'), [[0, 2], [3, 6], [7, 8]]);
    assert.deepEqual(spans('directly drivable'), [[3, 6]]);
    assert.deepEqual(spans('alternative road'), [[0, 2], [7, 8]]);
    assert.deepEqual(spans('white line'), [[2, 3], [6, 7]]);
});

test('chooses the nearest asphalt when the camera is over grass', () => {
    const road = mask([20, 3, 3, 3, 3, 1, 1, 1]);
    const { shapes } = projectAnnotations(nativeImage, [jpg, road, road, empty]);
    assert.deepEqual(shapes.find(s => s.label === 'directly drivable').points, [[5, 0], [8, 0], [8, 4], [5, 4]]);
    assert.deepEqual(shapes.find(s => s.label === 'alternative road').points, [[0, 0], [1, 0], [1, 4], [0, 4]]);
});

test('keeps the only road directly drivable after discarding an asphalt speck in the gravel', () => {
    const road = rowsMask([
        [8, 8, 8, 8, 8, 1, 1, 1],
        [8, 8, 8, 8, 1, 1, 1, 8],
        [8, 8, 8, 8, 8, 8, 8, 8],
        [8, 8, 8, 1, 8, 8, 8, 8],
    ]);
    const { shapes } = projectAnnotations(nativeImage, [jpg, road, road, empty]);
    const lanes = shapes.filter(s => s.label !== 'sand');
    assert.deepEqual(lanes.map(s => s.label), ['asphalt road', 'directly drivable']);
    assert.deepEqual(lanes[1].points, lanes[0].points);
});

test('selects the nearer of two surviving roads even when the other road is larger', () => {
    const road = rowsMask([
        [1, 1, 1, 8, 8, 8, 8, 8],
        [1, 1, 1, 8, 1, 1, 1, 1],
        [8, 8, 8, 8, 8, 8, 8, 8],
        [8, 8, 8, 1, 8, 8, 8, 8],
    ]);
    const { shapes } = projectAnnotations(nativeImage, [jpg, road, road, empty]);
    assert.deepEqual(shapes.find(s => s.label === 'directly drivable').points, [[4, 1], [8, 1], [8, 2], [4, 2]]);
    assert.deepEqual(shapes.find(s => s.label === 'alternative road').points, [[0, 0], [3, 0], [3, 2], [0, 2]]);
});

// Check the exported polygons at pixel centers, including the bridges around holes.
function covers(points, x, y) {
    let inside = false;
    for (let i = 0; i < points.length; i++) {
        const [x1, y1] = points[i], [x2, y2] = points[(i + 1) % points.length];
        if ((y1 > y) !== (y2 > y) && x < x1 + (y - y1) * (x2 - x1) / (y2 - y1)) inside = !inside;
    }
    return inside;
}

// D and A are asphalt. Lowercase adds a scene-only dash, W is paint, C is cockpit,
// K is curb, S is asphalt shoulder, . is unlabeled and * is a speck too small to export.
function checkLanes(rows) {
    const width = rows[0].length, height = rows.length;
    const camera = cameraFrame(width, height);
    const surface = c => c === 'W' ? 11 : c === 'K' ? 2 : c === '.' ? 0 : 1;
    const road = rowsMask(rows.map(row => Array.from(row, surface)));
    const scene = rowsMask(rows.map(row => Array.from(row, c => c === 'C' ? 10 : c === 'a' || c === 'd' ? 12 : surface(c))));
    const result = projectAnnotations(camera, [jpg, road, scene, mask(Array(width).fill(0), height)]);
    rows.forEach((row, y) => Array.from(row).forEach((c, x) => {
        const labels = result.shapes.filter(s => covers(s.points, x + 0.5, y + 0.5)).map(s => s.label);
        const expected = c === '.' || c === '*' ? [] : c === 'W' ? ['white line'] : c === 'C' ? ['car interior']
            : c === 'K' ? ['curb'] : c === 'S' ? ['asphalt road']
            : ['asphalt road', c.toUpperCase() === 'D' ? 'directly drivable' : 'alternative road'];
        if (c === 'a' || c === 'd') expected.push('dash line');
        assert.deepEqual(labels, expected, `pixel ${x},${y}`);
    }));
    return result;
}

test('keeps the lane whole when the nearest asphalt is a narrow shoulder outside the edge line', () => {
    const rows = [
        ...Array(4).fill('DDDDCCDDDDDDDDDDWWWKKKKKKK'),
        'DDDDCCDDDDDWWWSKKKKKKKKKKK',
        ...Array(5).fill('DDDDCCDDDDWWWSSKKKKKKKKKKK'),
    ];
    for (const view of [rows, rows.map(row => Array.from(row).reverse().join(''))]) {
        const { previewShapes } = checkLanes(view);
        // The pillar separates the two visible parts of the lane. Only the shoulder adds asphalt.
        assert.equal(previewShapes.filter(s => s.label === 'directly drivable').length, 2);
        assert.equal(previewShapes.filter(s => s.label === 'asphalt road').length, 3);
    }
});

test('keeps a narrow shoulder beside the curb when a seam in the mask is unlabeled', () => {
    checkLanes(Array(6).fill('DDDDDDDDDDWWWWSS.KKKKKKKKKKKKK'));
});

test('keeps a separate lane at least as wide as the edge paint beside a curb', () => {
    checkLanes(Array(6).fill('DDDDDDDDDDDDWWAAAAKK'));
    checkLanes(Array(6).fill('DDDDDDDDDDDDWAKK'));
});

test('keeps two alternative lanes separate when the divider moves farther than its width between rows', async t => {
    const output = await temporaryDirectory(t);
    const rows = [
        'AAAAWWWWAAAAAAAAAAAAAAAAAAAA',
        'AAAAAAAAAAAAAAAAAWWWWAAAAAAA',
        'AAAAAAAAAAAAAAAAAAWWWWAAAAAA',
        'AAAAAAAAAAAAAAAAAAAAWWWWAAAA',
        'AAAAAAAAAAAAAAAAAAAAAAAAWWWW',
    ].map(row => 'D'.repeat(32) + 'W' + row);
    for (const view of [rows, rows.map(row => Array.from(row).reverse().join(''))]) {
        const result = checkLanes(view);
        const stem = await savePair(output, jpg, result);
        const { shapes } = JSON.parse(await fs.readFile(path.join(output, stem + '.json'), 'utf8'));
        const lanes = shapes.filter(s => s.label === 'alternative road');
        assert.equal(lanes.length, 2);
        assert.equal(shapes.filter(s => s.label === 'asphalt road').length, 3);
        assert.deepEqual(result.previewShapes.filter(s => s.label === 'alternative road'),
            lanes.map(({ label, points }) => ({ label, rings: [points] })));
        for (let y = 0; y < rows.length - 1; y++) {
            const left = view[y].indexOf('A'), right = view[y].lastIndexOf('A');
            assert.ok(covers(lanes[0].points, left + 0.5, y + 0.5));
            assert.ok(covers(lanes[1].points, right + 0.5, y + 0.5));
        }
    }
});

test('splits alternative lanes across the paint and gaps of a dashed divider', () => {
    const gap = 'DDDDDDDDDDWAAAAAAAA';
    for (const dash of ['DDDDDDDDDDWAAAWWAAA', 'DDDDDDDDDDWAAAaaAAA']) {
        const rows = [dash, dash, gap, gap, dash, dash, gap, gap];
        for (const view of [rows, rows.map(row => Array.from(row).reverse().join(''))]) {
            const { shapes, previewShapes } = checkLanes(view);
            const lanes = shapes.filter(s => s.label === 'alternative road');
            assert.equal(lanes.length, 2);
            assert.equal(shapes.filter(s => s.label === 'asphalt road').length, 3);
            assert.deepEqual(previewShapes.filter(s => s.label === 'alternative road'),
                lanes.map(({ label, points }) => ({ label, rings: [points] })));
            const divider = view[2].indexOf('A') + 4;
            for (const y of [2, 3, 6, 7]) {
                assert.ok(covers(lanes[0].points, divider - 0.5, y + 0.5));
                assert.ok(covers(lanes[1].points, divider + 0.5, y + 0.5));
            }
        }
    }
});

test('a short paint patch inside an alternative lane does not create a separate lane', () => {
    const { shapes } = checkLanes([
        'DDDDDDDDDDWAAAAAAAAA',
        'DDDDDDDDDDWAAAAWWAAA',
        'DDDDDDDDDDWAAAAWWAAA',
        'DDDDDDDDDDWAAAAAAAAA',
    ]);
    assert.equal(shapes.filter(s => s.label === 'alternative road').length, 1);
});

test('keeps each alternative on its side when stray paint is close to a dash tip', () => {
    const dash = 'DDDDDDDDDDDDDDDDDWAAAAAAAWWAAAAAAA', gap = 'DDDDDDDDDDDDDDDDDWAAAAAAAAAAAAAAAA';
    const { shapes } = checkLanes([dash, dash, 'DDDDDDDDDDDDDDDDDWAAWWWWAAAAAAAAAA', gap, gap, dash, dash]);
    const lanes = shapes.filter(s => s.label === 'alternative road');
    assert.equal(lanes.length, 2);
    for (let y = 0; y < 7; y++) {
        assert.ok(covers(lanes[0].points, 18.5, y + 0.5));
        assert.ok(covers(lanes[1].points, 33.5, y + 0.5));
    }
});

test('keeps a single winding road direct where its projected edges meet diagonally', () => {
    checkLanes([
        '.........DDD',
        '.......DDDD.',
        '.....DDDD...',
        '....DDD.....',
        '.....DDD....',
        '........DDDD',
        '..........DD',
    ]);
});

test('follows the whole bend when its nearest pixel is a one-pixel spur along the outside edge', () => {
    const rows = [
        '...............DDD..',
        '..............DDDD..',
        '.............DDDDDD.',
        '............*..DDDDD',
        '................DDDD',
        '.................DDD',
    ];
    checkLanes(rows);
    checkLanes(rows.map(row => Array.from(row).reverse().join('')));
});

test('keeps a dashed divider between the surviving lanes after filtering a closer speck', () => {
    checkLanes([
        'AAAWWDDDDDDD',
        'AAAWWDDDDDDD',
        'AAAADDDDDDDD',
        'AAAADDDDDDDD',
        'AAAWWDDDDDDD',
        'AAAWWDDDDDDD',
        '............',
        '.....*......',
    ]);
});

test('keeps both sides of a sloping dashed divider stable until the paint ends', () => {
    const rows = [
        'DDDDDDDDDDDDDD',
        'DWWAAAAAAAAAAA',
        'DDWWAAAAAAAAAA',
        'DDDWWAAAAAAAAA',
        'DDDDDAAAAAAAAA',
        'DDDDDDAAAAAAAA',
        'DDDDDDDAAAAAAA',
        'DDDDDDDWWAAAAA',
        'DDDDDDDDWWAAAA',
        'DDDDDDDDDWWAAA',
    ];
    checkLanes(rows);
    checkLanes(rows.map(row => Array.from(row).reverse().join('')));
});

test('follows the closest continuing lane only beyond the last dash ahead', () => {
    const split = 'AAWAAAAAADDDDDDDDDDD', merged = 'AAWDDDDDDDDDDDDDDDDD';
    for (const dash of ['AAWAAAAAWWDDDDDDDDDD', 'AAWAAAAAadDDDDDDDDDD']) {
        const rows = [merged, merged, dash, dash, split, split, dash, dash, split, split];
        checkLanes(rows);
        checkLanes(rows.map(row => Array.from(row).reverse().join('')));
    }
});

test('picks up the adjacent lane when the pit exit narrows away at the final dash', () => {
    const gap = 'AAAAAAADDDDDDDWAAAAAAA', ahead = 'DDDDDD........WAAAAAAA';
    for (const dash of ['AAAAAAWWDDDDDDWAAAAAAA', 'AAAAAAadDDDDDDWAAAAAAA']) {
        const rows = [ahead, ahead, dash, dash, gap, gap, dash, dash, gap, gap];
        checkLanes(rows);
        checkLanes(rows.map(row => Array.from(row).reverse().join('')));
    }
});

test('keeps the pit exit split through distant one-row dashes', () => {
    const gap = 'AAWAAAAADDDDDDDDDDDD', merged = 'AAWDDDDDDDDDDDDDDDDD';
    for (const dash of ['AAWAAAWWWWDDDDDDDDDD', 'AAWAAAaaddDDDDDDDDDD']) {
        checkLanes([merged, merged, dash, gap, gap, dash, gap, gap, dash, dash, gap, gap, dash, dash]);
    }
    checkLanes([merged, merged, 'AAWAAAaaddDDDDDDDDDD', gap, gap, gap, gap]);
});

test('does not extend a dashed divider to a fragment of a nearby solid line', () => {
    const dash = 'AAAAWWAAAAWWWWDDDDDDDDDDDDDD', gap = 'AAAAWWAAAAAADDDDDDDDDDDDDDDD';
    const merged = 'AAAAWWDDDDDDDDDDDDDDDDDDDDDD';
    const rows = ['AAAAWWWWWWWDDDDDDDDDDDDDDDDD', dash, merged, merged, dash, dash, gap, gap, dash, dash];
    checkLanes(rows);
    checkLanes(rows.map(row => Array.from(row).reverse().join('')));
});

test('keeps the gap between the dashboard and the first visible dash split', () => {
    checkLanes([
        'AAWAAAAAadDDDDDDDDDD',
        'AAWAAAAAadDDDDDDDDDD',
        ...Array(8).fill('AAWAAAAAADDDDDDDDDDD'),
        ...Array(5).fill('CCCCCCCCCCCCCCCCCCCC'),
    ]);
});

test('keeps the dashed divider when a stray paint pixel joins the neighboring solid line', () => {
    const dash = 'AAAWWAAAAWWDDDDDDDDDDD', gap = 'AAAWWAAAAADDDDDDDDDDDD';
    for (const edge of [gap, 'AWAWWAAAAADDDDDDDDDDDD']) {
        checkLanes([
            dash, dash, gap, gap, dash, dash, dash, dash,
            gap, gap, gap, gap, edge, ...Array(3).fill('AAWWAAAAAADDDDDDDDDDDD'),
        ]);
    }
});

test('restores both lanes and dashed paint under detached cockpit patches without opening the dashboard', () => {
    const width = 20, height = 14;
    const camera = cameraFrame(width, height);
    const road = Array.from({ length: height }, () => Array(width).fill(1));
    for (const y of [1, 2, 5, 6]) road[y].fill(11, 7, 9);
    const scene = road.map((row, y) => row.slice().fill(10, 0, y >= 9 ? width : 2));
    for (const y of [5, 6]) scene[y].fill(10, 6, 8).fill(10, 11, 13);
    for (const y of [2, 3]) scene[y].fill(10, 14, 16).fill(16, 16, 18);
    scene[11].fill(1, 4, 10); // A thin crack between dashboard meshes.
    for (const y of [11, 12]) scene[y].fill(1, 14, 17); // A real side opening.
    const { shapes } = projectAnnotations(camera, [jpg, rowsMask(road), rowsMask(scene), mask(Array(width).fill(0), height)]);
    const at = (x, y) => shapes.filter(s => covers(s.points, x + 0.5, y + 0.5)).map(s => s.label);
    assert.deepEqual(at(6, 5), ['asphalt road', 'alternative road']);
    assert.deepEqual(at(7, 5), ['white line']);
    assert.deepEqual(at(11, 5), ['asphalt road', 'directly drivable']);
    assert.deepEqual(at(0, 5), ['car interior']);
    assert.deepEqual(at(14, 2), ['car interior']);
    assert.deepEqual(at(16, 2), ['back mirror']);
    assert.deepEqual(at(6, 11), ['car interior']);
    assert.deepEqual(at(15, 11), ['asphalt road', 'directly drivable']);
});

test('stays in the pit exit between a dashed and a solid line when the camera starts in a gap', () => {
    const rows = [
        'DDDDDDDDDDWAAAAA',
        'DDDDDDDDDDWAAAAA',
        'AAAAAWWDDDWAAAAA',
        'AAAAAWWDDDWAAAAA',
        'AAAAAADDDDWAAAAA',
        'AAAAAADDDDWAAAAA',
        'AAAAAWWDDDWAAAAA',
        'AAAAAWWDDDWAAAAA',
        'AAAAAADDDDWAAAAA',
        'AAAAAADDDDWAAAAA',
    ];
    checkLanes(rows);
    checkLanes(rows.map(row => row.slice(0, -5) + 'AAaaA'));
});

test('continues the slope of a dashed divider through the gap nearest the car', () => {
    const rows = [
        'DDDDDDDDDDDDDDDD',
        'DDDDDDDDDDDDDDDD',
        'AAAAAAAAWWDDDDDD',
        'AAAAAAAWWDDDDDDD',
        'AAAAAAADDDDDDDDD',
        'AAAAAADDDDDDDDDD',
        'AAAAWWDDDDDDDDDD',
        'AAAWWDDDDDDDDDDD',
        'AAADDDDDDDDDDDDD',
        'AADDDDDDDDDDDDDD',
        'ADDDDDDDDDDDDDDD',
    ];
    checkLanes(rows);
    checkLanes(rows.map(row => Array.from(row).reverse().join('')));
});

test('follows a sharp turn when the divider passes the camera center between rows', () => {
    const rows = [
        'AAAAAAAAAAWDDDDD',
        'AAAAAAAAAAWDDDDD',
        'AAAAAAAAAAWDDDDD',
        'AAAAAAAAWWDDDDDD',
        'AAAAAWWDDDDDDDDD',
        'AAAAAWWDDDDDDDDD',
        'AAAAAWWDDDDDDDDD',
        'AAAAAWWDDDDDDDDD',
    ];
    checkLanes(rows);
    checkLanes(rows.map(row => Array.from(row).reverse().join('')));
});

test('aligns the bodies of tapered dashes across a gap longer than either dash', () => {
    checkLanes([
        'AAWWDDDDDDDD',
        'AAWWDDDDDDDD',
        'AAWWDDDDDDDD',
        'AAWDDDDDDDDD',
        ...Array(9).fill('AAADDDDDDDDD'),
        'AAAWDDDDDDDD',
        'AAWWDDDDDDDD',
        'AAWWDDDDDDDD',
        'AAWWDDDDDDDD',
    ]);
});

test('uses scene-only dashes as dividers without changing their asphalt or painting the gaps', () => {
    checkLanes([
        'AAadDDDDDDDD',
        'AAadDDDDDDDD',
        'AAADDDDDDDDD',
        'AAADDDDDDDDD',
        'AAadDDDDDDDD',
        'AAadDDDDDDDD',
    ]);
    checkLanes([
        'DdaAAAAAAAAA',
        'DDdaAAAAAAAA',
        'DDDdaAAAAAAA',
        'DDDDdaAAAAAA',
        'DDDDDdaAAAAA',
    ]);
});

test('only carries a single marking toward the car if the scene identifies it as a dash', () => {
    const open = 'DDDDDDDDDDDD';
    const split = 'AAADDDDDDDDD';
    checkLanes([open, open, ...Array(4).fill('AAadDDDDDDDD'), split, split, split]);
    checkLanes([open, open, ...Array(4).fill('AAWWDDDDDDDD'), open, open, open]);
});

test('follows the pit lane around enclosed mask holes while keeping an open side road separate', () => {
    checkLanes([
        'AAWDDDDDDD..AA',
        'AAWDD..DDD..AA',
        'AAWDD..DDD..AA',
        'AAWDD..DDD..AA',
        'AAWDDDDDDD..AA',
        'AAWDDDDDDD..AA',
    ]);
});

test('follows the pit lane across transverse paint but stops at a break in the road', () => {
    checkLanes([
        'AAAAAAAAAAAA',
        'AAAAAAAAAAAA',
        '............',
        'AAAWDDDDDDDD',
        'AAAWDDDDDDDD',
        'AAAWWWWWWWWW',
        'AAAWWWWWWWWW',
        'AAAWDDDDDDDD',
        'AAAWDDDDDDDD',
    ]);
});

test('does not join transverse stripes or follow isolated paint onto a separate road ahead', () => {
    checkLanes([
        'AAAAAAAAAAAA',
        'AAAAAAAAAAAA',
        '.....WW.....',
        '.....WW.....',
        'DDDDDDDDDDDD',
        'DDDDDDDDDDDD',
        'WWWWWWWWWWWW',
        'WWWWWWWWWWWW',
        'DDDDDDDDDDDD',
        'DDDDDDDDDDDD',
        'DDDDDDDDDDDD',
        'WWWWWWWWWWWW',
        'WWWWWWWWWWWW',
        'DDDDDDDDDDDD',
        'DDDDDDDDDDDD',
    ]);
});

test('follows a bend past the camera center and keeps the far lane separate until the divider ends', () => {
    checkLanes([
        'DDDDDDDDDDDD',
        'DDDWAAAAAAAA',
        'DDDWAAAAAAAA',
        'DDDDWAAAAAAA',
        'DDDDDWAAAAAA',
        'DDDDDDWAAAAA',
        'DDDDDDDWAAAA',
        'DDDDDDDDWAAA',
        'DDDDDDDDDWAA',
    ]);
});

test('keeps an enclosed white stripe out of the asphalt and driving-use polygons', () => {
    checkLanes([
        'DDDDDDDDDDDD',
        'DDDDDDDDDDDD',
        'DDDDDDWWWWWD',
        'DDDDDDDDDDDD',
        'DDDDDDDDDDDD',
    ]);
});

test('previews one alternative lane with separate openings and keeps the bridges only in Labelme', async t => {
    const width = 24, height = 8;
    const camera = cameraFrame(width, height);
    const rows = Array.from({ length: height }, () => Array(width).fill(1));
    for (const row of rows) row[10] = 11;
    rows[1][7] = rows[3][8] = rows[5][7] = 0;
    const road = rowsMask(rows);
    const result = projectAnnotations(camera, [jpg, road, road, mask(Array(width).fill(0), height)]);
    const lanes = result.previewShapes.filter(shape => shape.label === 'alternative road');
    assert.deepEqual(lanes, [{ label: 'alternative road', rings: [
        [[0, 0], [10, 0], [10, 8], [0, 8]],
        [[7, 2], [8, 2], [8, 1], [7, 1]],
        [[7, 6], [8, 6], [8, 5], [7, 5]],
        [[8, 4], [9, 4], [9, 3], [8, 3]],
    ] }]);

    const output = await temporaryDirectory(t);
    const stem = await savePair(output, jpg, result);
    const data = JSON.parse(await fs.readFile(path.join(output, stem + '.json'), 'utf8'));
    const lane = data.shapes.find(shape => shape.label === 'alternative road');
    assert.ok(!('rings' in lane));
    assert.ok(covers(lane.points, 4.5, 3.5));
    assert.ok(!covers(lane.points, 8.5, 3.5));
});

test('keeps the lane split but omits the white divider hidden by a car', () => {
    const road = mask([1, 1, 1, 1, 1, 11, 1, 1]);
    const scene = mask([1, 1, 1, 1, 21, 21, 21, 1]);
    const { shapes } = projectAnnotations(nativeImage, [jpg, road, scene, empty]);
    const points = label => shapes.find(shape => shape.label === label).points;
    assert.ok(!shapes.some(s => s.label === 'white line'));
    assert.deepEqual(points('directly drivable'), [[0, 0], [5, 0], [5, 4], [0, 4]]);
    assert.deepEqual(points('alternative road'), [[6, 0], [8, 0], [8, 4], [6, 4]]);
    assert.deepEqual(points('car'), [[4, 0], [7, 0], [7, 4], [4, 4]]);
});

test('traces the sky and buildings behind netting without cutting them into wire-sized patches', () => {
    const background = mask([9, 9, 9, 9, 14, 14, 14, 14]);
    const net = mask([0, 6, 6, 6, 6, 6, 6, 0]);
    const { shapes } = projectAnnotations(nativeImage, [jpg, background, background, net]);
    assert.deepEqual(shapes.map(({ label, points }) => [label, points[0][0], points[1][0]]), [
        ['sky', 0, 4], ['buildings', 4, 8], ['fence', 1, 7],
    ]);
    assert.throws(() => projectAnnotations(nativeImage, [jpg, background, background, mask([6, 6])]), /dimensions/);
});

test('rejects mismatched, damaged and empty masks before saving a training example', () => {
    for (const invalid of [mask([1, 1, 1, 1], 8), visible.subarray(0, 10), mask(Array(8).fill(9)), visible]) {
        assert.throws(() => projectAnnotations(nativeImage, [jpg, invalid, visible, empty]));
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

async function respondToCapture(exchange, suffix, image, status) {
    let token;
    for (let i = 0; i < 100 && !token; i++) {
        await delay(10);
        token = await fs.readFile(path.join(exchange, 'request.txt'), 'utf8').catch(() => null);
    }
    assert.match(token, /^[a-f0-9]{32}$/);
    const prefix = path.join(exchange, token);
    await fs.writeFile(prefix + suffix, image);
    await fs.writeFile(prefix + '-surface.z', surface);
    await fs.writeFile(prefix + '-scene.z', visible);
    await fs.writeFile(prefix + '-grid.z', grids);
    await fs.writeFile(prefix + '.txt', status);
}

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
    await respondToCapture(exchange, '.jpg', jpg, 'ready-grid-jpg');
    const { stem, shapes } = await result;
    assert.deepEqual(await fs.readdir(exchange), []);
    const base = path.join(output, stem);
    assert.deepEqual(await fs.readFile(base + '.jpg'), jpg);
    const data = JSON.parse(await fs.readFile(base + '.json', 'utf8'));
    assert.equal(data.imagePath, stem + '.jpg');
    assert.equal(data.imageWidth, 8);
    assert.equal(data.imageHeight, 4);
    assert.deepEqual(shapes, data.shapes.map(({ label, points }) => ({ label, rings: [points] })));
    assert.ok(data.shapes.some(shape => shape.label === 'fence'));
    assert.ok(data.shapes.every(shape => shape.shape_type === 'polygon' && shape.points.length >= 3));
    const legacy = call('frame');
    await respondToCapture(exchange, '.png', Buffer.from('89504e470d0a1a0a', 'hex'), 'ready-grid');
    const { stem: legacyStem } = await legacy;
    assert.deepEqual(await fs.readdir(exchange), []);
    assert.deepEqual(await fs.readFile(path.join(output, legacyStem + '.jpg')), converted);
    const next = call('frame');
    await call('stop');
    assert.equal(await next, null);
    assert.equal((await fs.readdir(output)).length, 4);
});

test('removes the newly created pair on failed image write', async t => {
    const output = await temporaryDirectory(t);
    const frame = { toJPEG: () => null };
    await assert.rejects(savePair(output, Buffer.from('png'), { frame, shapes: [], width: 8, height: 4 }));
    assert.deepEqual(await fs.readdir(output), []);
});
