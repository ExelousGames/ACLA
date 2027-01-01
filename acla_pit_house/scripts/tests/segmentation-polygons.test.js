const assert = require('node:assert/strict');
const { test } = require('node:test');
const { maskPolygons } = require('../../electron/segmentation/polygons');

function polygons(...rows) {
    return maskPolygons(Uint8Array.from(rows.join(''), Number), rows[0].length, rows.length);
}

test('traces pixel edges up to the frame bounds and keeps neighboring IDs separate', () => {
    const ids = Uint8Array.of(255, 255, 1, 1, 255, 255, 1, 1);
    const original = ids.slice();
    assert.deepEqual(maskPolygons(ids, 4, 2), [
        { id: 255, points: [[0, 0], [2, 0], [2, 2], [0, 2]] },
        { id: 1, points: [[2, 0], [4, 0], [4, 2], [2, 2]] },
    ]);
    assert.deepEqual(ids, original);
});

test('separates disconnected and corner-touching objects of one class, dropping speckles', () => {
    assert.deepEqual(polygons(
        '22000002',
        '22000000',
        '00220220',
        '00220220',
    ), [
        { id: 2, points: [[0, 0], [2, 0], [2, 2], [0, 2]] },
        { id: 2, points: [[2, 2], [4, 2], [4, 4], [2, 4]] },
        { id: 2, points: [[5, 2], [7, 2], [7, 4], [5, 4]] },
    ]);
    assert.deepEqual(polygons('000', '000'), []);
});

test('omits hole contours but keeps objects within the holes', () => {
    assert.deepEqual(polygons(
        '111111',
        '100001',
        '102201',
        '102201',
        '100001',
        '111111',
    ), [
        { id: 1, points: [[0, 0], [6, 0], [6, 6], [0, 6]] },
        { id: 2, points: [[2, 2], [4, 2], [4, 4], [2, 4]] },
    ]);
});

function withHoles(...rows) {
    return maskPolygons(Uint8Array.from(rows.join(''), Number), rows[0].length, rows.length, true);
}

test('bridges a windshield opening without filling it or joining nested same-class islands', () => {
    const shapes = withHoles(
        '1111111111',
        '1000000001',
        '1011111101',
        '1010000101',
        '1010220101',
        '1010220101',
        '1010000101',
        '1011111101',
        '1000000001',
        '1111111111',
    );
    assert.deepEqual(shapes, [
        { id: 1, points: [[0, 0], [10, 0], [10, 10], [0, 10], [0, 9],
            [1, 9], [9, 9], [9, 1], [1, 1], [1, 9], [0, 9]],
            rings: [[[0, 0], [10, 0], [10, 10], [0, 10]], [[1, 9], [9, 9], [9, 1], [1, 1]]] },
        { id: 1, points: [[2, 2], [8, 2], [8, 8], [2, 8], [2, 7],
            [3, 7], [7, 7], [7, 3], [3, 3], [3, 7], [2, 7]],
            rings: [[[2, 2], [8, 2], [8, 8], [2, 8]], [[3, 7], [7, 7], [7, 3], [3, 3]]] },
        { id: 2, points: [[4, 4], [6, 4], [6, 6], [4, 6]] },
    ]);
});

test('retains several openings in one polygon while suppressing tiny holes and speckles', () => {
    const shapes = withHoles(
        '111111111111',
        '100011100001',
        '100011100001',
        '100011111111',
        '111111111111',
        '100011011111',
        '100011111111',
        '111111111111',
        '000000000002',
    );
    assert.equal(shapes.length, 1);
    const { points } = shapes[0];
    const area = points.reduce((sum, [x, y], i) => {
        const [x2, y2] = points[(i + 1) % points.length];
        return sum + (x * y2 - x2 * y) / 2;
    }, 0);
    assert.equal(area, 12 * 8 - 3 * 3 - 4 * 2 - 3 * 2);
});

test('keeps thin bent lane markings when simplifying would collapse the stroke', () => {
    assert.deepEqual(polygons(
        '11111111',
        '10000000',
        '10000000',
        '10000000',
        '10000000',
    ), [{ id: 1, points: [[0, 0], [8, 0], [8, 1], [1, 1], [1, 5], [0, 5]] }]);
});

test('keeps tiny holes in diagonal paint without assigning discarded holes to a neighboring lane', () => {
    // At this resolution a four-pixel ring is below the area threshold.
    const width = 800, height = 750;
    const ids = new Uint8Array(width * height);
    ids[1] = ids[width] = ids[width + 2] = ids[2 * width + 1] = 11;
    for (let y = 0; y < 5; y++) ids.fill(19, width * y + 5, width * y + 10);
    ids[width + 7] = 11;
    const shapes = maskPolygons(ids, width, height, false, new Set([11, 19]));
    assert.deepEqual(shapes, [{ id: 19, points: [
        [5, 0], [10, 0], [10, 5], [5, 5], [5, 2], [7, 2], [8, 2], [8, 1], [7, 1], [7, 2], [5, 2],
    ], rings: [[[5, 0], [10, 0], [10, 5], [5, 5]], [[7, 2], [8, 2], [8, 1], [7, 1]]] }]);
});

test('reduces a staircase to an editable diagonal outline', () => {
    const [shape] = polygons(...Array.from({ length: 64 }, (_, y) => '1'.repeat(y + 1).padEnd(64, '0')));
    assert.ok(shape.points.length >= 3 && shape.points.length <= 5);
    assert.ok(shape.points.some(([x, y]) => x === 64 && y === 64));
});

test('rejects malformed buffers and inconsistent dimensions before tracing', () => {
    assert.throws(() => maskPolygons(new Uint8Array(6), 3, 3));
    assert.throws(() => maskPolygons(new Uint8Array(0), 0, 10));
    assert.throws(() => maskPolygons(new Uint8Array(6), 1.5, 4));
});
