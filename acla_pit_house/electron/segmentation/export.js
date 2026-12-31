const fs = require('node:fs/promises');
const path = require('node:path');
const { randomUUID } = require('node:crypto');
const { inflateSync } = require('node:zlib');
const { maskPolygons } = require('./polygons');

// IDs 1–18 and 19–20 follow the road-surface and driving-use layers in
// training/image_segmentation/label_layers. The trainer uses this spelling.
const labels = [
  null, 'asphalt road', 'curb', 'grass', 'car', 'other', 'fence', 'car pack', 'sand',
  'sky', 'car interior', 'white line', 'dash line', 'forest', 'buildings',
  'overhead truss structure', 'back mirror', 'destoryable', 'wrong way sign',
  'alternative road', 'directly drivable',
];

function readMask(bytes, width, height) {
  // CSP wraps zlib with a type and a little-endian length. GeometryShot
  // encodes a DX10 DDS with one R8_UNORM (DXGI format 61) byte per pixel.
  const size = 148 + width * height;
  if (bytes[0] !== 2 || bytes.readUInt32LE(1) !== size) {
    throw new Error('The camera and mask dimensions do not match.');
  }
  const dds = inflateSync(bytes.subarray(5), { maxOutputLength: size });
  if (dds.length !== size || dds.toString('ascii', 0, 4) !== 'DDS '
      || dds.toString('ascii', 84, 88) !== 'DX10' || dds.readUInt32LE(128) !== 61
      || dds.readUInt32LE(12) !== height || dds.readUInt32LE(16) !== width) {
    throw new Error('Invalid CSP mask. Check the Kestrel Segmentation app version.');
  }
  return dds.subarray(148);
}

function projectAnnotations(nativeImage, [png, surface, scene, grids]) {
  const frame = nativeImage.createFromBuffer(png);
  const { width, height } = frame.getSize();
  if (!width || !height || width > 8192 || height > 8192) throw new Error('Invalid camera frame.');
  const shapes = [];
  const add = (label, points) => shapes.push({ label, points, group_id: null, shape_type: 'polygon', flags: {} });
  const track = readMask(surface, width, height);
  const objects = readMask(scene, width, height);
  const overlay = readMask(grids, width, height);
  // Extend the road behind other vehicles, but never through the dashboard.
  for (let i = 0; i < track.length; i++) {
    if (track[i] > 20) throw new Error('Unexpected track label ID.');
    const id = objects[i];
    if (id === 10 || id === 16) track[i] = 0;
    else if (id <= 20 && id !== 11 && id !== 12) objects[i] = 0;
  }
  const background = maskPolygons(track, width, height);
  const gridRegions = maskPolygons(overlay, width, height, true);
  if (!gridRegions.length && !background.some(region => region.id !== 9)) {
    throw new Error('No labeled track geometry in this view. Check the track materials and camera.');
  }
  for (const { id, points } of background) {
    if (id === 19 || id === 20) add('asphalt road', points);
    add(labels[id], points);
  }
  // A grid occupies the same pixels as the scene seen through its openings.
  for (const { id, points } of maskPolygons(objects, width, height, true).concat(gridRegions)) {
    add(id > 20 ? 'car' : labels[id], points);
  }
  return { frame, shapes, width, height };
}

async function savePair(folder, png, { shapes, width, height }) {
  const stem = 'ac_' + Date.now() + '_' + randomUUID().slice(0, 8);
  const imagePath = stem + '.png';
  const annotation = {
    version: '6.0.0', flags: {}, shapes, imagePath, imageData: null,
    imageWidth: width, imageHeight: height,
  };
  const created = [];
  try {
    for (const [name, data] of [[imagePath, png], [stem + '.json', JSON.stringify(annotation)]]) {
      const target = path.join(folder, name);
      const file = await fs.open(target, 'wx');
      created.push(target);
      try { await file.writeFile(data); } finally { await file.close(); }
    }
    return stem;
  } catch (error) {
    await Promise.allSettled(created.map(file => fs.unlink(file)));
    throw error;
  }
}

module.exports = { projectAnnotations, savePair };
