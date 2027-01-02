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
const ASPHALT = 1, FENCE = 6, INTERIOR = 10, WHITE_LINE = 11, DASH_LINE = 12, ALTERNATIVE = 19, DIRECT = 20;
const SECOND_ALTERNATIVE = 21; // Temporary surface ID for tracing adjacent lanes.
const laneIds = new Set([WHITE_LINE, ALTERNATIVE, DIRECT]);
const exactSurfaceIds = new Set([ASPHALT, ...laneIds, SECOND_ALTERNATIVE]);
const roadEdges = new Set([2, 3, 8]); // Curb, grass, sand.
const isAsphalt = id => id === ASPHALT || id === ALTERNATIVE || id === DIRECT;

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

// The geometry passes have no lighting. Use the Windows camera bitmap (BGRA)
// to find the parts of each mask that can be seen in the captured image.
function cameraVisibility(frame, width, height) {
  const pixels = frame.toBitmap();
  const visible = new Uint8Array(width * height);
  const threshold = 10;
  const radius = Math.round(height / 240); // 3 pixels at 720p, 6 at 1440p.
  const stride = width + 1;
  const sums = new Uint32Array(stride * (height + 1));
  for (let y = 0; y < height; y++) {
    let row = 0;
    for (let x = 0; x < width; x++) {
      const i = y * width + x, p = i * 4;
      const luma = Math.round(0.114 * pixels[p] + 0.587 * pixels[p + 1] + 0.299 * pixels[p + 2]);
      // Keep thin bright markings, but cap their contribution to neighboring pixels.
      visible[i] = luma >= 2 * threshold;
      row += Math.min(luma, 2 * threshold);
      sums[(y + 1) * stride + x + 1] = sums[y * stride + x + 1] + row;
    }
  }
  // Average a small neighborhood to avoid tracing individual JPEG artifacts.
  for (let y = 0; y < height; y++) {
    const top = Math.max(0, y - radius), bottom = Math.min(height, y + radius + 1);
    for (let x = 0; x < width; x++) {
      const i = y * width + x;
      if (visible[i]) continue;
      const left = Math.max(0, x - radius), right = Math.min(width, x + radius + 1);
      const sum = sums[bottom * stride + right] - sums[top * stride + right]
        - sums[bottom * stride + left] + sums[top * stride + left];
      visible[i] = sum >= threshold * (bottom - top) * (right - left);
    }
  }
  return visible;
}

// A dark car can interrupt a lit road. Bridge only the asphalt between
// visible road pixels on either side, never paint or scenery behind the car.
function clipToVisibility(track, objects, overlay, visible, width) {
  const litRoad = i => visible[i] && isAsphalt(track[i]);
  let hiddenGeometry = false;
  for (let row = 0; row < track.length; row += width) {
    const end = row + width;
    let carEnd = row, bridge = false;
    for (let i = row; i < end; i++) {
      const car = objects[i] > 20;
      if (car && i >= carEnd) {
        carEnd = i + 1;
        while (carEnd < end && objects[carEnd] > 20) carEnd++;
        bridge = i > row && carEnd < end && litRoad(i - 1) && litRoad(carEnd);
      }
      const keepSurface = car ? isAsphalt(track[i]) && (visible[i] || bridge) : visible[i];
      if (!keepSurface) {
        if (track[i] && track[i] !== 9 && track[i] !== WHITE_LINE) hiddenGeometry = true;
        track[i] = 0;
      }
      if (!visible[i]) {
        if (overlay[i]) hiddenGeometry = true;
        objects[i] = overlay[i] = 0;
      }
    }
  }
  return hiddenGeometry;
}

// Use the surface pass to restore road and paint under small, isolated cockpit
// patches. Inside the dashboard, close only hairline gaps that expose the road.
function cleanCockpit(track, scene, width, height) {
  const maxArea = Math.max(9, scene.length / 512); // About 0.2% of the frame.
  const slitHeight = Math.max(1, Math.round(height / 720));
  const offsets = [-width - 1, -width, -width + 1, -1, 1, width - 1, width, width + 1];
  const road = id => id === ASPHALT || id === DASH_LINE || laneIds.has(id);
  const isInterior = i => scene[i] === INTERIOR;

  function repair(start, interior) {
    const patch = new Set([start]);
    const slitEnd = (Math.floor(start / width) + slitHeight) * width;
    for (const i of patch) {
      if (patch.size > maxArea || (!interior && i >= slitEnd) || !road(track[i])
          || i % width === 0 || i % width === width - 1) return;
      for (const offset of offsets) {
        const j = i + offset;
        if (!isInterior(j) && !road(scene[j])) return; // Keep mirror trim and other occluders.
        if (isInterior(j) !== interior) continue;
        if (j < start) return; // An earlier pixel already started this component.
        patch.add(j);
      }
    }
    for (const i of patch) scene[i] = interior ? track[i] : INTERIOR;
  }

  for (let i = width; i < scene.length - width; i++) {
    const interior = isInterior(i);
    if (isInterior(i - 1) === interior || isInterior(i - width) === interior) continue;
    if (interior || road(scene[i])) repair(i, interior);
  }
}

// A sliver between edge paint and the curb can be closer to the camera than
// the lane itself. Keep its asphalt, but don't seed or trace a route on it.
function markShoulders(track, width) {
  // Count any unlabeled gap toward the shoulder width, leaving its pixels untouched.
  function gapToEdge(start, step, limit) {
    let i = start;
    while (i !== limit && track[i] === 0) i += step;
    return i !== limit && roadEdges.has(track[i]) ? Math.abs(i - start) : Infinity;
  }

  for (let row = 0; row < track.length; row += width) {
    const end = row + width;
    for (let i = row; i < end; i++) {
      if (track[i] !== WHITE_LINE) continue;
      const start = i;
      while (i < end && track[i] === WHITE_LINE) i++;
      const paint = i - start;
      let left = start, right = i;
      while (left > row && track[left - 1] === ALTERNATIVE) left--;
      while (right < end && track[right] === ALTERNATIVE) right++;
      const leftWidth = start - left, rightWidth = right - i;
      if (!leftWidth || !rightWidth) continue;
      if (rightWidth > paint && leftWidth + gapToEdge(left - 1, -1, row - 1) < paint) {
        track.fill(ASPHALT, left, start);
      } else if (leftWidth > paint && rightWidth + gapToEdge(right, 1, end) < paint) {
        track.fill(ASPHALT, i, right);
      }
    }
  }
}

// Dashes can be separate scene markings or broken white lines on the surface.
// A cut lies between two pixels and never changes the exported paint or asphalt.
function laneDividers(track, objects, width) {
  const cuts = new Map(), ends = new Map();
  const painted = i => track[i] === WHITE_LINE || objects[i] === DASH_LINE;
  function cut(row, x) {
    if (!cuts.has(row)) cuts.set(row, new Set());
    cuts.get(row).add(Math.round(x));
  }
  function openAsphalt(y, x) {
    const column = Math.round(x), i = y * width + column;
    return column > 0 && column < width && track[i - 1] === ALTERNATIVE && track[i] === ALTERNATIVE
      && objects[i - 1] !== DASH_LINE && objects[i] !== DASH_LINE;
  }
  function project(a, b) {
    const slope = a === b ? 0 : (b.x - a.x) / (b.y - a.y);
    return y => a.x + slope * (y - a.y);
  }
  function bridge(from, to, projectedX) {
    for (let y = from + 1; y < to; y++) {
      if (!openAsphalt(y, projectedX(y))) return false;
    }
    for (let y = from + 1; y < to; y++) cut(y * width, projectedX(y));
    return true;
  }

  // Follow touching runs of paint to measure each stroke's direction.
  const strokes = [];
  let previous = [];
  for (let row = 0; row < track.length; row += width) {
    const current = [];
    for (let x = 0; x < width; x++) {
      if (!painted(row + x)) continue;
      const left = x;
      while (x + 1 < width && painted(row + x + 1)) x++;
      // Neither a road edge nor a stripe across the entire lane is a divider.
      if (!left || x + 1 === width || track[row + left - 1] !== ALTERNATIVE || track[row + x + 1] !== ALTERNATIVE) continue;
      const run = { y: row / width, x: (left + x + 1) / 2, width: x - left + 1, dash: objects[row + left] === DASH_LINE };
      if (run.dash) cut(row, run.x);
      let stroke = previous.find(runs => {
        const last = runs.at(-1);
        return last.y === run.y - 1 && last.dash === run.dash
          && Math.abs(last.x - run.x) <= (last.width + run.width) / 2;
      });
      if (!stroke) {
        stroke = [];
        strokes.push(stroke);
      }
      stroke.push(run);
      current.push(stroke);
    }
    // When two runs rejoin, prefer the established stripe over a stray texel.
    previous = current.sort((a, b) => b.length - a.length);
  }

  // Join aligned strokes over asphalt. Keep the projection of the nearest dash.
  const continuations = new Map();
  for (let i = 0; i < strokes.length; i++) {
    const far = strokes[i];
    const last = far.at(-1), a = far[Math.floor(far.length / 2)];
    if (far.length === 1 && !a.dash) continue;
    // A named dash is evidence on its own. A plain white line needs a match.
    const first = !continuations.has(far);
    let tip = first && a.dash ? far[0] : null;
    if (tip) continuations.set(far, project(tip, last));
    for (let j = i + 1; j < strokes.length; j++) {
      const near = strokes[j];
      const gap = near[0].y - last.y - 1;
      // Scale the search by the projected dash length as it shrinks in the distance.
      if (gap > 3 * far.length) break;
      if (gap < 1 || (near.length === 1 && !near[0].dash)) continue;
      // Project through the middles, ignoring tapered tips on longer dashes.
      const b = near[Math.floor(near.length / 2)];
      const projectedX = project(a, b);
      const aligned = (run, k, runs) => (runs.length > 3 && (k === 0 || k === runs.length - 1))
        || Math.abs(run.x - projectedX(run.y)) <= Math.max(1, run.width / 2);
      if (!far.every(aligned) || !near.every(aligned) || !bridge(last.y, near[0].y, projectedX)) continue;
      // Identify the painted parts of this divider as well as its gaps.
      for (const run of near) cut(run.y * width, run.x);
      if (first) {
        for (const run of far) cut(run.y * width, run.x);
        // Distant dashes can shrink to one row. Only follow them along a
        // confirmed divider, stopping at the last visible dash ahead.
        tip = far[0];
        for (let k = i - 1; k >= 0; k--) {
          const stroke = strokes[k], run = stroke[0];
          if (tip.y - run.y - 1 > 3 * far.length) break;
          if (stroke.length !== 1 || run.y >= tip.y || run.width > a.width + 1 || !stroke.every(aligned)) continue;
          // Ignore a fragment branching off a neighboring solid stripe.
          const above = (run.y - 1) * width + run.x - run.width / 2;
          if (!run.dash && run.y > 0 && track.subarray(above - 1, above + run.width + 1).includes(WHITE_LINE)) continue;
          if (!bridge(run.y, tip.y, projectedX)) break;
          cut(run.y * width, run.x);
          tip = run;
        }
      }
      continuations.delete(far);
      continuations.set(near, projectedX);
      break;
    }
    if (tip) {
      // At the last dash, each lane can continue on the other side of the paint.
      const row = tip.y * width, center = Math.round(tip.x);
      const left = tip.x - tip.width / 2 - 1, right = tip.x + tip.width / 2;
      ends.set(row + (tip.dash ? center - 1 : left), right);
      ends.set(row + (tip.dash ? center : right), left);
    }
  }
  // The car can be in a gap with the next dash still visible ahead.
  for (const [dash, projectedX] of continuations) {
    const start = dash.at(-1).y + 1;
    for (let y = start; openAsphalt(y, projectedX(y)); y++) {
      cut(y * width, projectedX(y));
    }
  }
  return { cuts, ends };
}

// Small unlabeled pit objects can split one lane into two runs. Only cross
// an unknown patch if its entire perimeter is asphalt, never a road edge.
function enclosedInRoad(surface, width, start) {
  const patch = new Set([start]);
  const limit = Math.max(9, surface.length / 3600); // Up to 32 × 32 pixels at 2560 × 1440.
  for (const i of patch) {
    surface[i] = 255; // Cache rejected patches so the next row won't search them again.
    if (patch.size > limit || i % width === 0 || i % width === width - 1) return false;
    for (const neighbor of [i - 1, i + 1, i - width, i + width]) {
      if (surface[neighbor] === 0) patch.add(neighbor);
      else if (surface[neighbor] !== ALTERNATIVE && !patch.has(neighbor)) return false;
    }
  }
  for (const i of patch) surface[i] = ALTERNATIVE;
  return true;
}

// Follow the lane in both directions from the closest visible asphalt.
// Flood-filling the whole surface would spill around the end of a divider.
function markCurrentLane(track, { cuts, ends }, width, seed) {
  const surface = new Uint8Array(track);
  function road(i) {
    return surface[i] === ALTERNATIVE || (surface[i] === 0 && enclosedInRoad(surface, width, i));
  }

  function markSpan(row, x) {
    const dividers = cuts.get(row);
    let left = x, right = x;
    while (left > 0 && !dividers?.has(left) && road(row + left - 1)) left--;
    while (right + 1 < width && !dividers?.has(right + 1) && road(row + right + 1)) right++;
    for (let i = row + left; i <= row + right; i++) {
      if (track[i] === ALTERNATIVE) track[i] = DIRECT;
    }
    return [left, right];
  }

  // The closest pixel on a bend can be a one-pixel tip of the road edge.
  // Start on the adjoining span so both passes follow the body of the road.
  const hasWidth = i => (i % width > 0 && track[i - 1] === ALTERNATIVE)
    || (i % width < width - 1 && track[i + 1] === ALTERNATIVE);
  if (!hasWidth(seed)) {
    const x = seed % width;
    const adjacent = [-width, width].flatMap(step => [seed + step, seed + step - 1, seed + step + 1]);
    seed = adjacent.find(i => track[i] === ALTERNATIVE && Math.abs(i % width - x) <= 1 && hasWidth(i)) ?? seed;
  }
  const start = seed - seed % width;
  const span = markSpan(start, seed % width);
  for (const step of [-width, width]) {
    let [left, right] = span;
    for (let row = start + step; row >= 0 && row < track.length; row += step) {
      // A bend can move a divider past the camera center in a single row.
      // Follow the previous lane's center through the turn.
      const center = (left + right) / 2;
      let next = -1, nearest = Infinity, paint = 0;
      for (let x = left; x <= right; x++) {
        if (track[row + x] === WHITE_LINE) paint++;
        const distance = Math.abs(x - center);
        if (track[row + x] === ALTERNATIVE && distance < nearest) {
          next = x;
          nearest = distance;
        }
      }
      if (next < 0) {
        // A transverse pit stripe can cover the full width of the lane.
        if (paint > (right - left + 1) / 2) continue;
        // A narrow bend can touch the previous row only at a corner, just
        // as it does in the exported road contour. Don't cross a divider.
        if (paint) break;
        // At a pit exit the lane can narrow away. Reach across only the
        // width of the dash that just ended, stopping at any new boundary.
        for (const direction of [-1, 1]) {
          const edge = direction < 0 ? left : right;
          const across = step < 0 ? ends.get(row + width + edge) : undefined;
          const limit = across ?? edge + direction;
          for (let x = edge + direction; x >= 0 && x < width && (x - limit) * direction <= 0; x += direction) {
            if (cuts.get(row)?.has(Math.max(x, x - direction))) break;
            if (track[row + x] === 0) continue;
            if (track[row + x] === ALTERNATIVE && Math.abs(x - center) < nearest) {
              next = x;
              nearest = Math.abs(x - center);
            }
            break;
          }
        }
        if (next < 0) break;
      }
      [left, right] = markSpan(row, next);
    }
  }
}

// A glimpse of asphalt through a fence doesn't establish a second route.
// Keep the whole lane if it continues into view beyond the fence.
function behindFence(track, overlay, width, [x, y]) {
  const start = y * width + x;
  if (overlay[start] !== FENCE) return false;
  const patch = new Set([start]);
  for (const i of patch) {
    if (overlay[i] !== FENCE) return false;
    const left = i % width === 0 ? i : i - 1;
    const right = i % width === width - 1 ? i : i + 1;
    for (let col = left; col <= right; col++) {
      for (let j = col - width; j <= col + width; j += width) {
        if (track[j] === ALTERNATIVE) patch.add(j);
      }
    }
  }
  return true;
}

// A distant white divider can move farther than its width between rows.
// Follow the asphalt on both sides even when the paint pixels don't touch.
function traceRoads(track, cuts, width, height) {
  const bands = [];
  const touches = (a, b) => a.left <= b.right && b.left <= a.right;
  let previous = [];
  for (let row = 0; row < track.length; row += width) {
    const dividers = cuts.get(row);
    const current = [];
    for (let x = 0; x < width; x++) {
      if (track[row + x] !== ALTERNATIVE) continue;
      const runs = [];
      while (x < width && track[row + x] === ALTERNATIVE) {
        const left = x;
        do { x++; } while (x < width && track[row + x] === ALTERNATIVE && !dividers?.has(x));
        const run = { left, right: x, split: false };
        const before = runs.at(-1);
        if (before) {
          // Count three rows of the same divider. A stray paint pixel next
          // to a dash must not inherit the gap and swap the two lane IDs.
          run.dashed = dividers?.has(Math.round((before.right + left) / 2)) ?? false;
          run.above = previous.find(pair => pair.run.dashed === run.dashed
            && touches(before, pair.before) && touches(run, pair.run))?.run;
          if (run.above?.above) run.split = run.above.split = run.above.above.split = true;
          current.push({ before, run });
        }
        runs.push(run);
        while (x < width && track[row + x] === WHITE_LINE) x++;
      }
      bands.push({ row, runs });
    }
    previous = current;
  }

  // Alternate IDs across dividers. Follow the same side of a continuing line,
  // using overlap only when a lane enters or leaves the frame.
  const ids = new Uint8Array(track);
  for (const { row, runs } of bands) {
    let side = 1, overlap = 0;
    for (const run of runs) {
      if (run.split) side = -side;
      if (run.split && run.above) {
        overlap = run.above.second ? -side : side;
        break;
      }
      for (let x = run.left; x < run.right; x++) {
        const above = ids[row - width + x];
        if (above === ALTERNATIVE) overlap += side;
        if (above === SECOND_ALTERNATIVE) overlap -= side;
      }
    }
    let second = overlap < 0;
    for (const run of runs) {
      if (run.split) second = !second;
      run.second = second;
      if (second) ids.fill(SECOND_ALTERNATIVE, row + run.left, row + run.right);
    }
  }
  const regions = maskPolygons(ids, width, height, true, exactSurfaceIds);
  for (const region of regions) if (region.id === SECOND_ALTERNATIVE) region.id = ALTERNATIVE;
  return regions;
}

function roadPolygons(track, dividers, width, height) {
  const regions = traceRoads(track, dividers.cuts, width, height);
  if (regions.some(region => region.id === DIRECT)) return regions;

  // The closest asphalt can be a speck discarded by the contour area filter.
  // Find the closest pixel on a surviving road and follow its dividers again.
  let closest, seed = -1, nearest = Infinity;
  for (const region of regions) {
    if (region.id !== ALTERNATIVE) continue;
    const { points } = region;
    for (let i = 0; i < points.length; i++) {
      const [right, bottom] = points[i], [left] = points[(i + 1) % points.length];
      // Bottom edges run right to left. Measure to the nearest pixel on
      // each edge, including when the camera center lies between vertices.
      if (left >= right) continue;
      const x = Math.max(left, Math.min(right - 1, Math.floor((width - 1) / 2)));
      const distance = (x + 0.5 - width / 2) ** 2 + (height - bottom + 0.5) ** 2;
      if (distance < nearest) {
        nearest = distance;
        closest = region;
        seed = (bottom - 1) * width + x;
      }
    }
  }
  if (!closest) return regions;
  markCurrentLane(track, dividers, width, seed);
  const retraced = traceRoads(track, dividers.cuts, width, height);
  if (retraced.some(region => region.id === DIRECT)) return retraced;
  // If even the split would be filtered out, keep the visible road whole.
  closest.id = DIRECT;
  return regions;
}

function projectAnnotations(nativeImage, [image, surface, scene, grids]) {
  const frame = nativeImage.createFromBuffer(image);
  const { width, height } = frame.getSize();
  if (!width || !height || width > 8192 || height > 8192) throw new Error('Invalid camera frame.');
  const shapes = [], previewShapes = [];
  const add = (label, { points, rings }) => {
    shapes.push({ label, points, group_id: null, shape_type: 'polygon', flags: {} });
    previewShapes.push({ label, rings: rings ?? [points] });
  };
  const track = readMask(surface, width, height);
  const objects = readMask(scene, width, height);
  const overlay = readMask(grids, width, height);
  const visible = cameraVisibility(frame, width, height);
  cleanCockpit(track, objects, width, height);
  for (let i = 0; i < track.length; i++) {
    if (track[i] > 20) throw new Error('Unexpected track label ID.');
    // Older companions put white lines only in the scene and used different
    // asphalt IDs for pit lanes and main roads. Neither determines driving use.
    if (objects[i] === WHITE_LINE || overlay[i] === WHITE_LINE) {
      track[i] = WHITE_LINE;
      if (overlay[i] === WHITE_LINE) overlay[i] = 0;
    } else if (isAsphalt(track[i])) {
      track[i] = ALTERNATIVE;
    }
  }
  markShoulders(track, width);
  let seed = -1, nearest = Infinity;
  for (let i = 0; i < track.length; i++) {
    const id = objects[i];
    const cockpit = id === INTERIOR || id === 16;
    if (visible[i] && track[i] === ALTERNATIVE && !cockpit && overlay[i] !== FENCE) {
      const x = i % width + 0.5, y = Math.floor(i / width) + 0.5;
      const distance = (x - width / 2) ** 2 + (height - y) ** 2;
      if (distance < nearest) {
        nearest = distance;
        seed = i;
      }
    }
    if (!cockpit && id <= 20 && id !== DASH_LINE) objects[i] = 0;
  }
  const dividers = laneDividers(track, objects, width);
  if (seed >= 0) markCurrentLane(track, dividers, width, seed);
  for (let i = 0; i < track.length; i++) {
    // Follow the road behind pillars and traffic, then exclude the cockpit.
    if (objects[i] === INTERIOR || objects[i] === 16) track[i] = 0;
    // A single scanline split by a transverse stripe is still the same lane.
    else if (track[i] === ALTERNATIVE && track[i - width] === DIRECT && track[i + width] === DIRECT) {
      track[i] = DIRECT;
    }
  }
  const hiddenGeometry = clipToVisibility(track, objects, overlay, visible, width);
  const background = roadPolygons(track, dividers, width, height);
  const gridRegions = maskPolygons(overlay, width, height, true);
  // A valid night capture can lose every track polygon to darkness.
  if (!hiddenGeometry && !gridRegions.length && !background.some(region => region.id !== 9 && region.id !== WHITE_LINE)) {
    throw new Error('No labeled track geometry in this view. Check the track materials and camera.');
  }
  for (const region of background) {
    const { id, points } = region;
    if (id === ALTERNATIVE || id === DIRECT) add(labels[ASPHALT], region);
    if (id === ALTERNATIVE && behindFence(track, overlay, width, points[0])) continue;
    add(labels[id], region);
  }
  // A grid occupies the same pixels as the scene seen through its openings.
  for (const region of maskPolygons(objects, width, height, true).concat(gridRegions)) {
    add(region.id > 20 ? 'car' : labels[region.id], region);
  }
  return { frame, shapes, previewShapes, width, height };
}

async function savePair(folder, image, { frame, shapes, width, height }) {
  const stem = 'ac_' + Date.now() + '_' + randomUUID().slice(0, 8);
  const imagePath = stem + '.jpg';
  // Preserve CSP's JPEG bytes. Older companions need one full-resolution conversion.
  const jpg = image.readUInt16BE(0) === 0xffd8 ? image : frame.toJPEG(95);
  const annotation = {
    version: '6.0.0', flags: {}, shapes, imagePath, imageData: null,
    imageWidth: width, imageHeight: height,
  };
  const created = [];
  try {
    for (const [name, data] of [[imagePath, jpg], [stem + '.json', JSON.stringify(annotation)]]) {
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
