// Closed Douglas-Peucker, starting with the most distant vertex from the first.
function simplify(points, area) {
  if (points.length <= 4) return points;
  const keep = new Uint8Array(points.length);
  keep[0] = 1;
  const stack = [0, points.length];
  while (stack.length) {
    const end = stack.pop();
    const start = stack.pop();
    const [x, y] = points[start];
    const [x2, y2] = points[end % points.length];
    const dx = x2 - x, dy = y2 - y;
    const length2 = dx * dx + dy * dy;
    let maxDistance2 = 1.5 ** 2;
    let split = -1;
    for (let i = start + 1; i < end; i++) {
      const u = points[i][0] - x, v = points[i][1] - y;
      const t = length2 ? Math.max(0, Math.min(1, (u * dx + v * dy) / length2)) : 0;
      const distance2 = (u - t * dx) ** 2 + (v - t * dy) ** 2;
      if (distance2 > maxDistance2) {
        split = i;
        maxDistance2 = distance2;
      }
    }
    if (split !== -1) {
      keep[split] = 1;
      stack.push(start, split, split, end);
    }
  }
  const reduced = points.filter((_, i) => keep[i]);
  let twiceArea = 0;
  for (let i = 0; i < reduced.length; i++) {
    const [x, y] = reduced[i];
    const [nextX, nextY] = reduced[(i + 1) % reduced.length];
    twiceArea += x * nextY - y * nextX;
  }
  // Small or narrow markings can collapse even with a low pixel tolerance.
  return Math.abs(twiceArea / 2 - area) > Math.abs(area) * 0.1 ? points : reduced;
}

// Labelme and YOLO use one path per instance. Walk each hole backwards
// relative to its outline, retracing the bridge so it adds no filled area.
function joinHoles(holes) {
  // A ray to the left can hit a previously joined hole.
  holes.sort((a, b) => a.ring[0][0] - b.ring[0][0]);
  for (const { polygon, ring } of holes) {
    const { points } = polygon;
    // The SVG preview can stroke each boundary without tracing Labelme's bridges.
    polygon.rings ??= [points];
    polygon.rings.push(ring);
    const [hx, hy] = ring[0];
    let edge = 0, hit = -Infinity, nearest = Infinity;
    for (let i = 0; i < points.length; i++) {
      const [x1, y1] = points[i], [x2, y2] = points[(i + 1) % points.length];
      // Simplification can shift an edge past a one-pixel rim. Keep the
      // closest vertex as a fallback until the ray hits an edge.
      const d = (x1 - hx) ** 2 + (y1 - hy) ** 2;
      if (hit === -Infinity && d < nearest) {
        nearest = d;
        edge = i;
      }
      if (y1 === y2 || hy < Math.min(y1, y2) || hy > Math.max(y1, y2)) continue;
      const x = x1 + (hy - y1) * (x2 - x1) / (y2 - y1);
      if (x <= hx && x > hit) {
        hit = x;
        edge = i;
      }
    }
    const bridge = hit === -Infinity ? points[edge] : [hit, hy];
    polygon.points = points.slice(0, edge + 1).concat([bridge], ring, [ring[0], bridge], points.slice(edge + 1));
  }
}

function maskPolygons(ids, width, height, preserveHoles = false, exactIds) {
  if (!(ids instanceof Uint8Array) || !Number.isInteger(width) || !Number.isInteger(height)
    || width <= 0 || height <= 0 || ids.length !== width * height) {
    throw new Error('Invalid segmentation mask dimensions.');
  }
  // A zero border lets the boundary walk treat frame edges like background.
  const stride = width + 2;
  // A few isolated texels on leaves and distant signs create hundreds of
  // unusable training instances. Keep long, thin objects such as road lines.
  const minArea = Math.max(4, width * height / 60000);
  const pixels = new Uint8Array((height + 2) * stride);
  const visitedTop = preserveHoles || exactIds ? new Uint32Array(pixels.length) : new Uint8Array(pixels.length);
  const owners = [null], holes = [];
  for (let y = 0; y < height; y++) {
    pixels.set(ids.subarray(y * width, (y + 1) * width), (y + 1) * stride + 1);
  }
  const step = [1, stride, -1, -stride];
  const dx = [1, 0, -1, 0], dy = [0, 1, 0, -1];
  const polygons = [];
  const corners = [];
  for (let row = 0; row < height; row++) {
    const offset = (row + 1) * stride + 1;
    for (let col = 0; col < width; col++) {
      const start = offset + col;
      const id = pixels[start];
      if (!id || id === pixels[start - stride] || visitedTop[start]) continue;
      const exact = exactIds?.has(id);
      const keepHoles = preserveHoles || exact;
      if (!exact && id === pixels[start - 1]) {
        // A left turn onto a top edge can start the bottom of a hole.
        if (!preserveHoles || id !== pixels[start - stride - 1]) continue;
      } else if (!exact && id !== pixels[start + 1] && id !== pixels[start + stride]) continue;

      // Turn right at diagonal contacts to separate objects. Exact contours
      // can share a vertex to keep one-pixel diagonal markings continuous.
      corners.length = 0;
      let north = start;
      let x = col, y = row, pixel = start, direction = 0, previous = -1, area = 0;
      do {
        if (direction !== previous) corners.push(x, y);
        previous = direction;
        if (direction === 0) visitedTop[pixel] = owners.length;
        if (pixel < north) north = pixel;
        area += x * dy[direction];
        x += dx[direction];
        y += dy[direction];
        const ahead = pixel + step[direction];
        const left = (direction + 3) % 4;
        if ((exact || pixels[ahead] === id) && pixels[ahead + step[left]] === id) {
          pixel = ahead + step[left];
          direction = left;
        } else if (pixels[ahead] !== id) {
          direction = (direction + 1) % 4;
        } else {
          pixel = ahead;
        }
      } while (pixel !== start || direction !== 0);

      // Above a hole, follow its solid pixels to an already traced edge of
      // the same component. This also works for islands nested inside holes.
      let owner;
      if (area < 0) {
        if (!keepHoles) continue;
        while (pixels[north - stride] === id) north -= stride;
        owner = owners[visitedTop[north]];
        owners.push(owner);
        if (!owner || (!exact && -area < minArea)) continue;
      } else if (area < minArea) {
        // Reserve this index so a hole in discarded paint can't attach to the next lane.
        if (keepHoles) owners.push(null);
        continue;
      }
      const points = [];
      for (let i = 0; i < corners.length; i += 2) points.push([corners[i], corners[i + 1]]);
      // Simplifying adjacent regions independently can move one edge across the other.
      const ring = exact ? points : simplify(points, area);
      if (area > 0) {
        const polygon = { id, points: ring };
        polygons.push(polygon);
        if (keepHoles) owners.push(polygon);
      } else {
        let left = 0;
        for (let i = 1; i < ring.length; i++) if (ring[i][0] < ring[left][0]) left = i;
        holes.push({ polygon: owner, ring: ring.slice(left).concat(ring.slice(0, left)) });
      }
    }
  }
  joinHoles(holes);
  return polygons;
}

module.exports = { maskPolygons };
