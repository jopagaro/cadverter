// An assembly in the 3D view, as arithmetic on its mesh: which lines belong to which component,
// and where each component goes when the assembly is pulled apart.

/** Which component each vertex belongs to. A component has the range of ``indices`` it is drawn
    with, ``from`` up to ``to``. */
export function vertexOwners({ indices, positions }, components) {
  const owners = new Int32Array(positions.length / 3).fill(-1);
  components.forEach(({ from, to }, c) => { for (let i = from; i < to; i++) owners[indices[i]] = c; });
  // One that no triangle uses goes with its neighbour, as vertices come face by face.
  for (let v = 0; v < owners.length; v++) if (owners[v] < 0) owners[v] = v ? owners[v - 1] : 0;
  return owners;
}

/**
 * Which component each edge point belongs to. The mesh doesn't say, but an edge ends at corners
 * of its own component's faces. Where components touch, an edge can end at corners of several;
 * then the order tells, as both faces and edges come component by component.
 */
export function edgeOwners(mesh, vertexOwner) {
  const { edgePoints, edgeSegments } = mesh;
  const result = new Uint32Array(edgePoints.length / 3);
  const edges = [];                            // the first and last point of each, in turn
  for (let i = 0; i < edgeSegments.length; i += 2) {
    if (i && edgeSegments[i] === edgeSegments[i - 1]) edges[edges.length - 1] = edgeSegments[i + 1];
    else edges.push(edgeSegments[i], edgeSegments[i + 1]);
  }

  const cells = new Cells(mesh, edges.length);
  for (const point of edges) cells.add(point);
  cells.fill(vertexOwner);

  const point = (n) => edgePoints.subarray(n * 3, n * 3 + 3);
  const shared = new Map();                    // where an edge ends → those already given out
  let current = 0;
  for (let e = 0; e < edges.length; e += 2) {
    const [first, last] = [edges[e], edges[e + 1]];
    const there = cells.owners(last);
    const candidates = cells.owners(first).filter((c) => there.includes(c)).sort((a, b) => a - b);
    if (candidates.length === 1) [current] = candidates;
    else if (candidates.length) {
      // Parts that fit together have the very same edge twice: the next one takes its own.
      const key = `${cells.name(first)} ${cells.name(last)}`;
      const middle = point((first + last) >> 1);
      const taken = shared.get(key) ?? [];
      const free = candidates.filter((c) => !taken.some((t) => t.owner === c
        && t.middle.every((v, axis) => Math.abs(v - middle[axis]) <= cells.size)));
      current = free.find((c) => c >= current) ?? free[0] ?? candidates[0];
      shared.set(key, [...taken, { owner: current, middle }]);
    }
    result.fill(current, first, last + 1);
  }
  return result;
}

/** The small cells of space around a mesh's edge ends, and the components with a corner in each.
    An open-addressed hash table, as a machine has millions of vertices to look up. */
class Cells {
  constructor({ bbox, positions, edgePoints }, ends) {
    Object.assign(this, { bbox, positions, edgePoints });
    // Far smaller than any detail, yet larger than what rounding does to a place.
    const diagonal = Math.hypot(bbox[3] - bbox[0], bbox[4] - bbox[1], bbox[5] - bbox[2]);
    this.size = Math.max(diagonal * 1e-5, Math.max(...bbox.map(Math.abs)) * 1e-6, 1e-12);
    const room = 2 ** Math.ceil(Math.log2(ends * 8 * 2 + 1));
    this.mask = room - 1;
    this.keys = new Float64Array(room).fill(-1);
    this.latest = new Int32Array(room).fill(-1);
    this.found = new Map();
  }

  key(x, y, z) { return (x * 131072 + y) * 131072 + z; }

  slot(x, y, z) {
    const key = this.key(x, y, z);
    let slot = (Math.imul(x, 73856093) ^ Math.imul(y, 19349663) ^ Math.imul(z, 83492791)) & this.mask;
    while (this.keys[slot] !== key && this.keys[slot] !== -1) slot = (slot + 1) & this.mask;
    return slot;
  }

  /** The cells within half a cell of an edge point: one that lies near a side is found from both. */
  around(point) {
    const low = [0, 1, 2].map((axis) => Math.floor((this.edgePoints[point * 3 + axis] - this.bbox[axis]) / this.size + 0.5));
    return [0, 1, 2, 3, 4, 5, 6, 7].map((n) => [low[0] + (n & 1), low[1] + ((n >> 1) & 1), low[2] + (n >> 2)]);
  }

  add(point) { for (const cell of this.around(point)) this.keys[this.slot(...cell)] = this.key(...cell); }

  name(point) { return this.key(...this.around(point)[0]); }

  fill(vertexOwner) {
    const { positions, bbox, size, keys, latest, found } = this;
    for (let v = 0, i = 0; v < vertexOwner.length; v++, i += 3) {
      const slot = this.slot(Math.floor((positions[i] - bbox[0]) / size) + 1,
        Math.floor((positions[i + 1] - bbox[1]) / size) + 1, Math.floor((positions[i + 2] - bbox[2]) / size) + 1);
      const owner = vertexOwner[v];
      if (keys[slot] === -1 || latest[slot] === owner) continue;
      latest[slot] = owner;
      if (found.has(slot)) found.get(slot).push(owner); else found.set(slot, [owner]);
    }
  }

  owners(point) {
    return [...new Set(this.around(point).flatMap((cell) => this.found.get(this.slot(...cell)) ?? []))];
  }
}

// The most components others can sit inside of: the largest ones. Keeps thousands of parts quick.
const HOSTS = 200;
const AXES = [0, 1, 2];

/** The box around each component: ``low``, ``high``, ``size`` and ``middle``, each [x, y, z]. */
export function boxes({ positions, bbox }, vertexOwner, count) {
  const parts = Array.from({ length: count }, () => ({ low: [Infinity, Infinity, Infinity], high: [-Infinity, -Infinity, -Infinity] }));
  for (let v = 0, i = 0; v < vertexOwner.length; v++) {
    const { low, high } = parts[vertexOwner[v]];
    for (let axis = 0; axis < 3; axis++, i++) {
      const value = positions[i];
      if (value < low[axis]) low[axis] = value;
      if (value > high[axis]) high[axis] = value;
    }
  }
  for (const part of parts) {
    if (part.low[0] > part.high[0]) part.low = part.high = AXES.map((axis) => (bbox[axis] + bbox[axis + 3]) / 2);   // nothing drawn
    part.size = AXES.map((axis) => part.high[axis] - part.low[axis]);
    part.middle = AXES.map((axis) => (part.low[axis] + part.high[axis]) / 2);
  }
  return parts;
}

/**
 * How far each component moves when the assembly is fully apart, as [x, y, z].
 *
 * Away from the middle, in general. That alone would leave a screw in its hole and a bearing in
 * its housing, so a component that sits inside a larger one slides out of it instead, the way it
 * went in: along its length if it is long (a screw, a shaft), through its thickness if it is flat
 * (a ring, a lid), and head first.
 */
export function explosion(mesh, vertexOwner, parts) {
  const { bbox } = mesh;
  const centre = AXES.map((axis) => (bbox[axis] + bbox[axis + 3]) / 2);
  const gap = Math.hypot(...AXES.map((axis) => bbox[axis + 3] - bbox[axis])) * 0.03;
  const wide = widths(mesh, vertexOwner, parts);
  const bulk = (part) => part.size[0] * part.size[1] * part.size[2];
  const way = parts.map((part) => wayOut(part.size));
  const moves = [], hosts = [];

  for (const c of parts.map((_, n) => n).sort((a, b) => bulk(parts[b]) - bulk(parts[a]) || a - b)) {
    const part = parts[c];
    const along = (host) => way[c] ?? way[host] ?? 2;
    const host = hosts.findLast((other) => holds(parts[other], part, along(other)));      // the smallest one
    if (host === undefined) {
      moves[c] = part.middle.map((value, axis) => value - centre[axis]);
    } else {
      const axis = along(host), around = parts[host];
      const head = wide[c * 6 + axis * 2 + 1] - wide[c * 6 + axis * 2];
      const ahead = part.middle[axis] - around.middle[axis];
      const up = Math.abs(head) > part.size[axis] * 0.02 ? head > 0
        : Math.abs(ahead) > around.size[axis] * 0.02 ? ahead > 0
          : axis !== 1;                                        // either way: towards the Iso view
      moves[c] = [...moves[host]];
      moves[c][axis] += up ? around.high[axis] - part.low[axis] + gap : around.low[axis] - part.high[axis] - gap;
    }
    if (hosts.length < HOSTS) hosts.push(c);
  }
  return moves;
}

/** Whether a part sits inside another, and would slide out of it along *axis*. */
function holds(host, part, axis) {
  return AXES.every((a) => {
    const inside = Math.min(host.high[a], part.high[a]) - Math.max(host.low[a], part.low[a]);
    return inside > part.size[a] * (a === axis ? 0.02 : 0.9);
  });
}

/** The axis a part slides along, from its size: the one that is unlike the other two. */
function wayOut(size) {
  const [short, , long] = [...AXES].sort((a, b) => size[a] - size[b]);
  const middle = size[3 - short - long];
  if (size[long] < size[short] * 1.05) return null;            // a ball, a cube
  return size[long] * size[short] > middle * middle ? long : short;
}

/** How wide each component is around each axis, in the lower and in the upper half along it:
    which end of a screw is its head. */
function widths({ positions }, vertexOwner, parts) {
  const wide = new Float64Array(parts.length * 6);
  const away = [0, 0, 0];
  for (let v = 0, i = 0; v < vertexOwner.length; v++) {
    const c = vertexOwner[v], { middle } = parts[c];
    for (let axis = 0; axis < 3; axis++, i++) away[axis] = positions[i] - middle[axis];
    for (let axis = 0; axis < 3; axis++) {
      const across = Math.hypot(away[(axis + 1) % 3], away[(axis + 2) % 3]);
      const at = c * 6 + axis * 2 + (away[axis] > 0 ? 1 : 0);
      if (across > wide[at]) wide[at] = across;
    }
  }
  return wide;
}
