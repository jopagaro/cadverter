// The mesh GET /mesh answers with, read for the 3D view. Its format is described in viewmesh.py.

import { Vector3 } from './vendor/three.js';

export function parseMesh(buffer) {
  const view = new DataView(buffer);
  const ascii = (from, length) => new TextDecoder().decode(new Uint8Array(buffer, from, length));
  if (ascii(0, 4) !== 'CVM1') throw new Error('The engine sent a 3D view this app doesn’t understand.');
  const headerLength = view.getUint32(4, true);
  const header = JSON.parse(ascii(8, headerLength));
  let offset = 8 + headerLength;
  const take = (Type, count) => {
    const array = new Type(buffer, offset, count);
    offset += array.byteLength;
    return array;
  };
  const positions = take(Float32Array, header.vertices * 3);
  const normals = take(Float32Array, header.vertices * 3);
  const indices = take(Uint32Array, header.triangles * 3);
  const ranges = take(Uint32Array, header.faces * 2);      // per face: first triangle, count
  const edgePoints = take(Float32Array, header.edge_points * 3);
  const edgeSegments = take(Uint32Array, header.edge_segments * 2);

  const start = (face) => (face < header.faces ? ranges[face * 2] * 3 : indices.length);
  // An assembly's placed copies, each a run of faces and so a run of indices. Faces that belong
  // to none are runs without a name, so that together these are the whole mesh. None for a part.
  const components = [];
  const run = (first, count, name, color) => {
    if (count > 0) components.push({ name, color, first, count, from: start(first), to: start(first + count) });
  };
  let next = 0;
  for (const { name, color, first, count } of header.components ?? []) {
    run(next, first - next);
    run(first, count, name, color);
    next = first + count;
  }
  if (components.length) run(next, header.faces - next);
  const known = (faces) => [...new Set(faces)].filter((id) => id >= 1 && id <= header.faces);

  return {
    positions, normals, indices, edgePoints, edgeSegments, components, bbox: header.bbox, units: header.units,

    /** Faces are numbered from 1, and their triangles are contiguous and in order. */
    faceOfTriangle(triangle) {
      return inRun(header.faces, (n) => [ranges[n * 2], ranges[n * 2 + 1]], triangle) + 1 || null;
    },

    /** The component a face belongs to, as its place in ``components``; -1 for a part's. */
    componentOf(face) {
      return inRun(components.length, (n) => [components[n].first, components[n].count], face - 1);
    },

    trianglesOf(faces) {
      const parts = known(faces).map((id) => indices.subarray(start(id - 1), start(id - 1) + ranges[id * 2 - 1] * 3));
      return concatenate(parts);
    },

    /** Where some faces are, and which way they face on average: a length of 1 is one flat
        face, 0 is every way at once, like a bore. *moved* tells how far a component has moved. */
    region(faces, moved) {
      const low = new Vector3(Infinity, Infinity, Infinity), high = low.clone().negate();
      const facing = new Vector3();
      const [a, b, c] = [new Vector3(), new Vector3(), new Vector3()];
      let area = 0;
      for (const face of known(faces)) {
        const move = moved(this.componentOf(face));
        const triangles = this.trianglesOf([face]);
        for (let i = 0; i < triangles.length; i += 3) {
          [a, b, c].forEach((corner, k) => {
            corner.fromArray(positions, triangles[i + k] * 3).add(move);
            low.min(corner);
            high.max(corner);
          });
          const normal = b.sub(a).cross(c.sub(a));
          facing.add(normal);
          area += normal.length();
        }
      }
      return area ? {
        center: low.clone().add(high).multiplyScalar(0.5),
        radius: Math.max(low.distanceTo(high) / 2, 1e-3),
        facing: facing.divideScalar(area),
      } : null;
    },
  };
}

/** Which of *count* runs, each [first, length] and in order, has *n* in it; -1 if none. */
function inRun(count, run, n) {
  let low = 0, high = count - 1;
  while (low <= high) {
    const mid = (low + high) >> 1;
    const [first, length] = run(mid);
    if (n < first) high = mid - 1;
    else if (n >= first + length) low = mid + 1;
    else return mid;
  }
  return -1;
}

/** Lists of indices as one. */
export function concatenate(parts) {
  const out = new Uint32Array(parts.reduce((n, p) => n + p.length, 0));
  let at = 0;
  for (const part of parts) { out.set(part, at); at += part.length; }
  return out;
}
