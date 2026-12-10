// The 3D view: the part as the engine tessellated it (GET /mesh, format in viewmesh.py), each
// triangle tagged with its B-REP face, so a click selects a face and an answer can light one up.

import {
  AmbientLight, BufferAttribute, BufferGeometry, Color, DirectionalLight, DoubleSide, Group,
  LineBasicMaterial, LineSegments, Mesh, MeshBasicMaterial, MeshPhongMaterial, OrbitControls,
  PerspectiveCamera, Raycaster, Scene, Vector2, Vector3, WebGLRenderer,
} from './vendor/three.js';

// Straight down or up needs a hair's tilt, to say which way is up on screen.
const TILT = 1e-4;
export const PRESETS = {
  Iso: [1, -1, 1], Front: [0, -1, 0], Back: [0, 1, 0], Left: [-1, 0, 0], Right: [1, 0, 0],
  Top: [0, -TILT, 1], Bottom: [0, TILT, -1],
};

const STYLES = {
  light: { body: 0xB9C2CC, edge: 0x2B323B, highlight: 0x2A78D6, ambient: 1.5 },
  dark: { body: 0x8C97A5, edge: 0x0A0C0F, highlight: 0x5B6CFF, ambient: 1.1 },
};

export class PartViewer {
  /** Throws where the browser has no WebGL. */
  constructor(canvas, { onPick }) {
    this.canvas = canvas;
    this.renderer = new WebGLRenderer({ canvas, antialias: true, alpha: true });
    this.scene = new Scene();
    this.camera = new PerspectiveCamera(30, 1, 0.1, 1000);
    this.camera.up.set(0, 0, 1);
    // A key light riding on the camera, so whatever you look at is lit, and a weak fill.
    for (const [intensity, x, y] of [[2.4, -0.5, 0.6], [0.6, 0.8, -0.7]]) {
      const light = new DirectionalLight(0xffffff, intensity);
      light.position.set(x, y, 1);
      light.target.position.set(0, 0, -1);
      this.camera.add(light, light.target);
    }
    this.ambient = new AmbientLight(0xffffff, 1);
    this.part = new Group();
    this.scene.add(this.camera, this.ambient, this.part);

    this.body = new MeshPhongMaterial({ side: DoubleSide, specular: 0x222222, shininess: 30, ...behind(1) });
    this.edges = new LineBasicMaterial({ transparent: true, opacity: 0.85 });
    this.lit = new MeshPhongMaterial({ side: DoubleSide, specular: 0x222222, shininess: 30 });
    // The same faces again, faintly, over everything: a highlight round the back still shows.
    this.ghost = new MeshBasicMaterial({ side: DoubleSide, transparent: true, opacity: 0.22, depthTest: false, depthWrite: false });

    this.controls = new OrbitControls(this.camera, canvas);
    this.controls.addEventListener('change', () => this.draw());
    new ResizeObserver(() => this.resize()).observe(canvas);

    let down = null;
    canvas.addEventListener('pointerdown', (e) => { down = [e.clientX, e.clientY]; this.motion = null; });
    canvas.addEventListener('pointerup', (e) => {
      if (down && e.button === 0 && Math.hypot(e.clientX - down[0], e.clientY - down[1]) < 4) onPick(this.faceAt(e));
      down = null;
    });
    this.setTheme('light');
  }

  load(buffer) {
    const mesh = parseMesh(buffer);
    this.clear();
    this.mesh = mesh;

    this.position = new BufferAttribute(mesh.positions, 3);
    this.normal = new BufferAttribute(mesh.normals, 3);
    this.solid = new Mesh(this.geometry(mesh.indices), this.body);
    const lines = new BufferGeometry();
    lines.setAttribute('position', new BufferAttribute(mesh.edgePoints, 3));
    lines.setIndex(new BufferAttribute(mesh.edgeSegments, 1));
    this.part.add(this.solid, new LineSegments(lines, this.edges));

    const [x0, y0, z0, x1, y1, z1] = mesh.bbox;
    this.center = new Vector3((x0 + x1) / 2, (y0 + y1) / 2, (z0 + z1) / 2);
    this.radius = Math.max(Math.hypot(x1 - x0, y1 - y0, z1 - z0) / 2, 1e-3);
    this.resize();
    this.look('Iso', false);
  }

  clear() {
    for (const node of this.part.children) node.geometry.dispose();
    this.part.clear();
    this.mesh = this.solid = null;
    this.highlighted = [];
    this.draw();
  }

  geometry(indices) {
    const geometry = new BufferGeometry();
    geometry.setAttribute('position', this.position);
    geometry.setAttribute('normal', this.normal);
    geometry.setIndex(new BufferAttribute(indices, 1));
    return geometry;
  }

  highlight(faces) {
    if (!this.mesh) return;
    for (const node of this.highlighted) { node.geometry.dispose(); this.part.remove(node); }
    this.highlighted = [];
    const indices = this.mesh.trianglesOf(faces);
    if (indices.length) {
      this.highlighted = [new Mesh(this.geometry(indices), this.lit), new Mesh(this.geometry(indices), this.ghost)];
      this.highlighted[1].renderOrder = 2;
      this.part.add(...this.highlighted);
    }
    this.draw();
  }

  /** Frame the whole part from a standard direction. */
  look(preset, animated = true) {
    if (this.mesh) this.moveTo(this.center, this.radius, new Vector3(...PRESETS[preset]), animated);
  }

  /** Turn to some faces: keep the user's angle unless the faces turn away from it, and come
      close enough to see them without losing the part. */
  lookAtFaces(faces) {
    const region = this.mesh?.region(faces);
    if (!region) return;
    const direction = this.camera.position.clone().sub(this.controls.target).normalize();
    if (region.facing.length() > 0.5) {
      const facing = region.facing.clone().normalize();
      if (direction.dot(facing) < 0.2) direction.add(facing.multiplyScalar(1.5));
    }
    const radius = Math.min(Math.max(region.radius * 2.5, this.radius * 0.3), this.radius);
    this.moveTo(region.center, radius, direction, true);
  }

  moveTo(target, radius, direction, animated) {
    const vertical = (this.camera.fov * Math.PI) / 360;
    const horizontal = Math.atan(Math.tan(vertical) * this.camera.aspect);
    const distance = (radius / Math.sin(Math.min(vertical, horizontal))) * 1.04;
    const position = target.clone().add(direction.clone().normalize().multiplyScalar(distance));
    const from = { position: this.camera.position.clone(), target: this.controls.target.clone() };
    const still = !animated || matchMedia('(prefers-reduced-motion: reduce)').matches;
    const began = performance.now();
    const motion = this.motion = {};       // a newer move, or the user's hand, takes over
    const step = (now) => {
      if (this.motion !== motion) return;
      const t = still ? 1 : Math.min(1, (now - began) / 400);
      const eased = t * t * (3 - 2 * t);
      // Swing round the target rather than cut through the part.
      const a = from.position.clone().sub(from.target), b = position.clone().sub(target);
      const length = a.length() + (b.length() - a.length()) * eased;
      this.controls.target.lerpVectors(from.target, target, eased);
      this.camera.position.copy(a.normalize().lerp(b.normalize(), eased).normalize().multiplyScalar(length)).add(this.controls.target);
      if (t === 1) this.camera.position.copy(position);
      this.controls.update();
      this.draw();
      if (t < 1) requestAnimationFrame(step);
    };
    if (still) step(began); else requestAnimationFrame(step);
  }

  faceAt(event) {
    if (!this.solid) return null;
    const box = this.canvas.getBoundingClientRect();
    const point = new Vector2(((event.clientX - box.left) / box.width) * 2 - 1, 1 - ((event.clientY - box.top) / box.height) * 2);
    const ray = new Raycaster();
    ray.setFromCamera(point, this.camera);
    const hit = ray.intersectObject(this.solid)[0];
    return hit ? this.mesh.faceOfTriangle(hit.faceIndex) : null;
  }

  setTheme(theme) {
    const style = STYLES[theme];
    this.body.color = new Color(style.body);
    this.edges.color = new Color(style.edge);
    this.lit.color = new Color(style.highlight);
    this.ghost.color = new Color(style.highlight);
    this.ambient.intensity = style.ambient;
    this.draw();
  }

  resize() {
    const { clientWidth: w, clientHeight: h } = this.canvas;
    if (!w || !h) return;
    this.renderer.setPixelRatio(devicePixelRatio);
    this.renderer.setSize(w, h, false);
    this.camera.aspect = w / h;
    this.camera.updateProjectionMatrix();
    this.draw();
  }

  draw() {
    if (this.pending) return;
    this.pending = requestAnimationFrame(() => { this.pending = null; this.render(); });
  }

  render() {
    if (this.mesh) {
      // As much depth precision as the part allows, wherever the camera is.
      const away = this.camera.position.distanceTo(this.center);
      this.camera.near = Math.max(away - this.radius * 1.1, this.radius * 0.002);
      this.camera.far = away + this.radius * 1.1;
      this.camera.updateProjectionMatrix();
    }
    this.renderer.render(this.scene, this.camera);
  }

  /** What the view shows, as a PNG with a transparent background. */
  snapshot() {
    this.render();
    return new Promise((resolve) => this.canvas.toBlob(resolve, 'image/png'));
  }
}

/** Draw a surface a touch further away, so lines and highlights on it don't flicker. */
const behind = (n) => ({ polygonOffset: true, polygonOffsetFactor: n, polygonOffsetUnits: n });

function parseMesh(buffer) {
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

  const known = (faces) => [...new Set(faces)].filter((id) => id >= 1 && id <= header.faces);

  return {
    positions, normals, indices, edgePoints, edgeSegments, bbox: header.bbox, units: header.units,

    /** Faces are numbered from 1, and their triangles are contiguous and in order. */
    faceOfTriangle(triangle) {
      let low = 0, high = header.faces - 1;
      while (low <= high) {
        const mid = (low + high) >> 1;
        if (triangle < ranges[mid * 2]) high = mid - 1;
        else if (triangle >= ranges[mid * 2] + ranges[mid * 2 + 1]) low = mid + 1;
        else return mid + 1;
      }
      return null;
    },

    trianglesOf(faces) {
      const parts = known(faces).map((id) => {
        const first = ranges[id * 2 - 2] * 3;
        return indices.subarray(first, first + ranges[id * 2 - 1] * 3);
      });
      const out = new Uint32Array(parts.reduce((n, p) => n + p.length, 0));
      let at = 0;
      for (const part of parts) { out.set(part, at); at += part.length; }
      return out;
    },

    /** Where some faces are, and which way they face on average: a length of 1 is one flat
        face, 0 is every way at once, like a bore. */
    region(faces) {
      const triangles = this.trianglesOf(faces);
      if (!triangles.length) return null;
      const low = new Vector3(Infinity, Infinity, Infinity), high = low.clone().negate();
      const facing = new Vector3();
      const [a, b, c] = [new Vector3(), new Vector3(), new Vector3()];
      let area = 0;
      for (let i = 0; i < triangles.length; i += 3) {
        [a, b, c].forEach((corner, k) => {
          corner.fromArray(positions, triangles[i + k] * 3);
          low.min(corner);
          high.max(corner);
        });
        const normal = b.sub(a).cross(c.sub(a));
        facing.add(normal);
        area += normal.length();
      }
      return {
        center: low.clone().add(high).multiplyScalar(0.5),
        radius: Math.max(low.distanceTo(high) / 2, 1e-3),
        facing: facing.divideScalar(area || 1),
      };
    },
  };
}
