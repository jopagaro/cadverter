// The 3D view: the part as the engine tessellated it (GET /mesh), each triangle tagged with its
// B-REP face, so a click selects a face and an answer can light one up. An assembly's components
// have their own colours, can be hidden, and can be pulled apart.

import { boxes, edgeOwners, explosion, vertexOwners } from './assembly.js';
import { concatenate, parseMesh } from './mesh.js';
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

/** Whether the user's system asks for less movement on screen. */
const still = () => matchMedia('(prefers-reduced-motion: reduce)').matches;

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
    this.painted = new MeshPhongMaterial({ side: DoubleSide, specular: 0x222222, shininess: 30, vertexColors: true, ...behind(1) });
    this.edges = new LineBasicMaterial({ transparent: true, opacity: 0.85 });
    this.lit = new MeshPhongMaterial({ side: DoubleSide, specular: 0x222222, shininess: 30 });
    // The same faces again, faintly, over everything: a highlight round the back still shows.
    this.ghost = new MeshBasicMaterial({ side: DoubleSide, transparent: true, opacity: 0.22, depthTest: false, depthWrite: false });
    this.apart = { value: 0 };                 // how far an assembly is pulled apart, 0 to 1
    for (const material of [this.painted, this.edges, this.lit, this.ghost]) movesApart(material, this.apart);

    this.controls = new OrbitControls(this.camera, canvas);
    this.controls.addEventListener('change', () => this.draw());
    new ResizeObserver(() => this.resize()).observe(canvas);

    let down = null;
    canvas.addEventListener('pointerdown', (e) => { down = [e.clientX, e.clientY]; this.motion = null; });
    canvas.addEventListener('pointerup', (e) => {
      if (down && e.button === 0 && Math.hypot(e.clientX - down[0], e.clientY - down[1]) < 4) onPick(this.faceAt(e));
      down = null;
    });
    canvas.addEventListener('keydown', (e) => {
      const [across, up] = { ArrowLeft: [-1, 0], ArrowRight: [1, 0], ArrowUp: [0, 1], ArrowDown: [0, -1] }[e.key] ?? [];
      const closer = { '+': 0.85, '=': 0.85, '-': 1 / 0.85 }[e.key];
      if (!this.mesh || e.ctrlKey || e.metaKey || e.altKey || !(closer || up !== undefined)) return;
      e.preventDefault();
      this.turn((across ?? 0) * 0.15, (up ?? 0) * 0.15, closer);
    });
    this.setTheme('light');
  }

  load(buffer) {
    const mesh = parseMesh(buffer);
    this.clear();
    this.mesh = mesh;

    this.corners = { position: new BufferAttribute(mesh.positions, 3), normal: new BufferAttribute(mesh.normals, 3) };
    this.ends = { position: new BufferAttribute(mesh.edgePoints, 3) };
    if (mesh.components.length) this.assemble();
    this.solid = this.piece(Mesh, this.corners, mesh.indices, mesh.components.length ? this.painted : this.body);
    this.lines = this.piece(LineSegments, this.ends, mesh.edgeSegments, this.edges);
    this.probe = new Mesh(geometry(this.corners, mesh.indices), this.body);      // to click on, never drawn
    this.measure();
    this.resize();
    this.look('Iso', false);
  }

  clear() {
    this.highlight([]);
    for (const node of this.part.children) node.geometry.dispose();
    this.part.clear();
    this.mesh = this.solid = this.motion = this.pulling = null;
    this.hidden = new Set();
    this.apart.value = 0;
    this.draw();
  }

  /** Something to draw: some of the corners (or the edges' ends), by their indices. */
  piece(Kind, attributes, indices, material) {
    const node = new Kind(geometry(attributes, indices), material);
    node.frustumCulled = false;                // pulled apart, it isn't where three.js thinks
    this.part.add(node);
    return node;
  }

  /** Light up the faces that are selected. */
  highlight(faces) {
    this.selected = faces;
    this.light(faces);
  }

  /** Light up others for a moment, and with none go back to what is selected. */
  pointAt(faces) { this.light(faces.length ? faces : this.selected); }

  light(faces) {
    for (const node of this.glowing ?? []) this.drop(node);
    this.glowing = [];
    this.glow = faces;
    if (this.mesh && faces.length) {
      // What is hidden shows faintly, where it would be.
      const shown = this.mesh.trianglesOf(faces.filter((face) => this.isShown(this.mesh.componentOf(face))));
      this.glowing = [this.piece(Mesh, this.corners, shown, this.lit),
        this.piece(Mesh, this.corners, this.mesh.trianglesOf(faces), this.ghost)];
      this.glowing[1].renderOrder = 2;
    }
    this.draw();
  }

  /** Take one piece away. The corners stay on the graphics card, for the others. */
  drop(node) {
    node.geometry.attributes = {};
    node.geometry.dispose();
    this.part.remove(node);
  }

  // ── Assemblies ─────────────────────────────────────────────────────────────

  /** Give every corner its component's colour and the way it goes when pulled apart. */
  assemble() {
    const { mesh } = this, { components } = mesh;
    this.owner = vertexOwners(mesh, components);
    this.edgeOwner = edgeOwners(mesh, this.owner);
    this.boxes = boxes(mesh, this.owner, components.length);
    this.moves = explosion(mesh, this.owner, this.boxes).map((move) => new Vector3(...move));
    const spread = (owners) => {
      const away = new Float32Array(owners.length * 3);
      owners.forEach((c, v) => this.moves[c].toArray(away, v * 3));
      return new BufferAttribute(away, 3);
    };
    this.corners.away = spread(this.owner);
    this.ends.away = spread(this.edgeOwner);
    this.corners.color = new BufferAttribute(new Uint16Array(this.owner.length * 3), 3, true);
    this.paint();
  }

  /** The components' colours. One without is the colour of any part. */
  paint() {
    if (!this.mesh?.components.length) return;
    const { array } = this.corners.color;
    const colors = this.mesh.components.map(({ color }) =>
      new Color(/^#[0-9a-f]{6}$/i.test(color) ? color : this.body.color).toArray().map((v) => Math.round(v * 65535)));
    this.owner.forEach((c, v) => array.set(colors[c], v * 3));
    this.corners.color.needsUpdate = true;
  }

  /** The faces of every copy of a part, by its name. */
  facesOf(name) {
    return (this.mesh?.components ?? []).filter((c) => c.name === name)
      .flatMap(({ first, count }) => Array.from({ length: count }, (_, n) => first + n + 1));
  }

  /** The name of the part a face belongs to, if this is an assembly. */
  partOf(face) { return this.mesh?.components[this.mesh.componentOf(face)]?.name; }

  isShown(c) { return !this.hidden.size || !this.hidden.has(this.mesh.components[c]?.name); }

  /** Show every part but these, by name. */
  hide(names) {
    if (!this.mesh?.components.length) return;
    this.hidden = new Set(names);
    const { indices, edgeSegments, components } = this.mesh;
    const shown = components.map((_, c) => this.isShown(c));
    this.drop(this.solid);
    this.drop(this.lines);
    this.solid = this.piece(Mesh, this.corners, this.hidden.size
      ? concatenate(components.filter((_, c) => shown[c]).map(({ from, to }) => indices.subarray(from, to))) : indices, this.painted);
    this.lines = this.piece(LineSegments, this.ends, this.hidden.size
      ? edgeSegments.filter((point) => shown[this.edgeOwner[point]]) : edgeSegments, this.edges);
    this.measure();
    this.light(this.glow);
  }

  /** Pull an assembly apart: 0 is together, 1 as far as it goes. It glides there, and the view
      draws back so everything stays in it. */
  explode(amount) {
    this.motion = null;
    this.target = amount;
    if (this.pulling || !this.mesh) return;
    let last = performance.now();
    const pulling = this.pulling = {};
    const step = (now) => {
      if (this.pulling !== pulling) return;
      const left = this.target - this.apart.value;
      const there = still() || Math.abs(left) < 0.001;
      const { center, radius } = this;
      this.apart.value = there ? this.target : this.apart.value + left * (1 - Math.exp(-(now - last) / 70));
      last = now;
      this.measure();
      if (!this.motion) {                      // unless the view is on its way somewhere else
        for (const place of [this.camera.position, this.controls.target]) {
          place.sub(center).multiplyScalar(this.radius / radius).add(this.center);
        }
      }
      this.controls.update();
      this.draw();
      if (there) this.pulling = null; else requestAnimationFrame(step);
    };
    step(last);
  }

  /** How far a component has moved from its place. */
  moved(c) { return (this.moves && c >= 0 ? this.moves[c].clone() : new Vector3()).multiplyScalar(this.apart.value); }

  /** Where what is shown is, and how far it reaches. */
  measure() {
    const low = new Vector3(Infinity, Infinity, Infinity), high = low.clone().negate();
    this.mesh.components.forEach((_, c) => {
      if (!this.isShown(c)) return;
      const move = this.moved(c);
      low.min(new Vector3(...this.boxes[c].low).add(move));
      high.max(new Vector3(...this.boxes[c].high).add(move));
    });
    if (low.x > high.x) {                      // a part, or an assembly with everything hidden
      low.fromArray(this.mesh.bbox);
      high.fromArray(this.mesh.bbox, 3);
    }
    this.center = low.clone().add(high).multiplyScalar(0.5);
    this.radius = Math.max(low.distanceTo(high) / 2, 1e-3);
  }

  // ── The camera ─────────────────────────────────────────────────────────────

  /** Frame the whole part from a standard direction. */
  look(preset, animated = true) {
    if (this.mesh) this.moveTo(this.center, this.radius, new Vector3(...PRESETS[preset]), animated);
  }

  /** Frame what is shown, from where the user looks now. */
  frame() {
    if (this.mesh) this.moveTo(this.center, this.radius, this.camera.position.clone().sub(this.controls.target), true);
  }

  /** Go round the part by two angles, and closer to it or further away. */
  turn(across, up, closer = 1) {
    this.motion = null;
    const from = this.camera.position.clone().sub(this.controls.target);
    const distance = Math.min(Math.max(from.length() * closer, this.radius * 0.05), this.radius * 60);
    const around = Math.atan2(from.y, from.x) + across;
    const height = Math.min(Math.max(Math.asin(from.z / from.length()) + up, TILT - Math.PI / 2), Math.PI / 2 - TILT);
    this.camera.position.set(Math.cos(around) * Math.cos(height), Math.sin(around) * Math.cos(height), Math.sin(height))
      .multiplyScalar(distance).add(this.controls.target);
    this.controls.update();
    this.draw();
  }

  /** Turn to some faces: keep the user's angle unless the faces turn away from it, and come
      close enough to see them without losing the part. */
  lookAtFaces(faces) {
    const region = this.mesh?.region(faces, (c) => this.moved(c));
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
    const jump = !animated || still();
    const began = performance.now();
    const motion = this.motion = {};       // a newer move, or the user's hand, takes over
    const step = (now) => {
      if (this.motion !== motion) return;
      const t = jump ? 1 : Math.min(1, (now - began) / 400);
      const eased = t * t * (3 - 2 * t);
      // Swing round the target rather than cut through the part.
      const a = from.position.clone().sub(from.target), b = position.clone().sub(target);
      const length = a.length() + (b.length() - a.length()) * eased;
      this.controls.target.lerpVectors(from.target, target, eased);
      this.camera.position.copy(a.normalize().lerp(b.normalize(), eased).normalize().multiplyScalar(length)).add(this.controls.target);
      if (t === 1) this.camera.position.copy(position);
      this.controls.update();
      this.draw();
      if (t < 1) requestAnimationFrame(step); else this.motion = null;
    };
    if (jump) step(began); else requestAnimationFrame(step);
  }

  faceAt(event) {
    if (!this.solid) return null;
    const box = this.canvas.getBoundingClientRect();
    const point = new Vector2(((event.clientX - box.left) / box.width) * 2 - 1, 1 - ((event.clientY - box.top) / box.height) * 2);
    const ray = new Raycaster();
    ray.setFromCamera(point, this.camera);
    if (!this.mesh.components.length) return this.faceHit(ray.intersectObject(this.solid));
    // Each component where it is now, as the graphics card does it: the mesh has them together.
    const { probe } = this, hits = [];
    this.mesh.components.forEach(({ from, to }, c) => {
      if (!this.isShown(c)) return;
      const { middle, size } = this.boxes[c];
      probe.geometry.setDrawRange(from, to - from);
      probe.geometry.boundingSphere = { center: new Vector3(...middle), radius: Math.hypot(...size) / 2 };
      probe.matrixWorld.setPosition(this.moved(c));
      probe.raycast(ray, hits);
    });
    return this.faceHit(hits.sort((a, b) => a.distance - b.distance));
  }

  faceHit([hit]) { return hit ? this.mesh.faceOfTriangle(hit.faceIndex) : null; }

  setTheme(theme) {
    const style = STYLES[theme];
    this.body.color = new Color(style.body);
    this.edges.color = new Color(style.edge);
    this.lit.color = new Color(style.highlight);
    this.ghost.color = new Color(style.highlight);
    this.ambient.intensity = style.ambient;
    this.paint();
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

function geometry(attributes, indices) {
  const result = new BufferGeometry();
  for (const [name, attribute] of Object.entries(attributes)) result.setAttribute(name, attribute);
  result.setIndex(new BufferAttribute(indices, 1));
  return result;
}

/** Draw a surface a touch further away, so lines and highlights on it don't flicker. */
const behind = (n) => ({ polygonOffset: true, polygonOffsetFactor: n, polygonOffsetUnits: n });

/** Let a material's corners move: each the way its "away" says, all as far as *apart* says. Done
    by the graphics card, so a machine of millions of triangles comes apart as smoothly as a hinge. */
function movesApart(material, apart) {
  material.onBeforeCompile = (shader) => {
    shader.uniforms.apart = apart;
    shader.vertexShader = `attribute vec3 away;\nuniform float apart;\n${shader.vertexShader
      .replace('#include <begin_vertex>', '#include <begin_vertex>\ntransformed += away * apart;')}`;
  };
}
