// The 2D view: a drawing as the engine flattened it (GET /drawing, format in draw.py), in
// drawing units with Y up. Drag to pan, scroll to zoom, double-click to fit; or the arrows, + and -
// and 0.

export class DrawingView {
  constructor(canvas) {
    this.canvas = canvas;
    this.drawing = null;
    new ResizeObserver(() => { if (this.moved) this.draw(); else this.fit(); }).observe(canvas);

    let last = null;
    canvas.addEventListener('pointerdown', (e) => { last = [e.clientX, e.clientY]; canvas.setPointerCapture(e.pointerId); });
    canvas.addEventListener('pointermove', (e) => {
      if (!last || !this.drawing) return;
      this.x -= (e.clientX - last[0]) / this.scale;
      this.y += (e.clientY - last[1]) / this.scale;
      last = [e.clientX, e.clientY];
      this.moved = true;
      this.draw();
    });
    canvas.addEventListener('pointerup', () => { last = null; });
    canvas.addEventListener('dblclick', () => this.fit());
    canvas.addEventListener('wheel', (e) => {
      e.preventDefault();
      const pixels = e.deltaY * (e.deltaMode ? 30 : 1);
      this.zoom(Math.exp(-pixels * 0.0015), e.offsetX - canvas.clientWidth / 2, canvas.clientHeight / 2 - e.offsetY);
    }, { passive: false });
    canvas.addEventListener('keydown', (e) => {
      if (!this.drawing || e.ctrlKey || e.metaKey || e.altKey) return;
      const [right, up] = { ArrowLeft: [-1, 0], ArrowRight: [1, 0], ArrowUp: [0, 1], ArrowDown: [0, -1] }[e.key] ?? [];
      const closer = { '+': 1.25, '=': 1.25, '-': 0.8 }[e.key];
      if (right !== undefined) {
        this.x += (right * 60) / this.scale;
        this.y += (up * 60) / this.scale;
        this.zoom(1);
      } else if (closer) this.zoom(closer);
      else if (e.key === '0') this.fit();
      else return;
      e.preventDefault();
    });
  }

  /** Come closer, keeping the point *dx*, *dy* from the middle of the view where it is. */
  zoom(by, dx = 0, dy = 0) {
    if (!this.drawing) return;
    const scale = Math.min(Math.max(this.scale * by, this.fitted / 20), this.fitted * 2000);
    this.x += dx / this.scale - dx / scale;
    this.y += dy / this.scale - dy / scale;
    this.scale = scale;
    this.moved = true;
    this.draw();
  }

  load(drawing) {
    const path = (points, closed) => {
      const p = new Path2D();
      p.moveTo(points[0], points[1]);
      for (let i = 2; i < points.length; i += 2) p.lineTo(points[i], points[i + 1]);
      if (closed) p.closePath();
      return p;
    };
    const join = (lists, closed) => {
      const all = new Path2D();
      for (const points of lists) all.addPath(path(points, closed));
      return all;
    };
    this.bounds = drawing.bounds;
    this.sheet = drawing.sheet?.box;
    this.millimetre = drawing.sheet && (this.sheet[2] - this.sheet[0]) / drawing.sheet.mm;
    this.drawing = {
      strokes: drawing.strokes.map((s) => ({ color: s.c, width: s.w, path: join(s.p, false) })),
      fills: drawing.fills.map((f) => ({ color: f.c, path: join(f.p, true) })),
    };
    this.fit();
  }

  clear() { this.drawing = null; this.draw(); }

  fit() {
    const { clientWidth: w, clientHeight: h } = this.canvas;
    if (!this.drawing || !w || !h) return;
    const [x0, y0, x1, y1] = this.bounds;
    this.x = (x0 + x1) / 2;
    this.y = (y0 + y1) / 2;
    // Clear of the buttons above and the hint below.
    this.scale = this.fitted = Math.min((w - 80) / Math.max(x1 - x0, 1e-9), (h - 88) / Math.max(y1 - y0, 1e-9));
    this.moved = false;
    this.draw();
  }

  draw() {
    if (this.pending) return;
    this.pending = requestAnimationFrame(() => { this.pending = null; this.render(); });
  }

  render() {
    const { canvas } = this;
    const ratio = devicePixelRatio, w = canvas.clientWidth, h = canvas.clientHeight;
    if (!w || !h) return;
    canvas.width = Math.round(w * ratio);
    canvas.height = Math.round(h * ratio);
    if (!this.drawing) return;
    // A sheet is white paper in either theme.
    const dark = !this.sheet && document.documentElement.dataset.theme === 'dark';
    const foreground = this.sheet ? '#111' : getComputedStyle(canvas).color;
    const g = canvas.getContext('2d');
    const s = this.scale * ratio;
    g.setTransform(s, 0, 0, -s, canvas.width / 2 - this.x * s, canvas.height / 2 + this.y * s);
    g.lineCap = g.lineJoin = 'round';
    if (this.sheet) {
      const [x0, y0, x1, y1] = this.sheet;
      g.save();
      g.shadowColor = 'rgb(0 0 0 / 0.3)';
      g.shadowBlur = 18 * ratio;
      g.shadowOffsetY = 4 * ratio;
      g.fillStyle = '#fff';
      g.fillRect(x0, y0, x1 - x0, y1 - y0);
      g.restore();
    }
    for (const fill of this.drawing.fills) {
      g.fillStyle = shown(fill.color, dark, foreground);
      g.fill(fill.path, 'evenodd');
    }
    for (const stroke of this.drawing.strokes) {
      g.strokeStyle = shown(stroke.color, dark, foreground);
      // Pen widths are in millimetres. On a sheet they are drawn to scale, as they print; without
      // one, as widths on screen that stay the same however far it's zoomed.
      g.lineWidth = this.sheet ? Math.max(stroke.width * this.millimetre, 0.5 / this.scale)
        : Math.min(Math.max(stroke.width * 4, 0.8), 3) / this.scale;
      g.stroke(stroke.path);
    }
  }
}

/** AutoCAD's colour 7, white on a screen and black on paper, is the text colour; colours too
    close to the background (yellow on white, blue on black) are pulled away from it. */
function shown(hex, dark, foreground) {
  if (hex === '#ffffff') return foreground;
  let rgb = [1, 3, 5].map((i) => parseInt(hex.slice(i, i + 2), 16));
  const luminance = (0.299 * rgb[0] + 0.587 * rgb[1] + 0.114 * rgb[2]) / 255;
  if (!dark && luminance > 0.6) rgb = rgb.map((c) => (c * 0.6) / luminance);
  else if (dark && luminance < 0.3) rgb = rgb.map((c) => c + (255 - c) * 0.45);
  return `rgb(${rgb.map(Math.round).join(' ')})`;
}
