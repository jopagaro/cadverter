// The desktop client: opens CAD files, designs parts, assemblies and drawings, and answers
// questions about them. One session at a time, as in the Mac app.

import * as engine from './engine.js';
import * as shell from './shell.js';
import { DrawingView } from './drawing.js';
import { el, renderMarkdown } from './markdown.js';
import { PartsList, describe } from './parts.js';
import { renderOpenUI } from './openui.js';
import { PartViewer, PRESETS } from './viewer.js';

const $ = (id) => document.getElementById(id);

const PROVIDERS = {
  openai: { name: 'OpenAI', placeholder: 'sk-…', hint: 'Get a key at platform.openai.com, under API keys.' },
  anthropic: { name: 'Claude', placeholder: 'sk-ant-…', hint: 'Get a key at console.anthropic.com, under API keys.' },
};
const FILE_TYPES = ['step', 'stp', 'iges', 'igs', 'brep', 'stl', 'obj', 'dxf'];

const QUESTIONS = [
  'What are the hole diameters?', 'What is the overall bounding box?', 'List all detected features',
  'Is this part machinable from one side?', 'What is the thinnest wall?',
];
const ASSEMBLY_QUESTIONS = [
  'What does this assembly do?', 'List the parts and how many of each', 'What is the overall bounding box?',
  'Which screws and bearings does it use?', 'What would it weigh in aluminium?',
];
const DRAWING_QUESTIONS = [
  'What does this drawing show?', 'What is the overall size?', 'List the dimensions',
  'What are the hole diameters?', 'What does the text say?',
];
// An idea that only some engines can carry out says what it needs, as GET /config names it.
const DESIGNS = {
  part: {
    intro: 'Describe a part, or an assembly of several: what it is for, its size, holes and threads. It will be built as a solid you can save as STEP.',
    prompt: 'Describe the part or assembly…',
    ideas: [
      'An 80 × 50 × 6 mm mounting plate with four M5 clearance holes and rounded corners',
      'An M16 bolt, 50 mm long, with a real thread to 3D print',
      'A computer mouse shell, 120 × 65 × 38 mm, shaped to the palm',
      { needs: 'assemblies', idea: 'A hinge, 90 mm long: two leaves, its pin and six M4 screws' },
      'A flange: 100 mm across, 30 mm bore, six M6 bolt holes',
    ],
  },
  drawing: {
    intro: 'Describe what to draw: a part with dimensions, a floor plan, or all the plans for a house. It will be drawn to scale, to save as a PDF, or as a DXF for AutoCAD or any CAD program.',
    prompt: 'Describe the drawing or set of plans…',
    ideas: [
      { needs: 'drawing_sets', idea: 'A full set of plans for a three-bedroom house of 120 m²: floor plans, elevations, a section, roof plan and schedules' },
      'A 120 × 80 mm gasket with four M6 holes and a 40 mm centre hole, dimensioned',
      'A 4 × 3 m bedroom floor plan with a door, a window and room labels',
      'A flange drawing on an A3 sheet with a title block',
      'A site plan: a 20 × 30 m plot with a 10 × 12 m house set 5 m back from the road',
    ],
  },
};
const TOOLS = {
  build_part: 'Building the part', build_assembly: 'Putting the parts together',
  make_drawing: 'Drawing', make_drawing_set: 'Drawing the sheets', get_feature: 'Reading a feature',
  get_face: 'Reading a face', get_edge: 'Reading an edge', measure_distance: 'Measuring a distance',
  get_neighbors: 'Looking at the faces around it', search_faces: 'Searching the faces',
  get_component: 'Looking up a component', compute_mass: 'Working out the mass',
  show_in_viewer: 'Showing it in the 3D view',
};

const state = {
  config: null,
  keys: { openai: '', anthropic: '' },
  session: null,        // what /convert or /design answered, updated by every build
  sheet: 0,             // which sheet of a set of drawings is on screen
  history: [],          // the conversation as the engine wants it
  stream: null,         // the AbortController of the answer being written
  unsent: null,         // a message waiting for an API key
};

// ── Settings kept on this computer ───────────────────────────────────────────

const recall = (name, fallback) => localStorage.getItem(`cadvert_${name}`) ?? fallback;
const remember = (name, value) => localStorage.setItem(`cadvert_${name}`, value);

const provider = () => recall('provider', state.keys.anthropic && !state.keys.openai ? 'anthropic' : 'openai');
const model = (of = provider()) => recall(`model_${of}`, state.config?.providers[of].default_model ?? '');

// ── Views ────────────────────────────────────────────────────────────────────

let viewer3d = null, viewerProblem = null;
try {
  viewer3d = new PartViewer($('canvas3d'), { onPick: pickFace });
} catch {
  viewerProblem = 'The 3D view needs WebGL, which isn’t available on this computer. Everything else still works.';
}
const viewer2d = new DrawingView($('canvas2d'));
const partsList = new PartsList(viewer3d, { onChoose: showChosen });

const hasPart = (s = state.session) => Boolean(s) && (!s.design || s.version > 0);
const stem = (s = state.session) => s.filename.replace(/\.[^.]+$/, '');
const can = (feature) => Boolean(state.config?.[feature]);

/** What is open, in a word. */
function kindOf(s) {
  if (s.drawing) return s.sheets ? 'set of drawings' : 'drawing';
  return s.assembly ? 'assembly' : 'part';
}

async function showPart() {
  const s = state.session, drawing = Boolean(s.drawing);
  $('view').hidden = $('divider').hidden = false;
  $('canvas3d').hidden = drawing || !viewer3d;
  $('canvas2d').hidden = !drawing;
  $('presets').hidden = drawing || !viewer3d;
  $('fitButton').hidden = !drawing;
  $('explodeBox').hidden = true;
  $('explode').value = 0;
  $('canvas3d').setAttribute('aria-label', `3D view of the ${kindOf(s)}`);
  listSheets(s);
  $('viewHint').textContent = drawing ? 'Drag to pan · Scroll to zoom · Double-click to fit'
    : viewer3d ? 'Drag to turn · Right-drag to pan · Scroll to zoom · Click a face' : '';
  $('viewSize').textContent = '';
  viewMessage(drawing ? '' : viewerProblem);
  clearSelection();
  if (drawing) { showSheet(state.sheet); return; }
  if (!viewer3d) return;

  try {
    const mesh = await engine.mesh(s.session_id);
    // A design rebuilt while this was loading has a newer one on its way.
    if (state.session !== s) return;
    viewer3d.load(mesh);
    const { bbox: [x0, y0, z0, x1, y1, z1], units, components } = viewer3d.mesh;
    $('viewSize').textContent = `${[x1 - x0, y1 - y0, z1 - z0].map(short).join(' × ')} ${units}`;
    $('explodeBox').hidden = components.length < 2;
    partsList.ready();
  } catch (error) {
    if (state.session === s) viewMessage(`Couldn’t show this: ${error.message}`);
  }
}

// ── Drawings, one or a set of them on numbered sheets ────────────────────────

let drawn = { key: '', sheets: new Map() };       // what GET /drawing answered, for one version

/** One sheet, asked for once for each version of the design. */
function sheetOf(s, n) {
  const key = `${s.session_id} ${s.version ?? 0}`;
  if (drawn.key !== key) drawn = { key, sheets: new Map() };
  const { sheets } = drawn;
  if (!sheets.has(n)) {
    sheets.set(n, engine.drawing(s.session_id, n));
    sheets.get(n).catch(() => sheets.delete(n));
  }
  return sheets.get(n);
}

const sheetName = ({ number, title }) => [number, title].filter(Boolean).join(' ');

function listSheets(s) {
  $('sheetBox').hidden = !s.sheets;
  $('sheetList').replaceChildren(...(s.sheets ?? []).map((sheet, n) =>
    Object.assign(el('option', sheetName(sheet) || `Sheet ${n + 1}`), { value: n })));
}

async function showSheet(n) {
  const s = state.session, { sheets, summary } = s;
  state.sheet = n;
  if (sheets) {
    $('sheetList').value = n;
    $('sheetPrevious').disabled = n === 0;
    $('sheetNext').disabled = n >= sheets.length - 1;
    if (document.activeElement.disabled) $('sheetList').focus();      // the first or last sheet: keep the keys working
  }
  $('canvas2d').setAttribute('aria-label', sheets ? `Sheet ${n + 1} of ${sheets.length}: ${sheetName(sheets[n])}` : '2D view of the drawing');
  try {
    const shown = await sheetOf(s, n);
    if (state.session !== s || state.sheet !== n) return;
    viewMessage('');
    viewer2d.load(shown);
    const [x0, y0, x1, y1] = shown.bounds;
    // A sheet's own size, at full scale, would mean nothing.
    const { size, scale } = sheets ? sheets[n] : { size: summary.scale && summary.sheet, scale: summary.scale };
    const paper = size && [size.replaceAll('_', ' '), scale].filter(Boolean).join(/^\d/.test(scale) ? ' at ' : ', ');
    $('viewSize').textContent = [sheets && `Sheet ${n + 1} of ${sheets.length}`,
      paper || `${[x1 - x0, y1 - y0].map(short).join(' × ')} ${shown.units}`].filter(Boolean).join(' · ');
  } catch (error) {
    if (state.session !== s || state.sheet !== n) return;
    viewer2d.clear();
    $('viewSize').textContent = '';
    viewMessage(`Couldn’t show this: ${error.message}`);
  }
}

function turnSheet(by) {
  const n = state.sheet + by;
  if (state.session?.sheets?.[n] && hasPart()) showSheet(n);
}

/** Where the sheet on screen is after the set is drawn again: the one with the same number. */
function sameSheet(before, after) {
  if (!before.sheets || !after.sheets) return 0;
  const n = after.sheets.findIndex(({ number }) => number && number === before.sheets[state.sheet]?.number);
  return n >= 0 ? n : Math.min(state.sheet, after.sheets.length - 1);
}

const short = (n) => String(Number(n >= 100 ? n.toFixed(1) : n.toPrecision(4)));

function viewMessage(text) {
  $('viewMessage').textContent = text || '';
  $('viewMessage').hidden = !text;
}

function hidePart() {
  $('view').hidden = $('divider').hidden = true;
  viewer3d?.clear();
  viewer2d.clear();
  clearSelection();
}

let picked = null;

async function pickFace(id) {
  const s = state.session;
  if (!id || !s || s.is_mesh) { clearSelection(); return; }
  picked = id;
  viewer3d.highlight([id]);
  const info = await engine.face(s.session_id, id).catch(() => null);
  if (picked !== id || state.session !== s || !info) return;
  viewer3d.highlight(info.feature_faces ?? [id]);
  const face = info.feature ? `${info.feature} · ${info.id}` : `Face ${info.id}`;
  const detail = info.feature_detail || `${info.kind} ${info.detail ?? ''}`.trim();
  const component = info.component || viewer3d.partOf(id);
  partsList.choose(component ?? null);
  showSelection(component || face, component ? `${face} · ${detail}` : detail, () => {
    const subject = info.feature ? `${info.feature} (${info.id})` : `face ${info.id}`;
    write(`Tell me about ${subject}${component ? ` in ${component}` : ''}.`);
  });
}

/** A part chosen in the list, or null: light up every copy of it. */
function showChosen(part) {
  if (!part) { clearSelection(); return; }
  picked = null;
  viewer3d?.highlight(viewer3d.facesOf(part.name));
  showSelection(part.name, describe(part) || 'One of it', () => write(`Tell me about the ${part.name}.`));
}

/** Put words in the message box, to finish or send. */
function write(text) {
  $('input').value = text;
  resizeInput();
  $('input').focus();
}

function showAnswer(highlight) {
  picked = null;
  partsList.choose(null);
  if (viewer3d) partsList.reveal(highlight.faces);
  viewer3d?.highlight(highlight.faces);
  viewer3d?.lookAtFaces(highlight.faces);
  showSelection(highlight.label || 'From the answer', 'Shown by the answer');
}

function showSelection(title, detail, ask) {
  $('selectionTitle').textContent = title;
  $('selectionDetail').textContent = detail;
  $('selectionAsk').hidden = !ask;
  $('selectionAsk').onclick = ask;
  $('selection').hidden = false;
}

function clearSelection() {
  picked = null;
  partsList.choose(null);
  viewer3d?.highlight([]);
  $('selection').hidden = true;
}

// ── The part's card ──────────────────────────────────────────────────────────

function renderCard() {
  const s = state.session;
  $('partCard').hidden = !hasPart();
  if (!hasPart()) return;
  const { summary } = s;
  const rows = [['File', s.filename], ['Format', s.format], ['Units', s.units]];
  if (s.drawing) {
    rows.push(['Sheets', s.sheets?.length], ['Entities', summary.entities], ['Layers', summary.layers]);
    if (!s.sheets) rows.push(['Sheet', summary.sheet?.replaceAll('_', ' ')], ['Scale', summary.scale]);
  } else if (s.is_mesh) {
    rows.push(['Triangles', summary.triangles ? summary.triangles.toLocaleString() : null], ['Analysis', 'shape and size only']);
  } else {
    rows.push(['Schema', summary.schema], ['Faces', summary.faces], ['Edges', summary.edges],
      ['Bodies', summary.bodies], ['Parts', s.components ? null : summary.parts], ['GD&T', summary.gdt_count]);
  }
  fill($('partRows'), rows);
  $('partCardTitle').textContent = readable(kindOf(s));
  partsList.show(s.components ?? []);

  const features = Object.entries(summary.features || {}).sort((a, b) => b[1] - a[1]);
  $('featureBlock').hidden = !features.length;
  $('featureTitle').textContent = s.drawing ? 'Contents' : 'Detected features';
  fill($('featureRows'), features.map(([name, count]) => [readable(name), count]));
}

function fill(list, rows) {
  list.replaceChildren(...rows.filter(([, value]) => value !== undefined && value !== null && value !== '')
    .map(([name, value]) => {
      const dd = el('dd', String(value));
      dd.title = value;
      return el('div', el('dt', name), dd);
    }));
}

const count = (n, one, many) => `${(n ?? 0).toLocaleString()} ${n === 1 ? one : many}`;

const readable = (name) => {
  const words = name.toLowerCase().replaceAll('_', ' ');
  return words[0].toUpperCase() + words.slice(1);
};

// ── Sessions ─────────────────────────────────────────────────────────────────

function startSession(session) {
  state.session = session;
  state.sheet = 0;
  state.history = [];
  $('chat').replaceChildren();
  renderCard();
  setComposer();
}

function endSession() {
  state.stream?.abort();
  if (state.session) engine.forget(state.session.session_id);
  state.unsent = null;
  hidePart();
  startSession(null);
  renderEmpty();
}

async function openFile(file) {
  const type = file.name.split('.').pop().toLowerCase();
  if (!FILE_TYPES.includes(type)) {
    toast(`CADVERT can’t open .${type} files. It opens ${FILE_TYPES.join(', ')}.`);
    return;
  }
  if (!$('busy').hidden) return;
  endSession();
  const began = Date.now();
  const tick = () => {
    const seconds = Math.round((Date.now() - began) / 1000);
    $('busyStage').textContent = `${seconds < 5 ? 'Reading the geometry' : seconds < 40 ? 'Finding features'
      : 'Still working. A large assembly can take a few minutes'} · ${seconds} s`;
  };
  $('busyTitle').textContent = `Opening ${file.name}`;
  $('busy').hidden = false;
  tick();
  const ticker = setInterval(tick, 1000);
  try {
    startSession(await engine.convert(file));
    const { summary: s, drawing, assembly, is_mesh: mesh } = state.session;
    note(file.name, mesh ? ' is a mesh. Ask about its shape and size.'
      : drawing ? ` is open: ${count(s.entities, 'entity', 'entities')}, ${count(s.layers, 'layer', 'layers')}.`
        : ` is open: ${assembly ? `an assembly of ${count(s.components, 'part', 'parts')}, ` : ''}${s.faces ?? 0} faces, ${s.edges ?? 0} edges.`);
    chips(drawing ? DRAWING_QUESTIONS : assembly ? ASSEMBLY_QUESTIONS : QUESTIONS);
    showPart();
    $('input').focus();
  } catch (error) {
    // 422 carries the CAD kernel's own words for a file it can't read, or a timeout. What it
    // says about a drawing is written for people.
    const unreadable = error.code === 422 && type !== 'dxf' && !error.message.includes('timed out');
    toast(unreadable ? `Couldn’t read ${file.name}. It may be damaged, or not really a .${type} file.` : error.message);
  } finally {
    clearInterval(ticker);
    $('busy').hidden = true;
  }
}

async function startDesign(kind) {
  if (!$('busy').hidden) return;
  endSession();
  try {
    startSession(await engine.design(kind));
    note(kind === 'drawing' ? 'New drawing.' : 'New part.', ` ${DESIGNS[kind].intro}`);
    chips(DESIGNS[kind].ideas.filter((idea) => !idea.needs || can(idea.needs)).map((idea) => idea.idea ?? idea));
    $('input').focus();
  } catch (error) {
    toast(error.message);
  }
}

// ── Conversation ─────────────────────────────────────────────────────────────

function renderEmpty() {
  const box = el('div', el('strong', 'Open a CAD file, or design something new'),
    'Then ask anything about it: dimensions, features, manufacturability, tolerances.');
  box.className = 'empty';
  $('chat').replaceChildren(box);
}

function note(strong, text) {
  const line = el('div', el('strong', strong), text);
  line.className = 'note';
  $('chat').append(line);
}

function chips(questions) {
  const box = el('div', ...questions.map((question) => {
    const chip = el('button', question);
    chip.onclick = () => send(question);
    return chip;
  }));
  box.className = 'chips';
  box.id = 'chips';
  $('chat').append(box);
}

function bubble(role, ...content) {
  const node = el('div', ...content);
  node.className = `message ${role}`;
  $('chat').append(node);
  node.scrollIntoView({ block: 'end' });
  return node;
}

/** What the cards and buttons in an answer do (openui.js). */
const ANSWER_ACTIONS = {
  canShow: () => Boolean(viewer3d) && hasPart() && !state.session.drawing && !state.session.is_mesh,
  async show(targets, label) {
    const s = state.session;
    try {
      const { _highlight: shown } = await engine.tool(s.session_id, 'show_in_viewer', { targets });
      if (state.session !== s) return;
      if (!shown?.faces?.length) toast('Couldn’t find that on the part.');
      else showAnswer({ faces: shown.faces, label: label || shown.label });
    } catch (error) {
      toast(`Couldn’t show it: ${error.message ?? error}`);
    }
  },
  ask: (text) => send(text),
  edit(text) {
    $('input').value = text;
    resizeInput();
    $('input').focus();
    $('input').setSelectionRange(text.length, text.length);
  },
};
const ANSWER_BLOCKS = { 'openui-lang': (text, closed) => renderOpenUI(text, closed, ANSWER_ACTIONS) };

/**
 * A reply as it streams in. Models write "Let me check the bores…", call a tool, write again,
 * then answer: text before a tool call is working, and the answer is what comes after the
 * last one.
 */
class Reply {
  constructor() {
    this.answer = '';
    this.steps = [];
    this.activity = 'Thinking';
    this.node = bubble('assistant');
    this.draw();
  }

  text(chunk) {
    this.answer += chunk;
    this.activity = null;
    this.queue();
  }

  tool(name) {
    this.activity = TOOLS[name] || `Using ${name}`;
    if (name === 'show_in_viewer') {           // the text around this one is all answer
      if (this.answer && !this.answer.endsWith('\n')) this.answer += '\n\n';
    } else if (this.answer.trim()) {
      this.steps.push({ note: this.answer.trim() });
      this.answer = '';
    }
    this.steps.push({ tool: this.activity });
    this.queue();
  }

  /** The whole reply is here. If the model's last act was a lookup, what it wrote before that
      was the answer. Returns the answer. */
  finish() {
    this.activity = null;
    if (!this.answer.trim()) {
      const last = this.steps.findLastIndex((step) => step.note);
      if (last >= 0) [{ note: this.answer }] = this.steps.splice(last, 1);
    }
    this.draw();
    return this.answer.trim();
  }

  queue() {
    this.queued ??= requestAnimationFrame(() => this.draw());
  }

  draw() {
    cancelAnimationFrame(this.queued);
    this.queued = null;
    const chat = $('chat');
    const following = chat.scrollHeight - chat.scrollTop - chat.clientHeight < 60;
    const parts = [renderMarkdown(this.answer, ANSWER_BLOCKS)];
    if (this.activity) {
      const spinner = el('span');
      spinner.className = 'spinner';
      const line = el('div', spinner, `${this.activity}…`);
      line.className = 'activity';
      parts.push(line);
    } else if (this.steps.length) {
      const working = el('details', el('summary', 'Show working'),
        el('ul', ...this.steps.map((step) => el('li', step.note || step.tool))));
      working.className = 'working';
      parts.push(working);
    }
    if (this.highlight && !this.activity) {
      const again = el('button', 'Show in the 3D view');
      again.className = 'link';
      again.onclick = () => showAnswer(this.highlight);
      parts.push(again);
    }
    this.node.replaceChildren(...parts);
    if (following) chat.scrollTop = chat.scrollHeight;
  }
}

async function send(text) {
  text = text.trim();
  if (!text || !state.session || state.stream) return;
  const using = provider();
  if (!state.keys[using]) {
    state.unsent = text;
    openSettings(`Add your ${PROVIDERS[using].name} API key to ${state.session.design ? 'start designing' : 'ask questions'}. It stays on this computer, and you pay ${PROVIDERS[using].name} for what you use.`);
    return;
  }

  $('chips')?.remove();
  $('input').value = '';
  resizeInput();
  const session = state.session;
  const asked = bubble('user', text);
  const reply = new Reply();
  // The engine takes the last 30 messages, and the first must be the user's.
  const messages = [...state.history, { role: 'user', content: text }].slice(-29);
  const stream = state.stream = new AbortController();
  setComposer();

  try {
    for await (const event of engine.chat(session.session_id, messages,
      { provider: using, model: model(using), key: state.keys[using],
        ui: recall('openui', '') ? 'openui' : '', signal: stream.signal,
        sheet: session.sheets ? state.sheet : undefined })) {
      if (event.content) reply.text(event.content);
      if (event.tool_call) reply.tool(event.tool_call);
      if (event.highlight) { reply.highlight = event.highlight; showAnswer(event.highlight); }
      if (event.part) {
        state.sheet = sameSheet(state.session, event.part);
        state.session = event.part;
        renderCard();
        showPart();
      }
    }
  } catch (error) {
    if (error.name !== 'AbortError') {
      reply.node.remove();
      if (state.stream !== stream) return;
      bubble('assistant error', error.message);
      asked.title = 'Not answered';
      $('input').value ||= text;
      resizeInput();
      return;
    }
  } finally {
    if (state.stream === stream) state.stream = null;
    setComposer();
  }
  if (!reply.node.isConnected) return;             // another session was started meanwhile
  const answer = reply.finish();
  if (answer) state.history.push({ role: 'user', content: text }, { role: 'assistant', content: answer });
  else if (stream.signal.aborted) reply.node.remove();
  else reply.node.replaceChildren('No answer came back. Try asking again.');
}

function setComposer() {
  const s = state.session, streaming = Boolean(state.stream);
  $('input').disabled = !s;
  $('input').placeholder = !s ? 'Open a file or start a design first'
    : !s.design ? `Ask about this ${kindOf(s)}…`
      : s.version > 0 ? 'Ask for a change…' : DESIGNS[s.drawing ? 'drawing' : 'part'].prompt;
  $('send').textContent = streaming ? 'Stop' : 'Send';
  $('send').disabled = !s;
}

function resizeInput() {
  const input = $('input');
  input.style.height = 'auto';
  input.style.height = `${input.scrollHeight + 2}px`;
}

// ── Export ───────────────────────────────────────────────────────────────────

/** What can be saved, as [the engine's name for it, what the menu says, the file's name]. */
function exportsFor(s) {
  const name = stem(s);
  if (s.sheets) {
    const sheet = sheetName(s.sheets[state.sheet]) || `${name} ${state.sheet + 1}`;
    return [['pdf', 'PDF, all sheets', `${name}.pdf`], ['zip', 'DXF files, one per sheet (.zip)', `${name}.zip`],
      ['dxf', 'This sheet as DXF', `${sheet}.dxf`], ['svg', 'This sheet as SVG', `${sheet}.svg`]];
  }
  if (s.drawing) {
    const pdf = can('drawing_sets');           // the engines that draw sets are those that write PDFs
    return [...(pdf ? [['pdf', 'PDF to print or send', `${name}.pdf`]] : []),
      ['dxf', 'DXF for AutoCAD and other CAD', `${name}.dxf`],
      ['svg', pdf ? 'SVG for the web' : 'SVG to print or put on the web', `${name}.svg`]];
  }
  const list = [];
  if (!s.is_mesh && s.format.toUpperCase() !== 'STEP') list.push(['step', 'STEP for other CAD programs', '.step']);
  list.push(['stl', 'STL for 3D printing', '.stl'], ['3mf', '3MF for 3D printing', '.3mf'],
    ['obj', 'OBJ', '.obj'], ['glb', 'GLB for the web', '.glb']);
  if ((s.summary.components ?? 0) > 1) list.push(['bom.csv', 'Bill of materials (CSV)', ' BOM.csv']);
  if (!s.is_mesh && Object.keys(s.summary.features || {}).length) list.push(['features.csv', 'Feature table (CSV)', ' features.csv']);
  if (viewer3d) list.push(['png', 'This view as a PNG', ' view.png']);
  return list.map(([kind, label, ending]) => [kind, label, name + ending]);
}

function toggleExportMenu(open = $('exportMenu').hidden) {
  $('exportMenu').hidden = !open;
  $('exportButton').setAttribute('aria-expanded', open);
  if (!open) return;
  $('exportMenu').replaceChildren(...exportsFor(state.session).map(([kind, label, name]) => {
    const item = el('button', label);
    item.setAttribute('role', 'menuitem');
    item.onclick = () => { toggleExportMenu(false); exportAs(kind, name); };
    return item;
  }));
  $('exportMenu').firstChild.focus();
}

async function exportAs(kind, name) {
  const s = state.session, sheet = ['dxf', 'svg'].includes(kind) ? state.sheet : 0;
  $('exportButton').textContent = 'Exporting…';
  $('exportButton').disabled = true;
  try {
    const data = kind === 'png' ? await viewer3d.snapshot() : await engine.exportFile(s.session_id, kind, sheet);
    if (await shell.saveFile(name, data)) toast('Saved', true);
  } catch (error) {
    toast(`Couldn’t export: ${error.message ?? error}`);
  } finally {
    $('exportButton').textContent = 'Export';
    $('exportButton').disabled = false;
    if (document.activeElement === document.body) $('exportButton').focus();      // the menu is gone
  }
}

// ── Settings ─────────────────────────────────────────────────────────────────

const chosen = (name) => document.querySelector(`input[name="${name}"]:checked`).value;
let entered = {};             // keys typed but not saved yet, by provider
let listing = 0;

function openSettings(message) {
  $('settingsNotice').textContent = message || '';
  $('settingsNotice').hidden = !message;
  document.querySelector(`input[name="provider"][value="${provider()}"]`).checked = true;
  document.querySelector(`input[name="theme"][value="${window.cadvertTheme.saved()}"]`).checked = true;
  $('openui').checked = Boolean(recall('openui', ''));
  entered = { ...state.keys };
  showProviderSettings();
  $('settings').showModal();
  if (message) $('key').focus();
}

function showProviderSettings() {
  const of = chosen('provider');
  $('keyLabel').textContent = `${PROVIDERS[of].name} API key`;
  $('key').placeholder = PROVIDERS[of].placeholder;
  $('key').value = entered[of];
  $('keyHint').textContent = `${PROVIDERS[of].hint} ${shell.inApp ? 'It’s kept in Windows Credential Manager.' : 'It’s kept in this browser.'}`;
  listModels(of);
}

async function listModels(of) {
  const turn = ++listing;
  const selected = model(of);
  const show = (models, hint) => {
    if (!models.some((m) => m.id === selected)) models = [{ id: selected, label: selected }, ...models];
    $('model').replaceChildren(...models.map((m) => Object.assign(el('option', m.label || m.id), { value: m.id })));
    $('model').value = selected;
    $('modelHint').textContent = hint;
  };
  show([], '');
  try {
    const { models, live, error } = await engine.models(of, entered[of]);
    if (turn === listing) show(models, live ? '' : error ?? 'Add a key to see every model it can use.');
  } catch (error) {
    if (turn === listing) show([], error.message);
  }
}

async function saveSettings(event) {
  event.preventDefault();
  const of = chosen('provider');
  entered[of] = $('key').value.trim();
  if (entered[of] && !entered[of].startsWith('sk-')) {
    $('keyHint').textContent = `That doesn’t look like an ${of === 'openai' ? 'OpenAI' : 'Anthropic'} key. They start with ${PROVIDERS[of].placeholder}`;
    $('key').focus();
    return;
  }
  try {
    for (const p of Object.keys(PROVIDERS)) {
      if (entered[p] === state.keys[p]) continue;
      await shell.saveKey(p, entered[p]);
      state.keys[p] = entered[p];
    }
  } catch (error) {
    toast(`Couldn’t save the key: ${error.message ?? error}`);
    return;
  }
  remember('provider', of);
  if ($('model').value) remember(`model_${of}`, $('model').value);
  window.cadvertTheme.set(chosen('theme'));
  remember('openui', $('openui').checked ? '1' : '');
  showModel();
  $('settings').close();
  const { unsent } = state;
  state.unsent = null;
  if (unsent && state.keys[of]) send(unsent);
}

function showModel() {
  $('modelPill').textContent = state.keys[provider()] ? `${PROVIDERS[provider()].name} · ${model()}` : 'Add an API key';
}

// ── Documents: the analysis, the engine's log ────────────────────────────────

function showDocument(title, text, filename) {
  $('documentTitle').textContent = title;
  $('documentText').textContent = text;
  $('documentCopy').onclick = async () => { await navigator.clipboard.writeText(text); toast('Copied', true); };
  $('documentSave').onclick = async () => {
    try {
      if (await shell.saveFile(filename, new Blob([text], { type: 'text/plain' }))) toast('Saved', true);
    } catch (error) {
      toast(`Couldn’t save: ${error.message ?? error}`);
    }
  };
  $('document').showModal();
}

// ── The rest ─────────────────────────────────────────────────────────────────

let toastTimer;
function toast(text, good = false) {
  const box = $('toast');
  box.textContent = text;
  box.classList.toggle('good', good);
  box.hidden = false;
  // Above an open dialog, which covers everything else on the page.
  (document.querySelector('dialog[open]') ?? document.body).append(box);
  clearTimeout(toastTimer);
  toastTimer = setTimeout(() => { box.hidden = true; }, good ? 2500 : 6000);
}

function splitView(fraction) {
  const total = $('main').clientHeight;
  const height = Math.min(Math.max(fraction, 160 / total), (total - 220) / total);
  $('view').style.height = `${(height * 100).toFixed(1)}%`;
  remember('split', height.toFixed(3));
}

function wire() {
  $('dropzone').onclick = () => $('fileInput').click();
  $('fileInput').onchange = (e) => { const [file] = e.target.files; e.target.value = ''; if (file) openFile(file); };
  for (const button of document.querySelectorAll('[data-design]')) button.onclick = () => startDesign(button.dataset.design);

  let depth = 0;
  const dragging = (n) => { depth = Math.max(0, n); document.body.classList.toggle('dragging', depth > 0); };
  window.addEventListener('dragenter', (e) => { e.preventDefault(); dragging(depth + 1); });
  window.addEventListener('dragleave', () => dragging(depth - 1));
  window.addEventListener('dragover', (e) => e.preventDefault());
  window.addEventListener('drop', (e) => { e.preventDefault(); dragging(0); const [file] = e.dataTransfer.files; if (file) openFile(file); });

  $('presets').append(...Object.keys(PRESETS).map((name) => {
    const button = el('button', name);
    button.onclick = () => viewer3d.look(name);
    return button;
  }));
  $('fitButton').onclick = () => viewer2d.fit();
  $('explode').oninput = () => viewer3d.explode(Number($('explode').value) / 100);
  $('sheetList').onchange = () => showSheet(Number($('sheetList').value));
  $('sheetPrevious').onclick = () => turnSheet(-1);
  $('sheetNext').onclick = () => turnSheet(1);
  $('exportButton').onclick = (e) => { e.stopPropagation(); toggleExportMenu(); };
  document.addEventListener('click', () => toggleExportMenu(false));
  $('selectionClose').onclick = clearSelection;
  $('hsdButton').onclick = () => showDocument('Full analysis', state.session.hsd, `${stem()}.hsd.txt`);

  const divider = $('divider');
  divider.onpointerdown = (e) => divider.setPointerCapture(e.pointerId);
  divider.onpointermove = (e) => {
    if (divider.hasPointerCapture(e.pointerId)) splitView((e.clientY - $('main').getBoundingClientRect().top) / $('main').clientHeight);
  };
  divider.onkeydown = (e) => {
    const step = { ArrowUp: -0.04, ArrowDown: 0.04 }[e.key];
    if (step) splitView(parseFloat($('view').style.height) / 100 + step);
  };

  $('input').oninput = resizeInput;
  $('input').onkeydown = (e) => {
    if (e.key === 'Enter' && !e.shiftKey && !e.isComposing) { e.preventDefault(); send($('input').value); }
  };
  $('inputForm').onsubmit = (e) => {
    e.preventDefault();
    if (state.stream) state.stream.abort(); else send($('input').value);
  };

  $('settingsButton').onclick = $('modelPill').onclick = () => openSettings();
  $('settingsCancel').onclick = () => $('settings').close();
  $('settings').onclose = () => { state.unsent = null; };
  $('settingsForm').onsubmit = saveSettings;
  $('key').onchange = () => { entered[chosen('provider')] = $('key').value.trim(); listModels(chosen('provider')); };
  for (const radio of document.querySelectorAll('input[name="provider"]')) radio.onchange = showProviderSettings;
  $('logButton').hidden = !shell.inApp;
  $('logButton').onclick = async () => { $('settings').close(); showDocument('Engine log', await shell.engineLog(), 'CADVERT engine log.txt'); };
  $('documentClose').onclick = () => $('document').close();

  $('exportMenu').onkeydown = (e) => {
    const items = [...$('exportMenu').children], at = items.indexOf(document.activeElement);
    const to = { ArrowDown: at + 1, ArrowUp: at - 1, Home: 0, End: -1 }[e.key];
    if (to !== undefined) { e.preventDefault(); items.at(to % items.length).focus(); }
    if (e.key === 'Escape') { toggleExportMenu(false); $('exportButton').focus(); }
  };

  window.addEventListener('keydown', (e) => {
    if (e.key === 'Escape') toggleExportMenu(false);
    if (shell.inApp && (e.key === 'F5' || (e.ctrlKey && e.key.toLowerCase() === 'r'))) e.preventDefault();   // would lose the session
    if (document.querySelector('dialog[open]')) return;
    // Page Up and Page Down turn the sheets, with Ctrl while writing a message too.
    const turn = { PageUp: -1, PageDown: 1 }[e.key];
    if (turn && state.session?.sheets && (e.ctrlKey || $('view').contains(e.target))) { e.preventDefault(); turnSheet(turn); }
    if (!e.ctrlKey) return;
    if (e.key === 'o') { e.preventDefault(); $('fileInput').click(); }
    if (e.key === ',') { e.preventDefault(); openSettings(); }
  });
  const retheme = () => { viewer3d?.setTheme(document.documentElement.dataset.theme); viewer2d.draw(); };
  window.addEventListener('themechange', retheme);
  retheme();
}

async function start() {
  wire();
  splitView(Number(recall('split', 0.5)));
  renderEmpty();
  setComposer();
  try {
    state.config = await engine.config();
    for (const p of Object.keys(PROVIDERS)) state.keys[p] = await shell.loadKey(p);
  } catch (error) {
    toast(error.message ?? String(error));
  }
  showModel();
  const openFromExplorer = async () => {
    try {
      const file = await shell.openedFile();
      if (file) openFile(file);
    } catch (error) {
      toast(`Couldn’t open the file: ${error.message ?? error}`);
    }
  };
  shell.onFileOpened(openFromExplorer);
  openFromExplorer();
}

start();
