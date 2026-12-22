// The desktop client: opens CAD files, designs parts and drawings, and answers questions
// about them. One session at a time, as in the Mac app.

import * as engine from './engine.js';
import * as shell from './shell.js';
import { DrawingView } from './drawing.js';
import { el, renderMarkdown } from './markdown.js';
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
const DRAWING_QUESTIONS = [
  'What does this drawing show?', 'What is the overall size?', 'List the dimensions',
  'What are the hole diameters?', 'What does the text say?',
];
const DESIGNS = {
  part: {
    intro: 'Describe what you need, like size, holes and material thickness. It will be built as a solid you can save as STEP.',
    prompt: 'Describe the part…',
    ideas: [
      'A 80 × 50 × 6 mm mounting plate with four M5 clearance holes and rounded corners',
      'A NEMA 17 motor mount bracket, 4 mm thick',
      'A flange: 100 mm across, 30 mm bore, six M6 bolt holes',
      'An open-top enclosure 100 × 60 × 40 mm with 2.5 mm walls',
    ],
  },
  drawing: {
    intro: 'Describe what to draw: a part with dimensions, a floor plan, a layout. It will be drawn as a DXF you can open in AutoCAD or any CAD program.',
    prompt: 'Describe the drawing…',
    ideas: [
      'A 120 × 80 mm gasket with four M6 holes and a 40 mm centre hole, dimensioned',
      'A 4 × 3 m bedroom floor plan with a door, a window and room labels',
      'A flange drawing on an A3 sheet with a title block',
      'A site plan: a 20 × 30 m plot with a 10 × 12 m house set 5 m back from the road',
    ],
  },
};
const TOOLS = {
  build_part: 'Building the part', make_drawing: 'Drawing', get_feature: 'Reading a feature',
  get_face: 'Reading a face', get_edge: 'Reading an edge', measure_distance: 'Measuring a distance',
  get_neighbors: 'Looking at the faces around it', search_faces: 'Searching the faces',
  get_component: 'Looking up a component', compute_mass: 'Working out the mass',
  show_in_viewer: 'Showing it in the 3D view',
};

const state = {
  config: null,
  keys: { openai: '', anthropic: '' },
  session: null,        // what /convert or /design answered, updated by every build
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

const hasPart = (s = state.session) => Boolean(s) && (!s.design || s.version > 0);
const stem = (s = state.session) => s.filename.replace(/\.[^.]+$/, '');

async function showPart() {
  const s = state.session, drawing = Boolean(s.drawing);
  $('view').hidden = $('divider').hidden = false;
  $('canvas3d').hidden = drawing || !viewer3d;
  $('canvas2d').hidden = !drawing;
  $('presets').hidden = drawing || !viewer3d;
  $('fitButton').hidden = !drawing;
  $('viewHint').textContent = drawing ? 'Drag to pan · Scroll to zoom · Double-click to fit'
    : viewer3d ? 'Drag to turn · Right-drag to pan · Scroll to zoom · Click a face' : '';
  $('viewSize').textContent = '';
  viewMessage(drawing ? '' : viewerProblem);
  clearSelection();
  if (!drawing && !viewer3d) return;

  try {
    const shown = drawing ? await engine.drawing(s.session_id) : await engine.mesh(s.session_id);
    // A design rebuilt while this was loading has a newer one on its way.
    if (state.session !== s) return;
    const view = drawing ? viewer2d : viewer3d;
    view.load(shown);
    const [x0, y0, z0, x1, y1, z1] = drawing ? [shown.bounds[0], shown.bounds[1], 0, shown.bounds[2], shown.bounds[3], 0] : view.mesh.bbox;
    const sizes = drawing ? [x1 - x0, y1 - y0] : [x1 - x0, y1 - y0, z1 - z0];
    // A sheet's own size, at full scale, would mean nothing.
    const sheet = s.summary.sheet && s.summary.scale && `${s.summary.sheet.replaceAll('_', ' ')} at ${s.summary.scale}`;
    $('viewSize').textContent = sheet || `${sizes.map(short).join(' × ')} ${shown.units ?? view.mesh.units}`;
  } catch (error) {
    if (state.session === s) viewMessage(`Couldn’t show this: ${error.message}`);
  }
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
  const name = info.feature ? `${info.feature} · ${info.id}` : `Face ${info.id}`;
  showSelection(name, [info.component, info.feature_detail || `${info.kind} ${info.detail ?? ''}`].filter(Boolean).join(' · '), () => {
    const subject = info.feature ? `${info.feature} (${info.id})` : `face ${info.id}`;
    $('input').value = `Tell me about ${subject}${info.component ? ` in ${info.component}` : ''}.`;
    resizeInput();
    $('input').focus();
  });
}

function showAnswer(highlight) {
  picked = null;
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
    rows.push(['Entities', summary.entities], ['Layers', summary.layers],
      ['Sheet', summary.sheet?.replaceAll('_', ' ')], ['Scale', summary.scale]);
  } else if (s.is_mesh) {
    rows.push(['Triangles', summary.triangles ? summary.triangles.toLocaleString() : null], ['Analysis', 'shape and size only']);
  } else {
    rows.push(['Schema', summary.schema], ['Faces', summary.faces], ['Edges', summary.edges],
      ['Bodies', summary.bodies], ['Parts', summary.parts], ['GD&T', summary.gdt_count]);
  }
  fill($('partRows'), rows);
  $('partCardTitle').textContent = s.drawing ? 'Drawing' : 'Part';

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
    const { summary: s, drawing, is_mesh: mesh } = state.session;
    note(file.name, mesh ? ' is a mesh. Ask about its shape and size.'
      : drawing ? ` is open: ${count(s.entities, 'entity', 'entities')}, ${count(s.layers, 'layer', 'layers')}.`
        : ` is open: ${s.faces ?? 0} faces, ${s.edges ?? 0} edges.`);
    chips(drawing ? DRAWING_QUESTIONS : QUESTIONS);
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
    chips(DESIGNS[kind].ideas);
    $('input').focus();
  } catch (error) {
    toast(error.message);
  }
}

// ── Conversation ─────────────────────────────────────────────────────────────

function renderEmpty() {
  const box = el('div', el('strong', 'Open a CAD file, or design a part'),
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
      { provider: using, model: model(using), key: state.keys[using], ui: recall('openui', '') ? 'openui' : '', signal: stream.signal })) {
      if (event.content) reply.text(event.content);
      if (event.tool_call) reply.tool(event.tool_call);
      if (event.highlight) { reply.highlight = event.highlight; showAnswer(event.highlight); }
      if (event.part) {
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
    : !s.design ? `Ask about this ${s.drawing ? 'drawing' : 'part'}…`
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

function exportsFor(s) {
  if (s.drawing) return [['dxf', 'DXF for AutoCAD and other CAD', '.dxf'], ['svg', 'SVG to print or put on the web', '.svg']];
  const list = [];
  if (!s.is_mesh && s.format.toUpperCase() !== 'STEP') list.push(['step', 'STEP for other CAD programs', '.step']);
  list.push(['stl', 'STL for 3D printing', '.stl'], ['3mf', '3MF for 3D printing', '.3mf'],
    ['obj', 'OBJ', '.obj'], ['glb', 'GLB for the web', '.glb']);
  if ((s.summary.components ?? 0) > 1) list.push(['bom.csv', 'Bill of materials (CSV)', ' BOM.csv']);
  if (!s.is_mesh && Object.keys(s.summary.features || {}).length) list.push(['features.csv', 'Feature table (CSV)', ' features.csv']);
  if (viewer3d) list.push(['png', 'This view as a PNG', ' view.png']);
  return list;
}

function toggleExportMenu(open = $('exportMenu').hidden) {
  $('exportMenu').hidden = !open;
  $('exportButton').setAttribute('aria-expanded', open);
  if (!open) return;
  $('exportMenu').replaceChildren(...exportsFor(state.session).map(([kind, label, suffix]) => {
    const item = el('button', label);
    item.setAttribute('role', 'menuitem');
    item.onclick = () => { toggleExportMenu(false); exportAs(kind, suffix); };
    return item;
  }));
  $('exportMenu').firstChild.focus();
}

async function exportAs(kind, suffix) {
  const s = state.session;
  $('exportButton').textContent = 'Exporting…';
  $('exportButton').disabled = true;
  try {
    const data = kind === 'png' ? await viewer3d.snapshot() : await engine.exportFile(s.session_id, kind);
    if (await shell.saveFile(stem(s) + suffix, data)) toast('Saved', true);
  } catch (error) {
    toast(`Couldn’t export: ${error.message ?? error}`);
  } finally {
    $('exportButton').textContent = 'Export';
    $('exportButton').disabled = false;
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

  window.addEventListener('keydown', (e) => {
    if (e.key === 'Escape') toggleExportMenu(false);
    if (shell.inApp && (e.key === 'F5' || (e.ctrlKey && e.key.toLowerCase() === 'r'))) e.preventDefault();   // would lose the session
    if (!e.ctrlKey || document.querySelector('dialog[open]')) return;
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
