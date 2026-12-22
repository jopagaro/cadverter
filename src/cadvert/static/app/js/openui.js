// Cards and buttons a model put in an answer as an ```openui-lang block (OpenUI Lang,
// openui.com). The engine teaches the model the components only when the experimental setting
// is on; openui/library.mjs defines them and builds both those rules and the schema here.
// As in markdown.js, text only ever becomes text.

import { createStreamingParser } from './vendor/openui-lang.js';
import { root, schema } from './openui-library.js';
import { el } from './markdown.js';

/**
 * The block's cards, or null when nothing in it can be shown yet. `closed` is false while the
 * block is still streaming in: what has arrived so far is drawn. `act` does what the buttons
 * ask: {show(targets, label), ask(text), edit(text), canShow()}.
 */
export function renderOpenUI(source, closed, act) {
  let result;
  try {
    result = createStreamingParser(schema, root).set(source, closed);
  } catch {
    return null;
  }
  const node = result.root && draw(result.root, act);
  return node?.childNodes.length ? node : null;
}

function draw(node, act) {
  const component = node?.type === 'element' && COMPONENTS[node.typeName];
  return component ? component(node.props ?? {}, act) : null;
}

const list = (value) => (Array.isArray(value) ? value : []);
const text = (value) => (value == null ? '' : String(value));
const strings = (value) => list(value).filter((s) => typeof s === 'string' && s.trim());

function card(kind, title, ...children) {
  const node = el('section', ...(title ? [el('h4', title)] : []), ...children);
  node.className = `ui-card ui-${kind}`;
  return node;
}

function button(label, onclick, className = 'link') {
  const node = el('button', label);
  node.type = 'button';
  node.className = className;
  node.onclick = onclick;
  return node;
}

/** A "Show" button for what a value or warning belongs to, when there's a 3D view to show it in. */
function show(targets, label, act) {
  const ids = strings(targets);
  if (!ids.length || !act.canShow()) return [];
  const node = button('Show', () => act.show(ids, label));
  node.title = `Show ${ids.join(', ')} in the 3D view`;
  return [node];
}

function box(className, ...children) {
  const node = el('div', ...children);
  node.className = className;
  return node;
}

const VERDICTS = { yes: ['✓', 'Yes'], no: ['✕', 'No'], depends: ['?', 'It depends'] };

const COMPONENTS = {
  Stack: ({ items }, act) => box('ui-stack', ...list(items).map((item) => draw(item, act)).filter(Boolean)),

  Verdict: ({ answer, headline, reason }) => {
    const [icon, word] = VERDICTS[answer] ?? VERDICTS.depends;
    const node = card('verdict', null,
      box('ui-verdict-icon', icon),
      box('ui-verdict-text', el('span', word), el('strong', text(headline)), ...(reason ? [el('p', text(reason))] : [])));
    node.dataset.answer = answer in VERDICTS ? answer : 'depends';
    return node;
  },

  Stats: ({ items }, act) => {
    const drawn = list(items).map((item) => draw(item, act)).filter(Boolean);
    return drawn.length ? box('ui-stats', ...drawn) : null;
  },

  Stat: ({ label, value, unit, note }) => {
    if (!text(value)) return null;
    return box('ui-stat',
      box('ui-stat-label', text(label)),
      box('ui-stat-value', text(value), ...(unit ? [el('small', ` ${unit}`)] : [])),
      ...(note ? [box('ui-stat-note', text(note))] : []));
  },

  Steps: ({ title, items }, act) => {
    const drawn = list(items).map((item) => draw(item, act)).filter(Boolean);
    return drawn.length ? card('steps', text(title), el('ol', ...drawn)) : null;
  },

  Step: ({ title, detail, targets }, act) => {
    if (!text(title)) return null;
    return el('li', el('strong', text(title)), ...show(targets, text(title), act),
      ...(detail ? [el('p', text(detail))] : []));
  },

  Options: ({ title, items }, act) => {
    const drawn = list(items).map((item) => draw(item, act)).filter(Boolean);
    return drawn.length ? box('ui-options-box', ...(title ? [el('h4', text(title))] : []), box('ui-options', ...drawn)) : null;
  },

  Option: ({ name, summary, pros, cons, recommended }) => {
    if (!text(name)) return null;
    const points = [...strings(pros).map((p) => ['+', p, 'pro']), ...strings(cons).map((c) => ['−', c, 'con'])];
    const node = card('option', null,
      ...(recommended === true ? [box('ui-badge', 'Recommended')] : []),
      el('strong', text(name)),
      el('p', text(summary)),
      ...(points.length ? [el('ul', ...points.map(([mark, point, kind]) => {
        const li = el('li', el('span', mark), point);
        li.className = kind;
        return li;
      }))] : []));
    if (recommended === true) node.classList.add('recommended');
    return node;
  },

  Changes: ({ items }, act) => {
    const drawn = list(items).map((item) => draw(item, act)).filter(Boolean);
    return drawn.length ? card('changes', 'Changed', el('table', el('tbody', ...drawn))) : null;
  },

  Change: ({ what, before, after }) => {
    if (!text(what)) return null;
    const was = el('td', text(before));
    was.className = 'before';
    const now = el('td', text(after));
    now.className = 'after';
    return el('tr', el('td', text(what)), was, Object.assign(el('td', '→'), { className: 'arrow' }), now);
  },

  Specs: ({ title, rows }, act) => {
    const drawn = list(rows).map((row) => draw(row, act)).filter(Boolean);
    return drawn.length ? card('specs', text(title), el('table', el('tbody', ...drawn))) : null;
  },

  Spec: ({ label, value, unit, note, targets }, act) => {
    if (typeof value !== 'number') return null;
    const amount = el('td', `${value}${unit ? ` ${unit}` : ''}`);
    amount.className = 'value';
    const aside = el('td', text(note), ...show(targets, text(label), act));
    aside.className = 'note';
    return el('tr', el('td', text(label)), amount, aside);
  },

  Assumptions: ({ items }, act) => {
    const shown = strings(items);
    if (!shown.length) return null;
    return card('assumptions', 'Assumed', el('ul', ...shown.map((item) =>
      el('li', el('span', item), button('Change', () => act.edit(`Instead of “${item}”, `))))));
  },

  Warning: ({ title, detail, targets }, act) => {
    if (!text(title) && !text(detail)) return null;
    return card('warning', null, el('strong', text(title)), el('p', text(detail)), ...show(targets, text(title), act));
  },

  FollowUps: ({ items }, act) => {
    const shown = strings(items).slice(0, 3);
    if (!shown.length) return null;
    const node = el('div', ...shown.map((item) => button(item, () => act.ask(item), '')));
    node.className = 'chips ui-followups';
    return node;
  },
};
