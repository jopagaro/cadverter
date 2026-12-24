// A model's answer (Markdown) as page elements. Text only ever becomes text: nothing a model
// writes, or copies from a CAD file, can turn into markup or script.

/** `blocks` draws fenced blocks of other languages: {language: (text, closed) => node or null}. */
export function renderMarkdown(source, blocks = {}) {
  const out = document.createDocumentFragment();
  const lines = source.split('\n');
  let i = 0;

  while (i < lines.length) {
    const line = lines[i];
    if (!line.trim()) { i++; continue; }

    const fence = line.match(/^\s*```([\w-]*)/);
    if (fence) {
      const body = [];
      for (i++; i < lines.length && !/^\s*```/.test(lines[i]); i++) body.push(lines[i]);
      const closed = i < lines.length;
      i++;
      const text = body.join('\n');
      if (fence[1] === 'chart') {
        const table = closed && chartTable(text);
        if (table) out.append(table);
      } else if (Object.hasOwn(blocks, fence[1])) {
        const drawn = blocks[fence[1]](text, closed);
        if (drawn) out.append(drawn);
        else if (closed) out.append(el('pre', el('code', text)));
      } else {
        out.append(el('pre', el('code', text)));
      }
      continue;
    }

    const heading = line.match(/^(#{1,6})\s+(.*)/);
    if (heading) {
      out.append(el(heading[1].length < 4 ? 'h3' : 'h4', ...inline(heading[2])));
      i++;
      continue;
    }

    if (line.includes('|') && /^\s*\|?\s*:?-+:?\s*(\|\s*:?-+:?\s*)*\|?\s*$/.test(lines[i + 1] || '')) {
      const head = cells(line);
      const rows = [];
      for (i += 2; i < lines.length && lines[i].includes('|'); i++) rows.push(cells(lines[i]));
      out.append(table(head.map(inline), rows.map((row) => row.map(inline))));
      continue;
    }

    if (ITEM.test(line)) {
      const items = [];
      for (; i < lines.length && ITEM.test(lines[i]); i++) items.push(lines[i].match(ITEM));
      out.append(list(items));
      continue;
    }

    const paragraph = [];
    while (i < lines.length && lines[i].trim() && !/^\s*```|^#{1,6}\s/.test(lines[i]) && !ITEM.test(lines[i])) {
      paragraph.push(lines[i++]);
    }
    const p = el('p');
    paragraph.forEach((text, n) => p.append(...(n ? [el('br')] : []), ...inline(text)));
    out.append(p);
  }
  return out;
}

const ITEM = /^(\s*)(?:[-*+]|(\d+)[.)])\s+(.*)/;

function list(items) {
  const depth = (item) => item[1].replace(/\t/g, '    ').length;
  const top = depth(items[0]);
  const node = el(items[0][2] ? 'ol' : 'ul');
  if (items[0][2]) node.start = Number(items[0][2]);
  for (let i = 0; i < items.length;) {
    const li = el('li', ...inline(items[i++][3]));
    const nested = [];
    while (i < items.length && depth(items[i]) > top) nested.push(items[i++]);
    if (nested.length) li.append(list(nested));
    node.append(li);
  }
  return node;
}

const cells = (line) => line.trim().replace(/^\||\|$/g, '').split('|').map((c) => c.trim());

/** A table that scrolls sideways when it can't fit, rather than squeezing its columns. Short
    cells (a size with its unit, a name) stay on one line; longer ones wrap between words. */
function table(head, rows) {
  const cell = (tag, content) => {
    const node = el(tag, ...content);
    if (node.textContent.length <= 16) node.className = 'short';
    return node;
  };
  const box = el('div', el('table',
    el('thead', el('tr', ...head.map((c) => cell('th', c)))),
    el('tbody', ...rows.map((row) => el('tr', ...row.map((c) => cell('td', c)))))));
  box.className = 'table-box';
  return box;
}

/** A ```chart block's numbers as a table (the Mac app draws these as charts). */
function chartTable(text) {
  try {
    const chart = JSON.parse(text);
    const series = chart.series || [{ name: chart.y || 'Value', values: chart.values }];
    const rows = chart.labels.map((label, i) => [[String(label)], ...series.map((s) => [String(s.values[i])])]);
    const shown = table([[chart.x || ''], ...series.map((s) => [String(s.name)])], rows);
    const box = document.createDocumentFragment();
    if (chart.title) box.append(el('h4', String(chart.title)));
    box.append(shown);
    return box;
  } catch {
    return null;
  }
}

const INLINE = /`([^`]+)`|\*\*(.+?)\*\*|__(.+?)__|\*([^*\s][^*]*)\*|\[([^\]]+)\]\((https?:\/\/[^)\s]+)\)/;

function inline(text) {
  const out = [];
  for (let rest = text; rest;) {
    const m = rest.match(INLINE);
    if (!m) { out.push(rest); break; }
    if (m.index) out.push(rest.slice(0, m.index));
    const [, code, strong, strong2, em, label, href] = m;
    if (code) out.push(el('code', code));
    else if (strong || strong2) out.push(el('strong', ...inline(strong || strong2)));
    else if (em) out.push(el('em', ...inline(em)));
    else {
      const link = el('a', label);
      Object.assign(link, { href, target: '_blank', rel: 'noreferrer' });
      out.push(link);
    }
    rest = rest.slice(m.index + m[0].length);
  }
  return out;
}

/** An element with children (text or elements). */
export function el(tag, ...children) {
  const node = document.createElement(tag);
  node.append(...children);
  return node;
}
