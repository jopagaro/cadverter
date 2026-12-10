// The parts of an assembly, listed in the side card. Point at one to see its copies light up in
// the 3D view; choose it, hide it, or look at it alone.

const $ = (id) => document.getElementById(id);

export class PartsList {
  /** *viewer* is the 3D view, or null. *onChoose* is told the part that is chosen, or null. */
  constructor(viewer, { onChoose }) {
    Object.assign(this, { viewer, onChoose, rows: [], hidden: new Set(), chosen: null });
    $('partsShowAll').onclick = () => {
      this.hide([]);
      viewer.frame();
      this.rows[0]?.name.focus();              // the button is gone
    };
  }

  /** List what the engine answered: {name, quantity, color, material} for each part. They can be
      hidden once the view has them too. */
  show(parts) {
    this.apart = false;
    this.hidden = new Set();
    this.chosen = null;
    this.rows = parts.map((part) => this.row(part));
    $('parts').replaceChildren(...this.rows.map(({ row }) => row));
    const pieces = parts.reduce((n, part) => n + (part.quantity ?? 1), 0);
    $('partsTitle').textContent = `${pieces.toLocaleString()} ${pieces === 1 ? 'part' : 'parts'}`
      + (pieces === parts.length ? '' : `, ${parts.length} different`);
    $('partsBlock').hidden = !parts.length;
    this.draw();
  }

  /** The view has loaded what is listed. An older engine doesn't tell it which part is which. */
  ready() {
    this.apart = this.viewer.mesh.components.length > 0;
    this.draw();
  }

  row(part) {
    const row = $('partRow').content.firstElementChild.cloneNode(true);
    const [name, only, hide] = row.querySelectorAll('button');
    row.querySelector('.swatch').style.background = part.color ?? '';
    row.querySelector('strong').textContent = part.name;
    row.querySelector('small').textContent = describe(part);
    name.title = part.name;
    name.onclick = () => { this.choose(this.chosen === part.name ? null : part.name); this.onChoose(this.chosen && part); };
    // What is left is seen as it is, not lit up for being chosen or for the pointer on its row.
    only.onclick = () => {
      const others = this.rows.map((other) => other.part.name).filter((other) => other !== part.name);
      this.hide(this.isAlone(part.name) ? [] : [...others, undefined]);      // and what has no name
      this.viewer.frame();
      this.onChoose(null);
    };
    hide.onclick = () => {
      const hidden = new Set(this.hidden);
      if (!hidden.delete(part.name)) hidden.add(part.name);
      this.hide(hidden);
      point(false);
    };
    const point = (on) => this.viewer?.pointAt(on ? this.viewer.facesOf(part.name) : []);
    row.onpointerenter = () => point(true);
    row.onpointerleave = () => point(false);
    row.addEventListener('focusin', (e) => point(e.target.matches(':focus-visible')));      // reached by keyboard
    row.addEventListener('focusout', () => point(false));
    return { part, row, name, only, hide };
  }

  isAlone(name) { return this.rows.every(({ part }) => this.hidden.has(part.name) === (part.name !== name)); }

  hide(names) {
    this.hidden = new Set(names);
    this.viewer.hide(this.hidden);
    this.draw();
  }

  /** Bring back any of these faces' parts that are hidden. */
  reveal(faces) {
    const names = new Set(faces.map((face) => this.viewer.partOf(face)));
    if ([...this.hidden].some((name) => names.has(name))) this.hide([...this.hidden].filter((name) => !names.has(name)));
  }

  /** Mark one part in the list, by name, and bring it into view; none with null. */
  choose(name) {
    this.chosen = name;
    this.draw();
    this.rows.find((row) => row.part.name === name)?.row.scrollIntoView({ block: 'nearest' });
  }

  draw() {
    for (const { part, row, name, only, hide } of this.rows) {
      const hidden = this.hidden.has(part.name), alone = this.isAlone(part.name);
      row.classList.toggle('off', hidden);
      name.setAttribute('aria-pressed', this.chosen === part.name);
      hide.hidden = !this.apart;
      only.hidden = !this.apart || this.rows.length < 2;
      only.setAttribute('aria-pressed', alone);
      label(only, alone ? 'Show all parts' : `Show only ${part.name}`);
      label(hide, `${hidden ? 'Show' : 'Hide'} ${part.name}`);
    }
    $('partsShowAll').hidden = !this.hidden.size;
  }
}

/** How many there are and what they are made of: "6 pieces · Steel". */
export const describe = ({ quantity = 1, material }) =>
  [quantity > 1 && `${quantity.toLocaleString()} pieces`, material].filter(Boolean).join(' · ');

function label(button, text) {
  button.title = text;
  button.setAttribute('aria-label', text);
}
