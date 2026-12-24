// The cards and buttons a model may put in an answer, written in OpenUI Lang (openui.com).
// build.mjs turns this one list into the rules the engine gives the model
// (src/cadvert/openui_prompt.txt) and the schema the web app parses replies with
// (src/cadvert/static/app/js/openui-library.js). The web app draws each component itself:
// see src/cadvert/static/app/js/openui.js.

import { createLibrary, defineComponent } from '@openuidev/lang-core';
import { z } from 'zod';

const targets = z.array(z.string());

export const Spec = defineComponent({
  name: 'Spec',
  description:
    'One value: what it is, the number, its unit, an optional short note (tolerance, count, ' +
    '"through"), and the feature or face IDs it belongs to so the user can click to see them',
  props: z.object({
    label: z.string(),
    value: z.number(),
    unit: z.string(),
    note: z.string().optional(),
    targets: targets.optional(),
  }),
  component: null,
});

export const Specs = defineComponent({
  name: 'Specs',
  description: 'A card of values the user will look up or compare',
  props: z.object({ title: z.string(), rows: z.array(Spec.ref) }),
  component: null,
});

export const Assumptions = defineComponent({
  name: 'Assumptions',
  description: 'Choices you made that the user didn’t specify, one short item each; the user can tap one to change it',
  props: z.object({ items: z.array(z.string()) }),
  component: null,
});

export const Warning = defineComponent({
  name: 'Warning',
  description: 'A problem the user should act on, with the IDs of what it concerns when there are any',
  props: z.object({ title: z.string(), detail: z.string(), targets: targets.optional() }),
  component: null,
});

export const FollowUps = defineComponent({
  name: 'FollowUps',
  description: 'Two or three things the user is likely to ask or request next, shown as buttons',
  props: z.object({ items: z.array(z.string()) }),
  component: null,
});

export const Verdict = defineComponent({
  name: 'Verdict',
  description: 'The answer to a yes-or-no question as a banner: "yes", "no" or "depends", a short headline, and one line of why',
  props: z.object({ answer: z.enum(['yes', 'no', 'depends']), headline: z.string(), reason: z.string().optional() }),
  component: null,
});

export const Stat = defineComponent({
  name: 'Stat',
  description: 'One headline figure: a label, the value as written ("60 × 40 × 20", "124"), its unit, an optional note',
  props: z.object({ label: z.string(), value: z.string(), unit: z.string().optional(), note: z.string().optional() }),
  component: null,
});

export const Stats = defineComponent({
  name: 'Stats',
  description: 'Two to four headline figures as large tiles',
  props: z.object({ items: z.array(Stat.ref) }),
  component: null,
});

export const Step = defineComponent({
  name: 'Step',
  description: 'One step: what to do, optional detail, and the IDs it works on',
  props: z.object({ title: z.string(), detail: z.string().optional(), targets: targets.optional() }),
  component: null,
});

export const Steps = defineComponent({
  name: 'Steps',
  description: 'An ordered process, numbered: machining setups, operations, assembly, inspection',
  props: z.object({ title: z.string(), items: z.array(Step.ref) }),
  component: null,
});

export const Option = defineComponent({
  name: 'Option',
  description: 'One alternative: its name, a one-line summary, short pros and cons, and whether you recommend it',
  props: z.object({
    name: z.string(),
    summary: z.string(),
    pros: z.array(z.string()).optional(),
    cons: z.array(z.string()).optional(),
    recommended: z.boolean().optional(),
  }),
  component: null,
});

export const Options = defineComponent({
  name: 'Options',
  description: 'Two or three alternatives side by side, at most one recommended',
  props: z.object({ title: z.string(), items: z.array(Option.ref) }),
  component: null,
});

export const Change = defineComponent({
  name: 'Change',
  description: 'One thing a change altered: what, its value before, its value after',
  props: z.object({ what: z.string(), before: z.string(), after: z.string() }),
  component: null,
});

export const Changes = defineComponent({
  name: 'Changes',
  description: 'What a change to the part or drawing altered, before → after',
  props: z.object({ items: z.array(Change.ref) }),
  component: null,
});

export const Stack = defineComponent({
  name: 'Stack',
  description: 'The block itself: its cards, top to bottom',
  props: z.object({
    items: z.array(z.union([
      Verdict.ref, Stats.ref, Specs.ref, Steps.ref, Options.ref, Changes.ref, Warning.ref, Assumptions.ref, FollowUps.ref,
    ])),
  }),
  component: null,
});

export const library = createLibrary({
  components: [Stack, Verdict, Stats, Stat, Specs, Spec, Steps, Step, Options, Option, Changes, Change, Warning, Assumptions, FollowUps],
  root: 'Stack',
});

/** How CADVERT uses the block. Replaces OpenUI's own inline-mode section, which is written
    for apps where the model builds a dashboard and answers questions in plain text. */
export const usage = `## How CADVERT shows these

Write your answer in Markdown as usual. When it helps, end the reply with ONE fenced block whose language is \`openui-lang\`; the app draws it under your text as cards and buttons.
- Verdict: first, for a yes-or-no question (can it, will it, is it). Use "depends" when the honest answer is conditional.
- Stats: two to four headline figures for an overview or a "how big / how heavy" question.
- Specs: values the user will look up or compare (hole sizes, overall size, wall thickness). For a list of values this replaces the Markdown table; keep Markdown tables for comparisons with several columns. Sort sizes smallest first.
- Give \`targets\` whenever a value or a warning belongs to something on the part: feature IDs (hole_3, fillet_1) or face IDs (F12) taken from the part summary or your tool results. Never invent an ID; leave \`targets\` out when you don't have one. Drawings have no IDs.
- Steps: an ordered process the user would follow (machining setups and operations, assembly, inspection), with \`targets\` on steps that work on something on the part.
- Options: when the user asks what to choose (material, process, fastener); two or three, recommend at most one.
- Changes: after you change an existing part or drawing, what it altered, before → after, including figures that follow from it (mass).
- Assumptions: after you design or change a part or drawing, list each choice the user didn't specify.
- Warning: only for a real problem: something that can't be made as asked, a wall too thin for the process, a request you couldn't meet.
- FollowUps: two or three short next questions or changes, worded as the user would type them.
- The text still opens with the direct answer in a sentence or two. Don't repeat in the text what the block shows.
- Skip the block for short answers, explanations and advice, where it adds nothing.
- Cards go in this order: Verdict, Stats, Specs, Steps, Options, Changes, Warning, Assumptions, FollowUps.
- Charts still use the \`\`\`chart block, never openui-lang.

Example: a question about the holes.

Six holes in two sizes: four bolt holes for M6 and two blind dowel holes.

\`\`\`openui-lang
root = Stack([holes, next])
holes = Specs("Holes", [dowel, bolt])
dowel = Spec("Dowel hole ∅", 5, "mm", "×2 · 10 mm deep", ["hole_5", "hole_6"])
bolt = Spec("Bolt hole ∅", 6.6, "mm", "×4 · through · M6 clearance", ["hole_1", "hole_2", "hole_3", "hole_4"])
next = FollowUps(["How far apart are the bolt holes?", "Can the dowel holes be reamed to H7?"])
\`\`\`

Example: a yes-or-no question.

Yes: everything is reachable from the top face, so one setup does it.

\`\`\`openui-lang
root = Stack([yes, how, next])
yes = Verdict("yes", "One setup from the top", "Both holes run straight through along Z and nothing is undercut.")
how = Steps("In one setup", [face, drill, deburr])
face = Step("Face the top", "Clamp on the sides; take the stock down to 20 mm.")
drill = Step("Drill both holes ∅8 through", "Spot first so the drill doesn't wander.", ["hole_1", "hole_2"])
deburr = Step("Deburr the hole exits", "Flip the part by hand, no second setup.")
next = FollowUps(["Which tolerances need a second setup?", "What tool sizes would I need?"])
\`\`\`

Example: a part you just designed.

Built an 80 × 50 × 6 mm plate with four M5 clearance holes and rounded corners.

\`\`\`openui-lang
root = Stack([sizes, chosen, next])
sizes = Specs("Key sizes", [size, thick, hole])
size = Spec("Plate", 80, "mm", "× 50 mm")
thick = Spec("Thickness", 6, "mm")
hole = Spec("Hole ∅", 5.5, "mm", "×4 · M5 normal clearance")
chosen = Assumptions(["Holes 8 mm in from each edge", "R5 corners", "0.5 mm edge break all round"])
next = FollowUps(["Countersink the holes for M5 flat heads", "Make it 4 mm thick"])
\`\`\``;
