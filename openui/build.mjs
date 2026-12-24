// Builds what the engine and the web app need from library.mjs:
//   src/cadvert/openui_prompt.txt                  the rules the engine gives the model
//   src/cadvert/static/app/js/openui-library.js    the schema replies are parsed with
//   src/cadvert/static/app/js/vendor/openui-lang.js  OpenUI's parser, as one browser module
// Run: npm run build (in this folder). It fails if OpenUI's prompt changed shape or an
// example in the rules doesn't parse cleanly.

import { readFileSync, writeFileSync } from 'node:fs';
import { fileURLToPath } from 'node:url';
import { build } from 'esbuild';
import { createStreamingParser } from '@openuidev/lang-core';
import { library, usage } from './library.mjs';

process.env.OPENUI_TELEMETRY_DISABLED = '1';     // lang-core's own switch; the build sends nothing

const repo = (path) => fileURLToPath(new URL(`../${path}`, import.meta.url));
const own = (path) => readFileSync(new URL(`./node_modules/@openuidev/lang-core/${path}`, import.meta.url), 'utf8');
const { version } = JSON.parse(own('package.json'));

// ── The prompt ───────────────────────────────────────────────────────────────

const generated = library.prompt({ inlineMode: true, preamble: '' });
const from = generated.indexOf('## Inline Mode');
const to = generated.indexOf('## Final Verification');
if (from < 0 || to < from) throw new Error('OpenUI’s prompt changed shape: update build.mjs.');

const prompt = [
  'OPENUI BLOCKS (the app draws these):',
  'Besides Markdown, you can add a block written in openui-lang, a small language the app draws as cards and buttons.',
  '',
  generated.slice(0, from).trim(),
  '',
  usage,
  '',
  generated.slice(to).trim(),
  '',
].join('\n');

// Every example in the rules must parse with nothing dropped.
for (const [, code] of usage.matchAll(/```openui-lang\n([\s\S]*?)```/g)) {
  const { root, meta } = createStreamingParser(library.toJSONSchema(), library.root).set(code, true);
  const problems = [...meta.errors.map((e) => e.message), ...meta.unresolved, ...meta.orphaned];
  if (!root || meta.incomplete || problems.length) throw new Error(`An example doesn’t parse:\n${code}\n${problems.join('\n')}`);
}

writeFileSync(repo('src/cadvert/openui_prompt.txt'), prompt);

// ── The schema ───────────────────────────────────────────────────────────────

writeFileSync(repo('src/cadvert/static/app/js/openui-library.js'), [
  '// Built by openui/build.mjs from openui/library.mjs. Don’t edit: change those and rebuild.',
  `export const root = ${JSON.stringify(library.root)};`,
  `export const schema = ${JSON.stringify(library.toJSONSchema(), null, 1)};`,
  '',
].join('\n'));

// ── The parser ───────────────────────────────────────────────────────────────

// Only the streaming parser: createParser() carries lang-core's PostHog telemetry with it (off
// unless a server opts in, but nothing that phones home belongs in what users run).
const license = own('LICENSE');
const { outputFiles: [bundle] } = await build({
  stdin: { contents: "export { createStreamingParser } from '@openuidev/lang-core';", resolveDir: fileURLToPath(new URL('.', import.meta.url)) },
  bundle: true,
  write: false,
  format: 'esm',
  platform: 'browser',
  target: 'es2022',
  minify: true,
  legalComments: 'none',
  banner: { js: `/* @openuidev/lang-core ${version}: OpenUI Lang's streaming parser, bundled by openui/build.mjs.\n\n${license.trim()}\n*/` },
  outfile: repo('src/cadvert/static/app/js/vendor/openui-lang.js'),
});
const calls = bundle.text.match(/\bfetch\(|sendBeacon|XMLHttpRequest|WebSocket|posthog|cloudfront\.net/gi);
if (calls) throw new Error(`The parser bundle can reach the network (${[...new Set(calls)].join(', ')}): not writing it.`);
writeFileSync(bundle.path, bundle.text);

console.log(`Built from @openuidev/lang-core ${version}: ${prompt.length} characters of rules.`);
