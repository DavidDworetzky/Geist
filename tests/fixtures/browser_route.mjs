// Type-check the actual generated hook against the installed Playwright API,
// then execute it with simulated routes. This fixture never launches a browser.
import assert from 'node:assert/strict';
import { readFileSync, writeFileSync } from 'node:fs';
import { createRequire } from 'node:module';
import { dirname, join } from 'node:path';

const require = createRequire(join(process.cwd(), 'package.json'));
const ts = require('typescript');
const path = process.argv[2];
const source = readFileSync(path);
const typed = source.toString().replace(
  '({ page }) =>', "({ page }: { page: import('playwright').Page }) =>",
);
const filename = join(process.cwd(), 'reader.ts').replaceAll('\\', '/');
const options = {
  strict: true,
  noEmit: true,
  skipLibCheck: true,
  target: ts.ScriptTarget.ES2020,
  module: ts.ModuleKind.CommonJS,
  moduleResolution: ts.ModuleResolutionKind.NodeJs,
  types: ['node'],
};
const host = ts.createCompilerHost(options);
const original = host.getSourceFile.bind(host);
host.getSourceFile = (file, ...args) => file === filename ?
  ts.createSourceFile(file, typed, ts.ScriptTarget.ES2020) : original(file, ...args);
const program = ts.createProgram([filename], options, host);
const diagnostics = ts.getPreEmitDiagnostics(program);
assert.equal(diagnostics.length, 0, diagnostics.map(d => ts.flattenDiagnosticMessageText(d.messageText, '\n')).join('\n'));

const hook = require(path);
const main = {};
let offline, deny, guard;
const events = {};
await hook.default({
  page: {
    context: () => ({
      setOffline: async value => { offline = value; },
      route: async (pattern, handler) => { assert.equal(pattern, '**/*'); deny = handler; },
    }),
    route: async (pattern, handler) => { assert.equal(pattern, '**/*'); guard = handler; },
    mainFrame: () => main,
    on: (name, handler) => { events[name] = handler; },
  },
});
assert.equal(offline, true);
assert.equal(await deny({ abort: reason => reason }), 'blockedbyclient');
assert.equal(events.popup({ close: () => true }), true);
assert.equal(events.download({ cancel: () => true }), true);

const url = 'https://example.org/reviewed';
const request = (overrides = {}) => guard({
  request: () => ({
    url: () => url, method: () => 'GET', isNavigationRequest: () => true,
    resourceType: () => 'document', frame: () => main, redirectedFrom: () => null,
    ...overrides,
  }),
  abort: reason => reason,
  fulfill: result => result,
});
assert.equal(await request(), 'blockedbyclient');
writeFileSync(join(dirname(path), 'view.json'), JSON.stringify({ url, body: 'Reviewed only' }));
const approved = await request();
assert.equal(approved.status, 200);
assert.equal(approved.body, 'Reviewed only');
assert.match(approved.headers['Content-Security-Policy'], /default-src 'none'/);
for (const change of [
  { method: () => 'POST' }, { resourceType: () => 'image' },
  { frame: () => ({}) }, { isNavigationRequest: () => false },
  { redirectedFrom: () => ({}) }, { url: () => 'http://127.0.0.1/' },
  { url: () => 'file:///mock' }, { url: () => 'https://example.org/other' },
  { url: () => 'https://another.example.org/reviewed' },
]) assert.equal(await request(change), 'blockedbyclient');
