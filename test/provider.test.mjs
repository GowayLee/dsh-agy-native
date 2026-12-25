// Wave 3: the native-style provider surface (models[] whitelist and order, per-model context window,
// default reasoning level, sticky pinning, `llm/models-updated`) and the honest TokenUsage contract,
// all offline against the fake agy. The last test wires the real plugin into a real Cordis Context
// with the real LlmRuntime.
import test from 'node:test';
import assert from 'node:assert/strict';
import fs from 'node:fs';
import os from 'node:os';
import path from 'node:path';
import { fileURLToPath } from 'node:url';
import { Context } from '@deepseek-ai/cordis';
import LlmRuntime from '@deepseek-ai/dsh-llm';
import agyPlugin, { AgyAcpAdapter } from '../dist/index.js';
import { AgyModelCatalog, familyIdOf, resolveAgyAcpConfig } from '../dist/core.js';

const __dirname = path.dirname(fileURLToPath(import.meta.url));
const FAKE_AGY_PATH = path.join(__dirname, 'fixtures', 'fake-agy.mjs');
fs.chmodSync(FAKE_AGY_PATH, 0o755);

const SUITE_AGY_STATE_DIR = fs.mkdtempSync(path.join(os.tmpdir(), 'agy-provider-state-'));
const ORIG_AGY_STATE_DIR = process.env.AGY_STATE_DIR;
process.env.AGY_STATE_DIR = SUITE_AGY_STATE_DIR;
// Safety net: an adapter constructed without an explicit path resolves AGY_BIN, so no test in this
// file can ever spawn the real `agy` against the user's ~/.gemini.
const ORIG_AGY_BIN = process.env.AGY_BIN;
process.env.AGY_BIN = FAKE_AGY_PATH;
test.after(() => {
  if (ORIG_AGY_STATE_DIR === undefined) delete process.env.AGY_STATE_DIR;
  else process.env.AGY_STATE_DIR = ORIG_AGY_STATE_DIR;
  if (ORIG_AGY_BIN === undefined) delete process.env.AGY_BIN;
  else process.env.AGY_BIN = ORIG_AGY_BIN;
  fs.rmSync(SUITE_AGY_STATE_DIR, { recursive: true, force: true });
});

/** What a fake `session/new` advertises (its `catalog.json`), in agy's own discovery order. */
const RAW_CATALOG = [
  { modelId: 'gemini-4-neon-low', name: 'Gemini 4 Neon (Low)' },
  { modelId: 'gemini-4-neon-medium', name: 'Gemini 4 Neon (Medium)' },
  { modelId: 'gemini-4-neon-high', name: 'Gemini 4 Neon (High)' },
  { modelId: 'gemini-4-neon-xhigh', name: 'Gemini 4 Neon (XHigh)' },
  { modelId: 'gemini-helium-low', name: 'Gemini 4 Helium (Low)' },
  { modelId: 'gemini-helium-medium', name: 'Gemini 4 Helium (Medium)' },
  { modelId: 'gemini-helium-high', name: 'Gemini 4 Helium (High)' },
  { modelId: 'gemini-4-carbon-medium', name: 'Gemini 4 Carbon (Medium)' },
  { modelId: 'gemini-4-carbon-high', name: 'Gemini 4 Carbon (High)' },
  { modelId: 'claude-sonnet-5.5', name: 'Claude Sonnet 5.5' },
  { modelId: 'gemini-pro-orchestrator', name: 'Orchestrator (Carbon)' },
];
const POLICY = (overrides) => ({ models: [], maxContextWindow: 500_000, ...overrides });
const ids = (infos) => infos.map((m) => m.id);
const windowOf = (catalog, model) => catalog.toResolvedModelInfo('agy-acp', model).context.contextWindow;
const defaultEffortOf = (catalog, model) => catalog.toResolvedModelInfo('agy-acp', model).reasoning?.defaultEffort;

function capturingLogger() {
  const logs = [];
  return {
    logs,
    logger: {
      info: (m) => logs.push(['info', String(m)]),
      warn: (m) => logs.push(['warn', String(m)]),
      error: (m) => logs.push(['error', String(m)]),
    },
  };
}

/** A fake working directory whose `catalog.json` decides what the next `session/new` advertises. */
function fakeWorkingDir(t, rawModels = RAW_CATALOG) {
  const dir = fs.mkdtempSync(path.join(os.tmpdir(), 'agy-provider-cwd-'));
  t.after(() => fs.rmSync(dir, { recursive: true, force: true }));
  const writeCatalog = (models) => fs.writeFileSync(path.join(dir, 'catalog.json'), JSON.stringify(models));
  writeCatalog(rawModels);
  return { dir, writeCatalog, rpc: () => (fs.existsSync(path.join(dir, 'rpc.log')) ? fs.readFileSync(path.join(dir, 'rpc.log'), 'utf8') : '') };
}

const user = (text) => ({ id: 'u', role: 'user', content: [{ type: 'text', text }], source: { kind: 'user' } });
async function collect(iterable) {
  const chunks = [];
  for await (const chunk of iterable) chunks.push(chunk);
  return chunks;
}
const finishOf = (chunks) => chunks.find((c) => c.type === 'finish');

test('models[] is a whitelist and an order table for listModels(); empty exposes everything agy advertised', () => {
  const all = new AgyModelCatalog({ getPolicy: () => POLICY() });
  all.update(RAW_CATALOG, { name: 'Google AI Ultra' });
  assert.deepEqual(ids(all.toLlmModelInfos('agy-acp')), [
    'gemini-4-neon', 'gemini-helium', 'gemini-4-carbon', 'claude-sonnet-5.5', 'gemini-pro-orchestrator',
  ]);

  const pinned = new AgyModelCatalog({
    getPolicy: () => POLICY({ models: [{ id: 'gemini-4-carbon' }, { id: 'gemini-pro-orchestrator' }, { id: 'gemini-4-neon' }] }),
  });
  pinned.update(RAW_CATALOG);
  assert.deepEqual(ids(pinned.toLlmModelInfos('agy-acp')), ['gemini-4-carbon', 'gemini-pro-orchestrator', 'gemini-4-neon']);
  // Routing never consults the whitelist: hidden families still resolve to their raw IDs and full metadata.
  assert.equal(pinned.resolveRawModelId('gemini-helium', 'high'), 'gemini-helium-high');
  assert.deepEqual(
    pinned.toResolvedModelInfo('agy-acp', 'gemini-helium').reasoning.efforts.map((e) => e.id),
    ['low', 'medium', 'high'],
  );

  // The policy is read live: an edit applies on the next listing and is announced exactly once per change.
  let policy = POLICY({ models: [{ id: 'gemini-helium' }] });
  let changes = 0;
  const live = new AgyModelCatalog({ getPolicy: () => policy, onChange: () => { changes += 1; } });
  live.update(RAW_CATALOG);
  assert.equal(changes, 1, 'the first catalog is a change');
  policy = POLICY({ models: [{ id: 'gemini-helium' }, { id: 'gemini-4-carbon' }] });
  assert.equal(live.refresh(), true);
  assert.equal(changes, 2);
  assert.deepEqual(ids(live.toLlmModelInfos('agy-acp')), ['gemini-helium', 'gemini-4-carbon']);
  assert.equal(live.refresh(), false, 'an unchanged catalog is not announced again');
  assert.equal(changes, 2);

  // Routing re-reads the policy too: a hot default-level edit applies to the next raw-ID decision.
  let routingPolicy = POLICY({ models: [{ id: 'gemini-4-neon', reasoning: 'xhigh' }] });
  const hot = new AgyModelCatalog({ getPolicy: () => routingPolicy });
  hot.update(RAW_CATALOG);
  assert.equal(hot.resolveRawModelId('gemini-4-neon'), 'gemini-4-neon-xhigh');
  routingPolicy = POLICY({ models: [{ id: 'gemini-4-neon', reasoning: 'low' }] });
  assert.equal(hot.resolveRawModelId('gemini-4-neon'), 'gemini-4-neon-low');

  // Rows need a usable ID; a family listed twice is exposed once at its first position; junk fields are dropped.
  assert.deepEqual(
    resolveAgyAcpConfig({
      models: [
        { id: ' gemini-4-neon ', contextWindow: 700_000.4, reasoning: 'xhigh' },
        { id: 'gemini-4-neon' },
        { id: '', contextWindow: 1 },
        { contextWindow: 5 },
        { id: 'x', contextWindow: -5, reasoning: 'max' },
      ],
    }).models,
    [{ id: 'gemini-4-neon', contextWindow: 700_000, reasoning: 'xhigh' }, { id: 'x' }],
  );
  assert.deepEqual(resolveAgyAcpConfig({}).models, []);
  assert.equal(resolveAgyAcpConfig({ reasoning: 'ultra' }).reasoning, undefined);
  assert.equal(resolveAgyAcpConfig({ reasoning: 'low' }).reasoning, 'low');
});

test('models[].contextWindow is absolute (above or below the cap); unlisted models take min(raw, maxContextWindow), and 0 uncaps', () => {
  let cap = 500_000;
  const catalog = new AgyModelCatalog({
    getPolicy: () => POLICY({
      maxContextWindow: cap,
      models: [{ id: 'gemini-4-neon', contextWindow: 700_000 }, { id: 'gemini-helium', contextWindow: 200_000 }],
    }),
  });
  catalog.update(RAW_CATALOG);
  assert.equal(windowOf(catalog, 'gemini-4-neon'), 700_000, 'above the cap');
  assert.equal(windowOf(catalog, 'gemini-helium'), 200_000, 'below the cap');
  assert.equal(windowOf(catalog, 'gemini-4-carbon'), 500_000, 'gemini raw 1M capped');
  assert.equal(windowOf(catalog, 'claude-sonnet-5.5'), 200_000, 'claude raw 200k under the cap');
  assert.equal(windowOf(catalog, 'gemini-4-neon-xhigh'), 700_000, 'a raw-ID route takes the family rule');

  cap = 0; // read live, like a volatile config edit
  assert.equal(windowOf(catalog, 'gemini-4-carbon'), 1_048_576);
  assert.equal(windowOf(catalog, 'gemini-4-neon'), 700_000, 'absolute windows ignore the cap');
  assert.equal(resolveAgyAcpConfig({ maxContextWindow: 0 }).maxContextWindow, 0);
  assert.equal(resolveAgyAcpConfig({}).maxContextWindow, 500_000);
});

test('default reasoning: models[].reasoning beats the route level, which beats the family default; a level the family lacks falls back and still passes dsh-llm validation', async (t) => {
  const { logs, logger } = capturingLogger();
  const catalog = new AgyModelCatalog({
    logger,
    getPolicy: () => POLICY({
      reasoning: 'low',
      models: [{ id: 'gemini-4-neon', reasoning: 'xhigh' }, { id: 'gemini-helium', reasoning: 'xhigh' }],
    }),
  });
  catalog.update(RAW_CATALOG);
  assert.equal(defaultEffortOf(catalog, 'gemini-4-neon'), 'xhigh', 'the row wins over the route level');
  assert.equal(defaultEffortOf(catalog, 'gemini-helium'), 'medium', 'helium has no xhigh (nor low): its own default');
  assert.equal(defaultEffortOf(catalog, 'gemini-4-carbon'), 'medium', 'carbon has no low: its own default');
  const heliumWarns = () => logs.filter(([, msg]) => msg === "catalog: 'gemini-helium' offers no 'xhigh' reasoning level; its default stays 'medium'").length;
  assert.equal(heliumWarns(), 1, "the row's ignored level is explained");
  assert.ok(
    !logs.some(([, msg]) => msg.includes("'gemini-4-carbon' offers no 'low'")),
    'a route-level level a family lacks falls back silently',
  );
  catalog.update(RAW_CATALOG);
  assert.equal(heliumWarns(), 1, 'the same ignored level is not re-logged on every probe');

  const routed = new AgyModelCatalog({ getPolicy: () => POLICY({ reasoning: 'high' }) });
  routed.update(RAW_CATALOG);
  assert.equal(defaultEffortOf(routed, 'gemini-helium'), 'high', 'the route level applies where the family offers it');
  assert.equal(defaultEffortOf(routed, 'gemini-4-carbon'), 'high');

  // The real LlmRuntime rejects a defaultEffort outside the family's efforts (INVALID_MODEL_REASONING)
  // and a requested level the family lacks (UNSUPPORTED_REASONING_EFFORT); the configured defaults
  // above pass through the real adapter → catalog chain (the fake agy advertises RAW_CATALOG).
  const root = new Context();
  new LlmRuntime(root);
  const work = fakeWorkingDir(t);
  const adapter = new AgyAcpAdapter({
    cacheDir: work.dir,
    getConfig: () => resolveAgyAcpConfig({
      agyPath: FAKE_AGY_PATH,
      workingDirectory: work.dir,
      reasoning: 'low',
      models: [{ id: 'gemini-4-neon', reasoning: 'xhigh' }, { id: 'gemini-helium', reasoning: 'xhigh' }],
    }),
  });
  const dispose = root.llm.registerAdapter(['agy-acp'], adapter);
  try {
    for (const model of ['gemini-4-neon', 'gemini-helium', 'gemini-4-carbon', 'claude-sonnet-5.5']) {
      const info = await root.llm.resolveModelInfo('agy-acp', model);
      assert.equal(info.reasoning?.defaultEffort, defaultEffortOf(catalog, model), model);
    }
  } finally {
    dispose();
    await adapter.dispose();
  }
});

test('a whitelisted family missing from one probe stays listed from the previous catalog with a warning, never as a provider error', async (t) => {
  const work = fakeWorkingDir(t);
  const { logs, logger } = capturingLogger();
  const cfg = resolveAgyAcpConfig({
    agyPath: FAKE_AGY_PATH,
    workingDirectory: work.dir,
    models: [{ id: 'gemini-4-neon' }, { id: 'gemini-helium' }],
  });
  let changes = 0;
  const catalogErrors = [];
  const adapter = new AgyAcpAdapter({
    getConfig: () => cfg,
    cacheDir: work.dir,
    logger,
    onCatalogChanged: () => { changes += 1; },
    onCatalogError: (error) => catalogErrors.push(error),
  });
  try {
    assert.deepEqual(ids(await adapter.listModels('agy-acp')), ['gemini-4-neon', 'gemini-helium']);
    assert.equal(changes, 1, 'the probe announced the catalog');

    // The next `session/new` advertises no neon at all.
    work.writeCatalog(RAW_CATALOG.filter((m) => !m.modelId.startsWith('gemini-4-neon')));
    const chunks = await collect(adapter.stream({ provider: 'agy-acp', model: 'gemini-helium', messages: [user('hello')], tools: [] }));
    assert.equal(finishOf(chunks).reason.kind, 'stop');
    assert.deepEqual(ids(await adapter.listModels('agy-acp')), ['gemini-4-neon', 'gemini-helium'], 'neon stays listed');
    assert.equal(changes, 1, 'an unchanged exposed list is not re-announced');
    assert.ok(
      logs.some(([, msg]) => msg === "catalog: models[] family 'gemini-4-neon' is missing from this agy catalog probe; kept from the previous catalog"),
    );
    assert.deepEqual(catalogErrors.filter(Boolean), [], 'a flapping probe is not a provider error');
    // The disk cache carries the pinned family across a restart.
    const reloaded = new AgyModelCatalog({ cacheDir: work.dir, getPolicy: () => POLICY({ models: cfg.models }) });
    assert.ok(reloaded.snapshot.rawModels.some((m) => m.modelId === 'gemini-4-neon-low'));

    // A family agy never advertised is named in the log and simply not listed.
    const unknown = new AgyModelCatalog({ cacheDir: work.dir, logger, getPolicy: () => POLICY({ models: [{ id: 'gemini-9-figment' }] }) });
    unknown.update(RAW_CATALOG);
    assert.deepEqual(ids(unknown.toLlmModelInfos('agy-acp')), []);
    assert.ok(logs.some(([, msg]) => msg === "catalog: models[] lists 'gemini-9-figment', which agy has not advertised"));
  } finally {
    await adapter.dispose();
  }
});

test('a whitelisted family that shrinks to one reasoning level in a probe keeps its family ID and every level from the previous catalog', async (t) => {
  const work = fakeWorkingDir(t);
  const { logs, logger } = capturingLogger();
  const cfg = resolveAgyAcpConfig({
    agyPath: FAKE_AGY_PATH,
    workingDirectory: work.dir,
    models: [{ id: 'gemini-4-carbon' }, { id: 'gemini-4-neon' }],
  });
  const catalogErrors = [];
  const adapter = new AgyAcpAdapter({ getConfig: () => cfg, cacheDir: work.dir, logger, onCatalogError: (error) => catalogErrors.push(error) });
  try {
    assert.deepEqual(ids(await adapter.listModels('agy-acp')), ['gemini-4-carbon', 'gemini-4-neon']);
    // The next probe lists carbon as a single variant and drops neon entirely.
    work.writeCatalog([{ modelId: 'gemini-4-carbon-medium', name: 'Gemini 4 Carbon (Medium)' }]);
    const chunks = await collect(adapter.stream({
      provider: 'agy-acp',
      model: 'gemini-4-carbon',
      reasoningEffort: 'high',
      messages: [user('hello')],
      tools: [],
    }));
    assert.equal(finishOf(chunks).reason.kind, 'stop', 'the level the probe omitted still routes');
    assert.deepEqual(ids(await adapter.listModels('agy-acp')), ['gemini-4-carbon', 'gemini-4-neon']);
    assert.deepEqual(
      adapter.catalog.toResolvedModelInfo('agy-acp', 'gemini-4-carbon').reasoning.efforts.map((e) => e.id),
      ['medium', 'high'],
      'the family did not collapse into a standalone single-variant model',
    );
    assert.ok(
      logs.some(([, msg]) => msg === "catalog: models[] family 'gemini-4-carbon' came back with fewer reasoning levels in this agy catalog probe; kept from the previous catalog: gemini-4-carbon-high"),
    );
    assert.ok(
      logs.some(([, msg]) => msg === "catalog: models[] family 'gemini-4-neon' is missing from this agy catalog probe; kept from the previous catalog"),
    );
    assert.deepEqual(catalogErrors.filter(Boolean), []);
    // The complete family, not the shrunken probe, is what the disk cache keeps.
    const cached = JSON.parse(fs.readFileSync(path.join(work.dir, 'dsh-agy-native-catalog.json'), 'utf8'));
    assert.deepEqual(
      cached.rawModels.map((m) => m.modelId).filter((id) => id.startsWith('gemini-4-carbon')),
      ['gemini-4-carbon-medium', 'gemini-4-carbon-high'],
    );
  } finally {
    await adapter.dispose();
  }
});

test('resolveModel() and stream() keep serving a model the whitelist hides', async (t) => {
  const work = fakeWorkingDir(t);
  const cfg = resolveAgyAcpConfig({ agyPath: FAKE_AGY_PATH, workingDirectory: work.dir, models: [{ id: 'gemini-helium' }] });
  const adapter = new AgyAcpAdapter({ getConfig: () => cfg, cacheDir: work.dir });
  try {
    assert.deepEqual(ids(await adapter.listModels('agy-acp')), ['gemini-helium']);
    const resolved = await adapter.resolveModel('agy-acp', 'gemini-4-carbon');
    assert.deepEqual(resolved.reasoning.efforts.map((e) => e.id), ['medium', 'high']);
    assert.equal(resolved.reasoning.defaultEffort, 'medium');
    assert.equal(resolved.context.contextWindow, 500_000);
    const chunks = await collect(adapter.stream({
      provider: 'agy-acp',
      model: 'gemini-4-carbon',
      reasoningEffort: 'high',
      sessionId: 'dsh-existing',
      messages: [user('hello')],
      tools: [],
    }));
    assert.equal(finishOf(chunks).reason.kind, 'stop');
    assert.match(work.rpc(), /session\/set_model:gemini-4-carbon-high\n/);
    const text = chunks.find((c) => c.type === 'block-end' && c.block.type === 'text').block.text;
    assert.match(text, /Model=gemini-4-carbon-high/);
  } finally {
    await adapter.dispose();
  }
});

test('recordContextWindow of a non-default effort variant writes the family window', () => {
  assert.equal(familyIdOf('gemini-4-neon-xhigh'), 'gemini-4-neon');
  assert.equal(familyIdOf('gemini-pro-orchestrator'), 'gemini-pro-orchestrator');
  let cap = 0;
  const catalog = new AgyModelCatalog({ getPolicy: () => POLICY({ maxContextWindow: cap }) });
  catalog.update(RAW_CATALOG);
  assert.equal(windowOf(catalog, 'gemini-4-neon'), 1_048_576, 'gemini default until agy reports a size');
  catalog.recordContextWindow('gemini-4-neon-xhigh', 900_000);
  assert.equal(windowOf(catalog, 'gemini-4-neon'), 900_000, 'the family sees the window its xhigh variant reported');
  assert.equal(windowOf(catalog, 'gemini-4-carbon'), 1_048_576, 'other families are untouched');
  catalog.recordContextWindow('gemini-4-neon-high', 800_000);
  assert.equal(windowOf(catalog, 'gemini-4-neon-low'), 800_000, 'a raw-ID route takes the window another variant of its family reported');
  cap = 500_000;
  assert.equal(windowOf(catalog, 'gemini-4-neon'), 500_000);
});

test('TokenUsage: the window announcement reports nothing and one model step reports exactly its turnUsage, turn after turn', async (t) => {
  const work = fakeWorkingDir(t);
  const cfg = resolveAgyAcpConfig({ agyPath: FAKE_AGY_PATH, workingDirectory: work.dir });
  const adapter = new AgyAcpAdapter({ getConfig: () => cfg, cacheDir: work.dir });
  const expected = { inputTokens: 1000, outputTokens: 50, totalTokens: 1450, cacheReadTokens: 400, cacheWriteTokens: 0, reasoningTokens: 15 };
  try {
    // The fake sends `{used: 0}` (no turnUsage), then one frame carrying the whole turn, then the same
    // total as PromptResponse.usage: one chunk, equal to the wire, no remainder. The multi-step contract
    // (per-step differences summing to the running total) lives in adapter-mock.test.mjs.
    const first = await collect(adapter.stream({ provider: 'agy-acp', model: 'gemini-4-carbon', sessionId: 'dsh-usage', messages: [user('hello')], tools: [] }));
    assert.deepEqual(first.filter((c) => c.type === 'usage').map((c) => c.usage), [expected]);
    // A second turn on the warm session reports what agy sends now, not a remembered "cache baseline".
    const second = await collect(adapter.stream({
      provider: 'agy-acp',
      model: 'gemini-4-carbon',
      sessionId: 'dsh-usage',
      messages: [user('hello'), {
        id: 'a',
        role: 'assistant',
        content: first.filter((c) => c.type === 'block-end').map((c) => c.block),
        source: { provider: 'agy-acp', model: 'gemini-4-carbon', replayState: finishOf(first).replayState },
      }, user('again')],
      tools: [],
    }));
    assert.deepEqual(second.filter((c) => c.type === 'usage').map((c) => c.usage), [expected]);
  } finally {
    await adapter.dispose();
  }
});

test('catalog changes reach DSH as llm/models-updated through the real plugin, Cordis and LlmRuntime', async (t) => {
  const work = fakeWorkingDir(t);
  const home = fs.mkdtempSync(path.join(os.tmpdir(), 'agy-provider-home-'));
  t.after(() => fs.rmSync(home, { recursive: true, force: true }));
  const root = new Context();
  root.provide('dshHomePath', (...parts) => path.join(home, ...parts));
  new LlmRuntime(root);
  const updates = [];
  root.on('llm/models-updated', (provider) => updates.push(provider));

  // The plugin's own Config schema parses the rows (table role, volatile fields) exactly as the
  // settings page would hand them over.
  const fiber = root.plugin(agyPlugin, {
    agyPath: FAKE_AGY_PATH,
    workingDirectory: work.dir,
    maxContextWindow: 0,
    models: [{ id: 'gemini-4-carbon' }, { id: 'claude-sonnet-5.5', reasoning: 'high' }],
  });
  await fiber.await();
  t.after(() => fiber.dispose());

  assert.deepEqual(ids(await root.llm.listModels('agy-acp')), ['gemini-4-carbon', 'claude-sonnet-5.5']);
  assert.deepEqual(updates, ['agy-acp'], 'the probe announced the catalog');
  assert.equal((await root.llm.resolveModelInfo('agy-acp', 'claude-sonnet-5.5')).context.contextWindow, 200_000);

  // A turn's `usage_update.size` is 1M: the standalone claude entry's window changes under the
  // uncapped policy, which is an exposed-catalog change and is announced again.
  const chunks = await collect(root.llm.stream({
    provider: 'agy-acp',
    model: 'claude-sonnet-5.5',
    messages: [user('hello')],
    tools: [],
  }));
  assert.equal(finishOf(chunks).reason.kind, 'stop');
  assert.equal((await root.llm.resolveModelInfo('agy-acp', 'claude-sonnet-5.5')).context.contextWindow, 1_048_576);
  assert.deepEqual(updates, ['agy-acp', 'agy-acp']);
  assert.deepEqual(ids(await root.llm.listModels('agy-acp')), ['gemini-4-carbon', 'claude-sonnet-5.5']);
  assert.ok(fs.existsSync(path.join(home, 'cache', 'dsh-agy-native', 'dsh-agy-native-catalog.json')), 'the catalog cache lives under the host cache path');
});
