import test from 'node:test';
import assert from 'node:assert/strict';
import fs from 'node:fs';
import path from 'node:path';
import { apply, buildToolDefinitions } from '../src/dsh-plugin.mjs';
import { completion, jsonExpert, makeExpert, makeWorkspace, stringSchema } from './helpers.mjs';

const REPO = path.resolve(import.meta.dirname, '..');

function fixture(t) {
  const trainable = makeExpert('trainee', {
    adapter: { kind: 'lora', file: 'adapters/t.gguf', servedModel: 'served-trainee' },
    training: {
      dataset: 'dataset.jsonl',
      rank: 4,
      alpha: 8,
      modules: ['attn_q'],
      epochs: 1,
      learningRate: 0.0001,
      contextSize: 128,
      batchSize: 32,
      seed: 1,
      valRatio: 0.25,
      splitSeed: 'plugin-test',
    },
  });
  const root = makeWorkspace(t, {
    config: {
      schema: 'smf.workspace.v1',
      name: 'plugin-test',
      base: { model: 'base.gguf', endpoint: 'http://127.0.0.1:1/v1', contextTokens: 512, requestTimeoutMs: 1000 },
      routing: { fallback: 'reject' },
      limits: { maxInputChars: 1000, maxOutputTokens: 64, maxTags: 8 },
      expertsDir: 'experts',
    },
    experts: [
      { descriptor: jsonExpert('answer', stringSchema, { when: { intents: ['answer'] } }) },
      { descriptor: trainable },
    ],
  });
  fs.writeFileSync(
    path.join(root, 'experts', 'trainee', 'dataset.jsonl'),
    ['a', 'b', 'c', 'd'].map((letter) => JSON.stringify({ id: letter, input: `input ${letter}`, output: { label: letter } })).join('\n') + '\n',
  );
  return root;
}

function fakeFetch(calls) {
  return async (_url, options) => {
    const body = JSON.parse(options.body);
    calls.push(body);
    return new Response(JSON.stringify(completion('{"answer":"plugin-ok"}')), { status: 200, headers: { 'content-type': 'application/json' } });
  };
}

test('DSH bundle manifest, locale, icon, and patch are present and versioned for this runtime', () => {
  const pkg = JSON.parse(fs.readFileSync(path.join(REPO, 'package.json'), 'utf8'));
  assert.equal(pkg.version, '0.2.0');
  assert.equal(pkg.dsh.bundle.patch, './cordis.patch.yml');
  assert.equal(pkg.engines.dsh, '^0.4.0-rc.1');
  assert.equal(pkg.dependencies, undefined);
  assert.ok(pkg.files.includes('cordis.patch.yml'));
  assert.ok(pkg.files.includes('locale'));
  assert.ok(pkg.files.includes('icon.svg'));
  assert.ok(pkg.files.includes('training'));
  assert.ok(pkg.files.includes('benchmarks'));
  assert.equal(pkg.repository.url, 'git+https://github.com/DSM93721/small-model-foundry.git');
  const patch = fs.readFileSync(path.join(REPO, 'cordis.patch.yml'), 'utf8');
  assert.match(patch, /id: tool-small-model-foundry/);
  assert.match(patch, /name: '\.\/src\/dsh-plugin\.mjs'/);
  const icon = fs.readFileSync(path.join(REPO, 'icon.svg'), 'utf8');
  assert.match(icon, /<svg[\s\S]*Small Model Foundry/);
  assert.ok(fs.statSync(path.join(REPO, 'icon.svg')).size < 256 * 1024);
  for (const locale of ['en', 'zh']) {
    const meta = JSON.parse(fs.readFileSync(path.join(REPO, 'locale', `${locale}.json`), 'utf8')).meta;
    assert.ok(meta.title && meta.description && meta.detail);
    assert.equal(fs.existsSync(path.join(REPO, meta.detail)), true);
  }
});

test('apply registers four Host tools and returns a cleanup disposer', (t) => {
  const root = fixture(t);
  const registered = [];
  let disposed = 0;
  const ctx = {
    tools: { register(definition) { registered.push(definition); return () => { disposed += 1; }; } },
    effect(fn) { this.cleanup = fn(); },
  };
  const cleanup = apply(ctx, { workspace: root });
  assert.deepEqual(registered.map((tool) => tool.name), ['smf_experts', 'smf_route', 'smf_call', 'smf_train']);
  for (const tool of registered) {
    assert.equal(tool.host, 'bound');
    assert.equal(tool.parameters.additionalProperties, false);
    assert.equal(typeof tool.execute, 'function');
    assert.equal(typeof tool.output.render, 'function');
  }
  assert.equal(registered.find((tool) => tool.name === 'smf_call').isConcurrencySafe({}), false);
  assert.equal(registered.find((tool) => tool.name === 'smf_train').isConcurrencySafe({ run: false }), false);
  assert.equal(registered.find((tool) => tool.name === 'smf_train').isConcurrencySafe({ run: true }), false);
  cleanup();
  assert.equal(disposed, 4);
  ctx.cleanup();
  assert.equal(disposed, 8);
});

test('smf_experts and smf_route describe the workspace without inference', async (t) => {
  const root = fixture(t);
  const calls = [];
  const tools = buildToolDefinitions({ config: { workspace: root }, env: {}, fetchImpl: fakeFetch(calls) });
  const byName = new Map(tools.map((tool) => [tool.name, tool]));
  const listed = await byName.get('smf_experts').execute({}, {});
  assert.equal(listed.counts.total, 2);
  assert.equal(listed.counts.routable, 1);
  assert.equal(listed.counts.adapterReady, 1);
  const trainee = listed.experts.find((expert) => expert.id === 'trainee');
  assert.equal(trainee.trainable, true);
  assert.equal(trainee.adapterReady, false);
  assert.equal(trainee.adapterError.code, 'ADAPTER_FILE_MISSING');
  assert.match(listed.howToDelegate, /smf_call/);
  assert.equal(JSON.parse(listed.text).counts.total, 2);
  const routed = await byName.get('smf_route').execute({ intent: 'answer', input: 'hello' }, {});
  assert.equal(routed.route.expertId, 'answer');
  assert.equal(routed.route.mode, 'condition');
  assert.equal(calls.length, 0, 'routing and listing must not call the model');
  await assert.rejects(() => byName.get('smf_route').execute({ input: 'no match' }, {}), (error) => error.code === 'NO_ROUTE');
  assert.equal(byName.get('smf_route').output.render({}, routed)[0].text, routed.text);
});

test('smf_call routes, calls the configured endpoint, validates, and hashes traces', async (t) => {
  const root = fixture(t);
  const calls = [];
  const tools = buildToolDefinitions({ config: { workspace: root }, env: {}, fetchImpl: fakeFetch(calls) });
  const call = tools.find((tool) => tool.name === 'smf_call');
  const result = await call.execute({ intent: 'answer', input: 'hello' }, {});
  assert.equal(result.route.expertId, 'answer');
  assert.equal(result.result.value.answer, 'plugin-ok');
  assert.equal(calls.length, 1);
  assert.equal(calls[0].model, 'base.gguf');
  const traceFile = path.join(root, '.smf', 'traces.jsonl');
  const trace = JSON.parse(fs.readFileSync(traceFile, 'utf8').trim());
  assert.equal(trace.op, 'dsh_call');
  assert.equal(trace.ok, true);
  assert.equal(trace.route.expertId, 'answer');
  assert.equal(typeof trace.contentSha256, 'string');
  assert.equal('content' in trace, false);
  await assert.rejects(() => call.execute({ intent: 'answer' }, {}), (error) => error.code === 'INPUT_REQUIRED');
  await assert.rejects(() => call.execute({ intent: 'answer', input: 'x', extra: true }, {}), (error) => error.code === 'INVALID_REQUEST');
});

test('smf_call forwards host cancellation to an in-flight endpoint request', async (t) => {
  const root = fixture(t);
  let started;
  const reachedEndpoint = new Promise((resolve) => { started = resolve; });
  const fetchImpl = async (_url, options) => {
    started();
    return new Promise((_resolve, reject) => {
      options.signal.addEventListener('abort', () => reject(options.signal.reason), { once: true });
    });
  };
  const tools = buildToolDefinitions({ config: { workspace: root }, env: {}, fetchImpl });
  const call = tools.find((tool) => tool.name === 'smf_call');
  const controller = new AbortController();
  const pending = call.execute({ intent: 'answer', input: 'hello' }, { signal: controller.signal });
  await reachedEndpoint;
  controller.abort();
  await assert.rejects(pending, (error) => error.code === 'ABORTED');
  const trace = JSON.parse(fs.readFileSync(path.join(root, '.smf', 'traces.jsonl'), 'utf8').trim());
  assert.equal(trace.ok, false);
  assert.equal(trace.errorCode, 'ABORTED');
});

test('smf_train returns an auditable plan and validates its arguments', async (t) => {
  const root = fixture(t);
  const tools = buildToolDefinitions({ config: { workspace: root }, env: {} });
  const train = tools.find((tool) => tool.name === 'smf_train');
  const planned = await train.execute({ expert: 'trainee' }, {});
  assert.equal(planned.run, false);
  assert.equal(planned.plan.schema, 'smf.training-plan.v1');
  assert.equal(planned.plan.expertId, 'trainee');
  assert.equal(fs.existsSync(path.join(root, '.smf', 'datasets', 'trainee', 'train.jsonl')), true);
  assert.equal(planned.plan.placeholdersUsed.includes('output'), true);
  await assert.rejects(() => train.execute({ expert: 'trainee', run: 'yes' }, {}), (error) => error.code === 'INVALID_REQUEST');
  await assert.rejects(() => train.execute({ expert: 'trainee', unexpected: 1 }, {}), (error) => error.code === 'INVALID_REQUEST');
  await assert.rejects(() => train.execute({ expert: 'answer' }, {}), (error) => error.code === 'TRAINING_NOT_CONFIGURED');
});
