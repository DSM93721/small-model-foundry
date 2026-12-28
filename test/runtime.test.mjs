import test from 'node:test';
import assert from 'node:assert/strict';
import fs from 'node:fs';
import path from 'node:path';
import { completion, jsonExpert, jsonResponse, makeExpert, makeWorkspace, stringSchema, startFakeModel } from './helpers.mjs';
import { callBase, callExpert, lockAdapter, verifyAdapterLock } from '../src/runtime.mjs';
import { loadWorkspace } from '../src/workspace.mjs';
import { appendTrace } from '../src/trace.mjs';
import { sha256 } from '../src/canonical.mjs';

const request = { intent: 'answer', input: 'Hello model', tags: [] };

test('callExpert sends shared-base chat parameters and validates JSON output', async (t) => {
  const root = makeWorkspace(t, { experts: [jsonExpert('answer', stringSchema, { when: { intents: ['answer'] } })] });
  const ws = loadWorkspace(root);
  const fake = await startFakeModel(() => jsonResponse('{"answer":"yes"}'));
  t.after(fake.close);
  const result = await callExpert({ ws, expert: ws.byId.get('answer'), request, endpoint: fake.endpoint, env: {} });
  assert.equal(result.value.answer, 'yes');
  assert.equal(result.servedModel, 'test-base-model.gguf');
  assert.equal(result.adapterApplied, false);
  assert.equal(fake.requests.length, 1);
  const body = fake.requests[0].body;
  assert.equal(body.model, 'test-base-model.gguf');
  assert.equal(body.temperature, 0);
  assert.equal(body.top_p, 1);
  assert.equal(body.seed, 0);
  assert.equal(body.max_tokens, 64);
  assert.equal(body.stream, false);
  assert.deepEqual(body.response_format, { type: 'json_object' });
  assert.deepEqual(body.messages, [
    { role: 'system', content: 'You are expert answer. Return one JSON object.' },
    { role: 'user', content: 'Hello model' },
  ]);
  assert.equal(body.apiKeyEnv, undefined);
});

test('README-style text prompts stay text and generic base has its own system', async (t) => {
  const root = makeWorkspace(t, { experts: [makeExpert('plain', { system: 'Be terse.' })] });
  const ws = loadWorkspace(root);
  const fake = await startFakeModel(() => jsonResponse('short'));
  t.after(fake.close);
  const expertResult = await callExpert({ ws, expert: ws.byId.get('plain'), request, endpoint: fake.endpoint, env: {} });
  assert.equal(expertResult.content, 'short');
  assert.equal('value' in expertResult, false);
  assert.equal('response_format' in fake.requests[0].body, false);
  const base = await callBase({ ws, request, endpoint: fake.endpoint, env: {} });
  assert.equal(base.kind, 'base');
  assert.match(fake.requests[1].body.messages[0].content, /helpful local assistant/);
  assert.equal(fake.requests[1].body.messages[1].content, 'Hello model');
});

test('JSON strictness and schema failures are explicit and side-effect free', async (t) => {
  const root = makeWorkspace(t, { experts: [jsonExpert('answer', stringSchema)] });
  const ws = loadWorkspace(root);
  const fake = await startFakeModel(() => jsonResponse('Here is the answer: {"answer": 7}'));
  t.after(fake.close);
  await assert.rejects(
    () => callExpert({ ws, expert: ws.byId.get('answer'), request, endpoint: fake.endpoint, env: {} }),
    (error) => error.code === 'MODEL_JSON_NOT_FOUND',
  );
  const goodJson = await startFakeModel(() => jsonResponse('{"answer": 7}'));
  t.after(goodJson.close);
  await assert.rejects(
    () => callExpert({ ws, expert: ws.byId.get('answer'), request, endpoint: goodJson.endpoint, env: {} }),
    (error) => error.code === 'OUTPUT_SCHEMA_MISMATCH' && error.details.errors.some((line) => line.includes('expected string')),
  );
});

test('fence extraction is opt-in for one fenced JSON block', async (t) => {
  const expert = jsonExpert('fenced', stringSchema, { response: { format: 'json', extract: 'fence', schema: stringSchema } });
  const root = makeWorkspace(t, { experts: [expert] });
  const ws = loadWorkspace(root);
  const fake = await startFakeModel(() => jsonResponse('```json\n{"answer":"ok"}\n```'));
  t.after(fake.close);
  const result = await callExpert({ ws, expert: ws.byId.get('fenced'), request, endpoint: fake.endpoint, env: {} });
  assert.equal(result.extractor, 'fence');
  assert.equal(result.value.answer, 'ok');
});

test('server errors are not retried and API keys are redacted from details', async (t) => {
  const root = makeWorkspace(t, { experts: [makeExpert('plain')] });
  const ws = loadWorkspace(root);
  ws.config.base.apiKeyEnv = 'SMF_TEST_KEY';
  const secret = 'not-a-real-secret-value-8391';
  const fake = await startFakeModel((entry) => ({
    status: 500,
    body: { error: { message: `bad key ${entry.headers.authorization}` } },
  }));
  t.after(fake.close);
  let caught;
  try {
    await callExpert({ ws, expert: ws.byId.get('plain'), request, endpoint: fake.endpoint, env: { SMF_TEST_KEY: secret } });
  } catch (error) {
    caught = error;
  }
  assert.equal(caught.code, 'MODEL_HTTP_ERROR');
  assert.equal(fake.requests.length, 1);
  assert.equal(fake.requests[0].headers.authorization, `Bearer ${secret}`);
  assert.equal(JSON.stringify(errorShape(caught)).includes(secret), false);
  assert.match(caught.details.body, /\[REDACTED\]/);
});

function errorShape(error) {
  return { code: error.code, message: error.message, details: error.details };
}

test('timeouts fail with MODEL_TIMEOUT instead of hanging', async (t) => {
  const root = makeWorkspace(t, { experts: [makeExpert('plain')] });
  const ws = loadWorkspace(root);
  const fake = await startFakeModel(() => ({ status: 200, body: completion('late'), delayMs: 200 }));
  t.after(fake.close);
  await assert.rejects(
    () => callExpert({ ws, expert: ws.byId.get('plain'), request, endpoint: fake.endpoint, env: {}, timeoutMs: 20 }),
    (error) => error.code === 'MODEL_TIMEOUT',
  );
});

test('malformed model envelopes fail closed with MODEL_BAD_RESPONSE', async (t) => {
  const root = makeWorkspace(t, { experts: [makeExpert('plain')] });
  const ws = loadWorkspace(root);
  const variants = [
    { body: {} },
    { body: { choices: [{ message: { content: '   ' } }] } },
    { body: { choices: [{ message: { content: ['not', 'a', 'string'] } }] } },
    { status: 200, body: 'this is not json' },
  ];
  let index = 0;
  const fake = await startFakeModel(() => variants[index++]);
  t.after(fake.close);
  for (let i = 0; i < variants.length; i += 1) {
    await assert.rejects(
      () => callExpert({ ws, expert: ws.byId.get('plain'), request, endpoint: fake.endpoint, env: {} }),
      (error) => error.code === 'MODEL_BAD_RESPONSE',
    );
  }
});

test('LoRA adapters require a matching lock and resolved served model', async (t) => {
  const lora = makeExpert('lora', {
    adapter: { kind: 'lora', file: 'adapters/a.gguf', servedModel: 'lora-alias' },
    system: 'Be a lora expert.',
  });
  const root = makeWorkspace(t, { experts: [lora] });
  let ws = loadWorkspace(root);
  const adapterFile = path.join(root, 'experts', 'lora', 'adapters', 'a.gguf');
  fs.mkdirSync(path.dirname(adapterFile), { recursive: true });
  await assert.rejects(() => callExpert({ ws, expert: ws.byId.get('lora'), request, endpoint: 'http://127.0.0.1:1/v1', env: {} }), (error) => error.code === 'ADAPTER_FILE_MISSING');
  fs.writeFileSync(adapterFile, 'fake-adapter-bytes');
  ws = loadWorkspace(root);
  await assert.rejects(() => callExpert({ ws, expert: ws.byId.get('lora'), request, endpoint: 'http://127.0.0.1:1/v1', env: {} }), (error) => error.code === 'ADAPTER_UNLOCKED');
  const lock = lockAdapter(ws, ws.byId.get('lora'), '2026-01-01T00:00:00.000Z');
  assert.equal(lock.expertId, 'lora');
  assert.equal(lock.file, 'adapters/a.gguf');
  assert.equal(lock.bytes, Buffer.byteLength('fake-adapter-bytes'));
  const fake = await startFakeModel(() => jsonResponse('locked'));
  t.after(fake.close);
  const result = await callExpert({ ws, expert: ws.byId.get('lora'), request, endpoint: fake.endpoint, env: {} });
  assert.equal(result.adapterApplied, true);
  assert.equal(result.servedModel, 'lora-alias');
  assert.equal(fake.requests[0].body.model, 'lora-alias');
  const promptOnly = await callExpert({ ws, expert: ws.byId.get('lora'), request, endpoint: fake.endpoint, env: {}, promptOnly: true });
  assert.equal(promptOnly.adapterApplied, false);
  assert.equal(promptOnly.servedModel, 'test-base-model.gguf');
  assert.equal(fake.requests[1].body.model, 'test-base-model.gguf');
  fs.writeFileSync(adapterFile, 'tampered-adapter-bytes');
  assert.throws(() => verifyAdapterLock(ws, ws.byId.get('lora')), (error) => error.code === 'ADAPTER_DIGEST_MISMATCH');
});

test('LoRA prompt-only evaluation works before an adapter file exists', async (t) => {
  const lora = makeExpert('lora', { adapter: { kind: 'lora', file: 'adapters/missing.gguf', servedModel: 'missing-alias' } });
  const root = makeWorkspace(t, { experts: [lora] });
  const ws = loadWorkspace(root);
  const fake = await startFakeModel(() => jsonResponse('prompt baseline'));
  t.after(fake.close);
  const result = await callExpert({ ws, expert: ws.byId.get('lora'), request, endpoint: fake.endpoint, env: {}, promptOnly: true });
  assert.equal(result.content, 'prompt baseline');
  assert.equal(fake.requests[0].body.model, 'test-base-model.gguf');
});

test('traces omit raw content by default and hash it for offline audit', (t) => {
  const root = makeWorkspace(t, { experts: [makeExpert('plain')] });
  const ws = loadWorkspace(root);
  const file = appendTrace(ws, { op: 'unit', ok: true, content: 'secret-ish output text', elapsedMs: 5 });
  const record = JSON.parse(fs.readFileSync(file, 'utf8').trim());
  assert.equal('content' in record, false);
  assert.equal(record.contentSha256, sha256('secret-ish output text'));
  assert.equal(record.op, 'unit');
  appendTrace(ws, { op: 'unit', ok: true, content: 'kept only when requested' }, { raw: true });
  const second = JSON.parse(fs.readFileSync(file, 'utf8').trim().split('\n')[1]);
  assert.equal(second.content, 'kept only when requested');
});
