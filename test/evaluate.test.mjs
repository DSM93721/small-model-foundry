import test from 'node:test';
import assert from 'node:assert/strict';
import { completion, jsonExpert, jsonResponse, makeExpert, makeWorkspace, stringSchema, startFakeModel } from './helpers.mjs';
import { gradeOutput, loadCases, runEvaluation } from '../src/evaluate.mjs';
import { loadWorkspace } from '../src/workspace.mjs';
import fs from 'node:fs';
import path from 'node:path';

test('grading supports partial JSON, exact arrays, contains, and notContains', () => {
  const plain = gradeOutput('{"answer":"ok","meta":{"x":1,"y":[1,2]},"extra":true}', {
    json: { answer: 'ok', meta: { x: 1, y: [1, 2] } },
    contains: ['"answer"'],
    notContains: ['FORBIDDEN'],
  });
  assert.equal(plain.passed, true);
  assert.equal(plain.checks.length, 3);
  assert.equal(gradeOutput('{"answer":"ok","meta":{"x":1,"y":[2,1]}}', { json: { meta: { y: [1, 2] } } }).passed, false);
  assert.equal(gradeOutput('{"answer":"bad"}', { json: { answer: 'ok' } }).passed, false);
  assert.equal(gradeOutput('prefix {"answer":"ok"}', { json: { answer: 'ok' } }).passed, true);
  assert.equal(gradeOutput('FORBIDDEN answer', { contains: ['FORBIDDEN'], notContains: ['answer'] }).passed, false);
  assert.equal(gradeOutput('', {}).passed, false);
});

test('case loader rejects labels leaking into requests and unknown expectations', () => {
  assert.throws(() => loadCases({ cases: [{ id: 'x', target: 'a', request: { expert: 'a', input: 'x' } }] }), /request.expert is forbidden/);
  assert.throws(() => loadCases({ cases: [{ id: 'x', target: 'a', request: { input: 'x' } }, { id: 'x', target: 'a', request: { input: 'y' } }] }), /duplicate case id/);
  assert.throws(() => loadCases({ cases: [{ id: 'x', target: 'a', request: { input: 'x' }, expect: { regex: 'x' } }] }), /unknown expect field/);
  assert.throws(() => loadCases({ cases: [] }), /non-empty "cases"/);
  const cases = loadCases({ cases: [{ id: 'x', target: 'a', request: { input: 'x' } }] });
  assert.equal(cases[0].id, 'x');
});

function setup(t) {
  const root = makeWorkspace(t, {
    config: {
      schema: 'smf.workspace.v1',
      name: 'eval',
      base: { model: 'base.gguf', endpoint: 'http://127.0.0.1:1/v1', contextTokens: 512, requestTimeoutMs: 1000 },
      routing: { fallback: 'reject' },
      limits: { maxInputChars: 1000, maxOutputTokens: 64, maxTags: 8 },
      expertsDir: 'experts',
    },
    experts: [
      { descriptor: jsonExpert('alpha', stringSchema, { when: { intents: ['alpha'] } }) },
      { descriptor: jsonExpert('beta', stringSchema, { when: { intents: ['beta'] } }) },
    ],
  });
  const cases = [
    { id: 'c1', target: 'alpha', request: { intent: 'alpha', input: 'good alpha' }, expect: { json: { answer: 'alpha-ok' } } },
    { id: 'c2', target: 'beta', request: { intent: 'beta', input: 'bad beta' }, expect: { json: { answer: 'base-ok' } } },
    { id: 'c3', target: 'alpha', request: { intent: 'unknown', input: 'unmatched' }, expect: { json: { answer: 'alpha-ok' } } },
  ];
  return { ws: loadWorkspace(root), cases };
}

function fakeModelFetch() {
  const calls = [];
  async function fetchImpl(url, options) {
    const body = JSON.parse(options.body);
    calls.push(body);
    const system = body.messages?.[0]?.content ?? '';
    let content;
    if (system.startsWith('You are expert alpha')) content = '{"answer":"alpha-ok"}';
    else if (system.startsWith('You are expert beta')) content = 'this is not JSON';
    else content = '{"answer":"base-ok"}';
    return new Response(JSON.stringify(completion(content)), { status: 200, headers: { 'content-type': 'application/json' } });
  }
  return { fetchImpl, calls };
}

test('evaluation reports routed/base/target separately and keeps route accuracy on call failures', async (t) => {
  const { ws, cases } = setup(t);
  const fake = fakeModelFetch();
  const result = await runEvaluation({ ws, cases, modes: ['routed', 'base', 'target'], fetchImpl: fake.fetchImpl });
  assert.equal(result.cases.length, 3);
  assert.equal(result.summary.routed.completed, 1);
  assert.equal(result.summary.routed.passed, 1);
  assert.equal(result.summary.routed.errors, 2);
  assert.equal(result.summary.routed.routeCorrect, 2);
  assert.equal(result.summary.routed.routeAccuracy, 2 / 3);
  assert.deepEqual(result.summary.routed.errorCodes, { MODEL_JSON_NOT_FOUND: 1, NO_ROUTE: 1 });
  assert.equal(result.summary.base.passed, 1);
  assert.equal(result.summary.base.errors, 0);
  assert.equal(result.summary.target.passed, 2);
  assert.deepEqual(result.summary.target.errorCodes, { MODEL_JSON_NOT_FOUND: 1 });
  const c1 = result.cases[0];
  assert.equal(c1.modes.routed.grade.passed, true);
  assert.equal(c1.modes.base.grade.passed, false);
  assert.equal(result.cases[1].modes.routed.routeCorrect, true);
  assert.equal(result.cases[2].modes.routed.routeCorrect, false);
  assert.equal(fake.calls.length, 8, 'the unmatched routed case must fail before any model call');
  const baseBody = fake.calls.find((body) => body.messages[0].content.includes('helpful local assistant'));
  assert.ok(baseBody, 'generic base must not receive specialist system instructions');
});

test('prompt-only mode uses the expert prompt with the base model', async (t) => {
  const { ws, cases } = setup(t);
  const fake = fakeModelFetch();
  const result = await runEvaluation({ ws, cases: [cases[0]], modes: ['prompt'], fetchImpl: fake.fetchImpl });
  assert.equal(result.summary.prompt.passed, 1);
  assert.equal(fake.calls[0].model, 'base.gguf');
  assert.match(fake.calls[0].messages[0].content, /You are expert alpha/);
});

test('evaluation fails before model calls on unknown target or unknown mode', async (t) => {
  const { ws, cases } = setup(t);
  const fake = fakeModelFetch();
  await assert.rejects(() => runEvaluation({ ws, cases: [{ ...cases[0], target: 'ghost' }], fetchImpl: fake.fetchImpl }), /unknown expert/);
  await assert.rejects(() => runEvaluation({ ws, cases, modes: ['magic'], fetchImpl: fake.fetchImpl }), /Unknown evaluation mode/);
  assert.equal(fake.calls.length, 0);
});

test('evaluation file can be loaded from disk by CLI-compatible shape', (t) => {
  const root = makeWorkspace(t, { experts: [makeExpert('a')] });
  const file = path.join(root, 'cases.json');
  fs.writeFileSync(file, JSON.stringify({ schema: 'smf.cases.v1', cases: [{ id: 'a', target: 'a', request: { input: 'x' }, expect: { contains: ['x'] } }] }));
  assert.equal(loadCases(file).length, 1);
});
