import test from 'node:test';
import assert from 'node:assert/strict';
import fs from 'node:fs';
import path from 'node:path';
import { makeExpert, makeWorkspace } from './helpers.mjs';
import { canonicalJson } from '../src/canonical.mjs';
import { explainRoute, publicRoute, routeRequest } from '../src/router.mjs';
import { loadWorkspace, workspaceFingerprint } from '../src/workspace.mjs';

function routingWorkspace(t, { fallback = 'reject', reverseDirs = false } = {}) {
  const entries = [
    { descriptor: makeExpert('low-tag', { when: { anyTags: ['vip'] }, priority: 10 }) },
    { descriptor: makeExpert('high-tag', { when: { anyTags: ['vip'] }, priority: 30 }) },
    { descriptor: makeExpert('intent-only', { when: { intents: ['alpha'] }, priority: 1 }) },
    { descriptor: makeExpert('strict-tags', { when: { allTags: ['one', 'two'] }, priority: 5 }) },
    { descriptor: makeExpert('keyword-a', { when: { anyKeywords: ['refund', 'ChargeBack'] }, priority: 7 }) },
    { descriptor: makeExpert('keyword-b', { when: { anyKeywords: ['refund'] }, priority: 7 }) },
    { descriptor: makeExpert('combo', { when: { intents: ['combo'], anyKeywords: ['add-on'] }, priority: 9 }) },
    { descriptor: makeExpert('disabled', { enabled: false, when: { intents: ['disabled'] }, priority: 99 }) },
    { descriptor: makeExpert('explicit-only') },
    { descriptor: makeExpert('fallback-expert') },
  ];
  if (reverseDirs) entries.reverse();
  const config = {
    schema: 'smf.workspace.v1',
    name: 'router-test',
    base: { model: 'base.gguf', endpoint: 'http://127.0.0.1:1/v1', contextTokens: 512, requestTimeoutMs: 1000 },
    routing: { fallback },
    limits: { maxInputChars: 100, maxOutputTokens: 32, maxTags: 4 },
    expertsDir: 'experts',
  };
  return makeWorkspace(t, { config, experts: entries });
}

test('explicit expert always wins and unknown/disabled ids fail closed', (t) => {
  const ws = loadWorkspace(routingWorkspace(t));
  const route = routeRequest(ws, { expert: 'explicit-only', intent: 'alpha', input: 'refund me' });
  assert.equal(route.mode, 'explicit');
  assert.equal(route.expertId, 'explicit-only');
  assert.throws(() => routeRequest(ws, { expert: 'missing', input: 'x' }), (error) => error.code === 'EXPERT_NOT_FOUND');
  assert.throws(() => routeRequest(ws, { expert: 'disabled', input: 'x' }), (error) => error.code === 'EXPERT_DISABLED');
});

test('conditions use AND between fields, any/all inside fields, and normalized text', (t) => {
  const ws = loadWorkspace(routingWorkspace(t));
  assert.equal(routeRequest(ws, { intent: ' ALPHA ', input: '' }).expertId, 'intent-only');
  assert.equal(routeRequest(ws, { tags: ['ONE', 'two'], input: '' }).expertId, 'strict-tags');
  assert.throws(() => routeRequest(ws, { tags: ['one'], input: 'nothing' }), (error) => error.code === 'NO_ROUTE');
  assert.equal(routeRequest(ws, { intent: 'combo', input: 'Please Add-On this' }).expertId, 'combo');
  assert.throws(() => routeRequest(ws, { intent: 'combo', input: 'plain' }), (error) => error.code === 'NO_ROUTE');
});

test('unique highest priority resolves overlap; equal top priority is ambiguous, never first-wins', (t) => {
  const ws = loadWorkspace(routingWorkspace(t));
  const route = routeRequest(ws, { tags: ['vip'], input: '' });
  assert.equal(route.mode, 'priority');
  assert.equal(route.expertId, 'high-tag');
  assert.deepEqual(route.candidates.map((item) => item.id), ['high-tag', 'low-tag']);
  assert.throws(
    () => routeRequest(ws, { input: 'I want a REFUND now' }),
    (error) => error.code === 'ROUTE_AMBIGUOUS' && error.details.candidates.length === 2,
  );
  assert.throws(
    () => routeRequest(ws, { tags: ['one', 'two'], input: 'refund' }),
    (error) => error.code === 'ROUTE_AMBIGUOUS',
  );
});

test('fallback supports reject, base, and a named expert', (t) => {
  assert.throws(() => routeRequest(loadWorkspace(routingWorkspace(t)), { input: 'unmatched' }), (error) => error.code === 'NO_ROUTE');
  const baseWs = loadWorkspace(routingWorkspace(t, { fallback: 'base' }));
  const baseRoute = routeRequest(baseWs, { input: 'unmatched' });
  assert.equal(baseRoute.mode, 'fallback');
  assert.equal(baseRoute.expertId, null);
  assert.equal(baseRoute.servedModel, 'base.gguf');
  const namedWs = loadWorkspace(routingWorkspace(t, { fallback: 'fallback-expert' }));
  const namedRoute = routeRequest(namedWs, { input: 'unmatched' });
  assert.equal(namedRoute.mode, 'fallback');
  assert.equal(namedRoute.expertId, 'fallback-expert');
});

test('route is independent of directory order and stable across calls', (t) => {
  const wsA = loadWorkspace(routingWorkspace(t));
  const wsB = loadWorkspace(routingWorkspace(t, { reverseDirs: true }));
  const request = { tags: ['vip'], input: 'hello' };
  const a = publicRoute(routeRequest(wsA, request));
  const b = publicRoute(routeRequest(wsB, request));
  assert.equal(canonicalJson(a), canonicalJson(b));
  assert.equal(canonicalJson(a), canonicalJson(publicRoute(routeRequest(wsA, request))));
  assert.equal(a.requestSha256.length, 64);
  assert.equal(a.fingerprint, workspaceFingerprint(wsA));
  assert.equal(a.fingerprint, workspaceFingerprint(wsB));
});

test('fingerprint changes with routing policy, not descriptive prose', (t) => {
  const dir = routingWorkspace(t);
  const before = loadWorkspace(dir);
  const fp1 = workspaceFingerprint(before);
  const file = path.join(dir, 'experts', 'intent-only', 'expert.json');
  const descriptor = JSON.parse(fs.readFileSync(file, 'utf8'));
  descriptor.description = 'changed prose only';
  fs.writeFileSync(file, JSON.stringify(descriptor));
  assert.equal(workspaceFingerprint(loadWorkspace(dir)), fp1);
  descriptor.priority = 2;
  fs.writeFileSync(file, JSON.stringify(descriptor));
  assert.notEqual(workspaceFingerprint(loadWorkspace(dir)), fp1);
});

test('request validation rejects typos, oversized input, and too many tags', (t) => {
  const ws = loadWorkspace(routingWorkspace(t));
  assert.throws(() => routeRequest(ws, { inputs: 'typo' }), /Unknown request field/);
  assert.throws(() => routeRequest(ws, { input: 5 }), /request.input must be a string/);
  assert.throws(() => routeRequest(ws, { input: 'x'.repeat(101) }), (error) => error.code === 'INPUT_TOO_LARGE');
  assert.throws(() => routeRequest(ws, { tags: ['a', 'b', 'c', 'd', 'e'] }), (error) => error.code === 'TOO_MANY_TAGS');
  assert.throws(() => routeRequest(ws, { tags: [1] }), /Each request tag/);
  const explained = explainRoute(ws, { input: 'refund' });
  assert.equal(explained.matches.filter((item) => item.matched).length, 2);
});
