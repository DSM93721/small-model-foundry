import test from 'node:test';
import assert from 'node:assert/strict';
import fs from 'node:fs';
import path from 'node:path';
import { makeExpert, makeWorkspace, baseConfig } from './helpers.mjs';
import { buildMessages, renderTemplate } from '../src/prompt.mjs';
import { loadWorkspace, validateExpert } from '../src/workspace.mjs';

test('starter workspace shape validates and only templates may use {{input}}', (t) => {
  const root = makeWorkspace(t, { experts: [{ descriptor: makeExpert('general', { userTemplate: 'Question: {{input}}' }) }] });
  const ws = loadWorkspace(root);
  assert.equal(ws.experts.length, 1);
  assert.equal(renderTemplate(ws.experts[0].userTemplate, { input: 'hi' }), 'Question: hi');
  assert.deepEqual(buildMessages(ws.experts[0], { input: 'hi' }).map((m) => m.role), ['system', 'user']);
  assert.throws(() => renderTemplate('{{system}} {{input}}', { input: 'x' }), /may only use \{\{input\}\}/);
  assert.throws(() => validateExpert(makeExpert('bad', { userTemplate: '{{missing}}' })), /VALID_TEMPLATE|may only use/);
});

test('workspace rejects duplicates, bad fallback, unknown conditions, and empty when', (t) => {
  const root = makeWorkspace(t, {
    config: { ...baseConfig(), routing: { fallback: 'ghost' } },
    experts: [{ descriptor: makeExpert('general') }],
  });
  assert.throws(() => loadWorkspace(root), /unknown expert "ghost"/);
  assert.throws(() => validateExpert(makeExpert('x', { when: {} })), /empty "when"/);
  assert.throws(() => validateExpert(makeExpert('x', { when: { regex: ['.*'] } })), /unknown routing condition/);
  assert.throws(() => validateExpert(makeExpert('Bad_ID')), /lower-kebab-case/);
  assert.throws(() => validateExpert(makeExpert('x', { priority: 1.5 })), /priority must be an integer/);
  assert.throws(() => validateExpert(makeExpert('x', { adapter: { kind: 'prompt', file: 'x.gguf' } })), /must not declare adapter.file/);
  assert.throws(() => validateExpert(makeExpert('x', { adapter: { kind: 'lora', file: 'x.gguf' } })), /servedModel/);
  assert.throws(() => validateExpert(makeExpert('x', { response: { format: 'text', schema: {} } })), /requires response.format "json"/);
});

test('workspace config validates endpoint, limits, and directory contract', (t) => {
  const root = makeWorkspace(t, { experts: [{ descriptor: makeExpert('general') }] });
  const configFile = path.join(root, 'foundry.json');
  const config = JSON.parse(fs.readFileSync(configFile, 'utf8'));
  config.base.endpoint = 'file:///tmp/model';
  fs.writeFileSync(configFile, JSON.stringify(config));
  assert.throws(() => loadWorkspace(root), /must use http or https/);
  config.base.endpoint = 'http://127.0.0.1:1/v1';
  config.limits.maxTags = 0;
  fs.writeFileSync(configFile, JSON.stringify(config));
  assert.throws(() => loadWorkspace(root), /maxTags/);
});

test('duplicate expert ids fail even when directories differ', (t) => {
  const root = makeWorkspace(t, {
    experts: [
      { dir: 'a', descriptor: makeExpert('same') },
      { dir: 'b', descriptor: makeExpert('same') },
    ],
  });
  assert.throws(() => loadWorkspace(root), /Duplicate expert id/);
});
