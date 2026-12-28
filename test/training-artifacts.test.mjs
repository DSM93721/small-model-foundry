import test from 'node:test';
import assert from 'node:assert/strict';
import fs from 'node:fs';
import path from 'node:path';
import { sha256 } from '../src/canonical.mjs';

const ROOT = path.resolve(import.meta.dirname, '..', 'training', 'support-code-lora');

test('synthetic support-code data is balanced, template-disjoint, and label-consistent', () => {
  const task = JSON.parse(fs.readFileSync(path.join(ROOT, 'task.json'), 'utf8'));
  const manifest = JSON.parse(fs.readFileSync(path.join(ROOT, 'manifest.json'), 'utf8'));
  const load = (name) => fs.readFileSync(path.join(ROOT, name), 'utf8').trim().split('\n').map(JSON.parse);
  const train = load('train.jsonl');
  const evalRows = load('eval.jsonl');
  assert.equal(train.length, 64);
  assert.equal(evalRows.length, 24);
  assert.equal(manifest.synthetic, true);
  assert.equal(manifest.realCustomerData, false);
  assert.deepEqual(manifest.counts, { train: 64, eval: 24 });
  for (const file of manifest.files) {
    const bytes = fs.readFileSync(path.join(ROOT, file.name));
    assert.equal(sha256(bytes), file.sha256);
    assert.equal(bytes.length, file.bytes);
  }
  assert.equal(manifest.taskSha256, sha256(fs.readFileSync(path.join(ROOT, 'task.json'))));
  assert.equal(manifest.files[0].sha256, sha256(fs.readFileSync(path.join(ROOT, 'train.jsonl'))));
  assert.equal(manifest.files[1].sha256, sha256(fs.readFileSync(path.join(ROOT, 'eval.jsonl'))));
  const ids = new Set();
  const inputs = new Set();
  for (const row of [...train, ...evalRows]) {
    assert.equal(ids.has(row.id), false);
    assert.equal(inputs.has(row.input), false);
    ids.add(row.id);
    inputs.add(row.input);
    assert.equal(typeof row.input, 'string');
    assert.equal(row.input.includes('{'), false, 'unfilled template placeholder');
    assert.equal(row.output.code, task.labels[row.output.category]);
    assert.ok(Object.hasOwn(task.labels, row.output.category));
  }
  const trainGroups = new Set(train.map((row) => row.group));
  const evalGroups = new Set(evalRows.map((row) => row.group));
  assert.equal([...trainGroups].some((group) => evalGroups.has(group)), false);
  for (const category of Object.keys(task.labels)) {
    assert.equal(train.filter((row) => row.output.category === category).length, 16);
    assert.equal(evalRows.filter((row) => row.output.category === category).length, 6);
  }
  assert.match(task.system, /queue code you learned/);
  assert.equal(task.system.includes(task.labels.billing), false, 'base prompt must not reveal the learned label-code map');
});
