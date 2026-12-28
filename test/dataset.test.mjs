import test from 'node:test';
import assert from 'node:assert/strict';
import fs from 'node:fs';
import path from 'node:path';
import { makeExpert, makeWorkspace } from './helpers.mjs';
import { DEFAULT_TRAINING_TEMPLATE, parseDatasetText, prepareDataset, splitDataset, trainingText } from '../src/dataset.mjs';
import { sha256 } from '../src/canonical.mjs';
import { loadWorkspace } from '../src/workspace.mjs';

function records(count = 8) {
  return Array.from({ length: count }, (_, index) => ({
    id: `r-${String(index + 1).padStart(2, '0')}`,
    input: `input number ${index + 1}`,
    output: index % 2 ? { label: 'yes' } : 'plain text',
  }));
}

function loraWorkspace(t, extraTraining = {}) {
  const expert = makeExpert('trainee', {
    adapter: { kind: 'lora', file: 'adapters/trainee.gguf', servedModel: 'trainee-alias' },
    system: 'Train this expert.',
    userTemplate: 'Task: {{input}}',
    training: {
      dataset: 'dataset.jsonl',
      rank: 4,
      alpha: 8,
      modules: ['attn_q', 'attn_v'],
      epochs: 2,
      learningRate: 0.0002,
      contextSize: 256,
      batchSize: 128,
      seed: 7,
      threads: 2,
      valRatio: 0.25,
      splitSeed: 'unit-split-v1',
      ...extraTraining,
    },
  });
  const root = makeWorkspace(t, { experts: [expert] });
  fs.writeFileSync(path.join(root, 'experts', 'trainee', 'dataset.jsonl'), records().map((item) => JSON.stringify(item)).join('\n') + '\n');
  return root;
}

test('dataset parser canonicalizes object outputs and rejects duplicate ids or inputs', () => {
  const parsed = parseDatasetText([
    JSON.stringify({ id: 'a', input: 'same', output: { b: 1, a: 2 } }),
    JSON.stringify({ id: 'b', input: 'other', output: 'text' }),
  ].join('\n'));
  assert.equal(parsed[0].output, '{"a":2,"b":1}');
  assert.throws(() => parseDatasetText('{"id":"a","input":"x","output":"y"}\n{"id":"a","input":"z","output":"y"}'), (error) => error.code === 'DUPLICATE_DATASET_ID');
  assert.throws(() => parseDatasetText('{"id":"a","input":"x","output":"y"}\n{"id":"b","input":"x","output":"y"}'), (error) => error.code === 'DATASET_INPUT_DUPLICATE');
  assert.throws(() => parseDatasetText('{"id":"a","input":"x","output":""}'), /output must not be empty/);
  assert.throws(() => parseDatasetText('{"id":"a","input":"x","output":"y","secret":1}'), /unknown field "secret"/);
  assert.throws(() => parseDatasetText('{"id":"a"}'), /input must be a non-empty string/);
  assert.throws(() => parseDatasetText(''), (error) => error.code === 'EMPTY_DATASET');
});

test('split is deterministic, independent of record order, and group-safe', () => {
  const input = records(12);
  const a = splitDataset(input, { seed: 'fixed', valRatio: 0.25 });
  const b = splitDataset([...input].reverse(), { seed: 'fixed', valRatio: 0.25 });
  assert.deepEqual(a, b);
  assert.equal(a.train.length + a.val.length, input.length);
  assert.equal(a.val.length, 3);
  assert.equal(new Set([...a.train, ...a.val].map((item) => item.id)).size, input.length);
  assert.equal(a.manifest.valCount, 3);
  const grouped = [
    { id: 'a1', group: 'A', input: '1', output: 'x' },
    { id: 'a2', group: 'A', input: '2', output: 'x' },
    { id: 'a3', group: 'A', input: '3', output: 'x' },
    { id: 'b1', group: 'B', input: '4', output: 'x' },
    { id: 'b2', group: 'B', input: '5', output: 'x' },
  ];
  const g = splitDataset(grouped, { seed: 'grouped', valRatio: 0.5 });
  const valGroups = new Set([...g.val].map((item) => item.group));
  const trainGroups = new Set([...g.train].map((item) => item.group));
  assert.equal(valGroups.size, 1);
  assert.equal([...valGroups].every((group) => !trainGroups.has(group)), true);
  assert.throws(() => splitDataset(input.slice(0, 1)), (error) => error.code === 'SPLIT_TOO_SMALL');
  assert.throws(() => splitDataset(input, { valRatio: 1 }), /valRatio/);
});

test('training text renders only declared placeholders and ends in one newline', () => {
  const expert = makeExpert('x', { system: 'SYS', userTemplate: 'U: {{input}}' });
  const record = { id: '1', input: 'hello', output: '{"ok":true}', };
  const text = trainingText(expert, record);
  assert.equal(text.endsWith('\n'), true);
  assert.equal(text.endsWith('\n\n'), false);
  assert.match(text, /### System\nSYS/);
  assert.match(text, /### User\nU: hello/);
  assert.match(text, /### Assistant\n\{"ok":true\}/);
  assert.equal(DEFAULT_TRAINING_TEMPLATE.includes('{{output}}'), true);
  assert.throws(() => trainingText(expert, record, '{{unknown}} {{output}}'), /may only use/);
  assert.throws(() => trainingText(expert, record, 'only {{input}}'), /must include \{\{output\}\}/);
});

test('prepareDataset writes self-consistent train/validation artifacts', (t) => {
  const root = loraWorkspace(t);
  const ws = loadWorkspace(root);
  const result = prepareDataset({ ws, expert: ws.byId.get('trainee') });
  const dir = result.outDir;
  for (const file of ['train.jsonl', 'val.jsonl', 'train.txt', 'val.txt', 'manifest.json']) {
    assert.equal(fs.existsSync(path.join(dir, file)), true, file);
  }
  const train = fs.readFileSync(path.join(dir, 'train.jsonl'), 'utf8').trim().split('\n').map(JSON.parse);
  const val = fs.readFileSync(path.join(dir, 'val.jsonl'), 'utf8').trim().split('\n').map(JSON.parse);
  assert.equal(train.length + val.length, 8);
  assert.equal(train.some((item) => val.some((other) => other.id === item.id || other.input === item.input)), false);
  const trainTxt = fs.readFileSync(path.join(dir, 'train.txt'), 'utf8');
  assert.equal(result.manifest.files.trainTxtSha256, sha256(trainTxt));
  assert.equal(JSON.parse(fs.readFileSync(path.join(dir, 'manifest.json'), 'utf8')).files.valJsonlSha256, result.manifest.files.valJsonlSha256);
  assert.equal(result.manifest.split.seed, 'unit-split-v1');
});

test('prepareDataset rejects missing data and undersized data with concrete errors', (t) => {
  const root = loraWorkspace(t);
  const ws = loadWorkspace(root);
  fs.writeFileSync(path.join(root, 'experts', 'trainee', 'dataset.jsonl'), JSON.stringify({ id: 'one', input: 'a', output: 'b' }) + '\n');
  assert.throws(() => prepareDataset({ ws, expert: ws.byId.get('trainee') }), /at least 4 records/);
  fs.rmSync(path.join(root, 'experts', 'trainee', 'dataset.jsonl'));
  assert.throws(() => prepareDataset({ ws, expert: ws.byId.get('trainee') }), (error) => error.code === 'DATASET_FILE_MISSING');
});
