import test from 'node:test';
import assert from 'node:assert/strict';
import fs from 'node:fs';
import path from 'node:path';
import { makeExpert, makeWorkspace } from './helpers.mjs';
import { buildTrainingPlan, runTraining, runTrainingAsync } from '../src/training.mjs';
import { verifyAdapterLock } from '../src/runtime.mjs';
import { loadWorkspace } from '../src/workspace.mjs';

function records(count = 8) {
  return Array.from({ length: count }, (_, index) => ({ id: `r${index}`, input: `input ${index}`, output: { label: index % 2 ? 'yes' : 'no' } }));
}

function trainingWorkspace(t) {
  const training = {
    dataset: 'dataset.jsonl',
    rank: 4,
    alpha: 8,
    modules: ['attn_q', 'attn_v'],
    epochs: 2,
    learningRate: 0.0002,
    contextSize: 256,
    batchSize: 64,
    seed: 7,
    threads: 2,
    valRatio: 0.25,
    splitSeed: 'train-test-v1',
  };
  const root = makeWorkspace(t, {
    experts: [makeExpert('trainee', {
      adapter: { kind: 'lora', file: 'adapters/out.gguf', servedModel: 'served-lora' },
      training,
    })],
  });
  fs.writeFileSync(path.join(root, 'experts', 'trainee', 'dataset.jsonl'), records().map((item) => JSON.stringify(item)).join('\n') + '\n');
  const baseModel = path.join(root, 'base.gguf');
  fs.writeFileSync(baseModel, 'base-model-placeholder');
  return { root, baseModel };
}

function setCommand(root, command) {
  const file = path.join(root, 'experts', 'trainee', 'expert.json');
  const descriptor = JSON.parse(fs.readFileSync(file, 'utf8'));
  descriptor.training.command = command;
  fs.writeFileSync(file, JSON.stringify(descriptor, null, 2));
}

test('default training plan is inspectable and uses validated llama.cpp-style flags', (t) => {
  const { root, baseModel } = trainingWorkspace(t);
  const ws = loadWorkspace(root);
  const expert = ws.byId.get('trainee');
  const plan = buildTrainingPlan({ ws, expert, baseModel, trainer: 'smf-trainer-not-installed', env: {} });
  assert.equal(plan.backend, 'llama.cpp-finetune-lora');
  assert.equal(plan.trainerAvailable, false);
  assert.equal(plan.baseModel, baseModel);
  assert.equal(plan.baseModelAvailable, true);
  assert.equal(plan.placeholdersUsed.includes('trainer'), true);
  const args = plan.command;
  assert.equal(args[0], 'smf-trainer-not-installed');
  assert.deepEqual(args.slice(args.indexOf('--lora-rank'), args.indexOf('--lora-rank') + 2), ['--lora-rank', '4']);
  assert.deepEqual(args.slice(args.indexOf('--lora-modules'), args.indexOf('--lora-modules') + 2), ['--lora-modules', 'attn_q,attn_v']);
  assert.equal(args[args.indexOf('-ngl') + 1], '0');
  assert.equal(args[args.indexOf('--output-adapter') + 1], plan.outputFile);
  assert.equal(fs.existsSync(plan.command[plan.command.indexOf('-f') + 1]), true);
  assert.equal(plan.datasetManifest.split.trainCount + plan.datasetManifest.split.valCount, 8);
});

test('training plans reject unknown placeholders and prompt experts', (t) => {
  const { root, baseModel } = trainingWorkspace(t);
  setCommand(root, [process.execPath, 'trainer.mjs', '--out', '{output}', '--bad', '{nope}']);
  const ws = loadWorkspace(root);
  assert.throws(() => buildTrainingPlan({ ws, expert: ws.byId.get('trainee'), baseModel }), /Unknown training command placeholder/);
  const promptExpert = { ...ws.byId.get('trainee'), adapter: { kind: 'prompt' } };
  assert.throws(() => buildTrainingPlan({ ws, expert: promptExpert, baseModel }), (error) => error.code === 'NOT_A_LORA_ADAPTER');
  const noTraining = { ...ws.byId.get('trainee') };
  delete noTraining.training;
  assert.throws(() => buildTrainingPlan({ ws, expert: noTraining, baseModel }), (error) => error.code === 'TRAINING_NOT_CONFIGURED');
});

test('runTraining executes a no-shell command, writes an adapter, and locks its hash', (t) => {
  const { root, baseModel } = trainingWorkspace(t);
  const script = path.join(root, 'fake-trainer.mjs');
  fs.writeFileSync(script, [
    "import fs from 'node:fs';",
    "import path from 'node:path';",
    "const args = process.argv.slice(2);",
    "const out = args[args.indexOf('--out') + 1];",
    "const seed = args[args.indexOf('--seed') + 1];",
    "fs.mkdirSync(path.dirname(out), { recursive: true });",
    "fs.writeFileSync(out, 'FAKE-ADAPTER-' + seed);",
    "if (!fs.existsSync(args[args.indexOf('--dataset') + 1])) process.exit(4);",
  ].join('\n'));
  setCommand(root, [process.execPath, script, '--out', '{output}', '--dataset', '{trainFile}', '--seed', '{seed}']);
  const ws = loadWorkspace(root);
  let ticks = 0;
  const result = runTraining({
    ws,
    expert: ws.byId.get('trainee'),
    baseModel,
    stdio: 'pipe',
    now: () => `2026-01-01T00:00:0${ticks++}.000Z`,
  });
  assert.equal(result.status, 'adapter-built');
  assert.equal(result.adapter.bytes, Buffer.byteLength('FAKE-ADAPTER-7'));
  assert.equal(result.adapter.sha256.length, 64);
  assert.equal(fs.existsSync(result.plan.outputFile), true);
  assert.equal(fs.existsSync(result.plan.outputFile + '.lock.json'), true);
  const reloaded = loadWorkspace(root);
  const check = verifyAdapterLock(reloaded, reloaded.byId.get('trainee'));
  assert.equal(check.adapterApplied, true);
  assert.equal(check.servedModel, 'served-lora');
  assert.throws(
    () => runTraining({ ws, expert: ws.byId.get('trainee'), baseModel, stdio: 'pipe' }),
    (error) => error.code === 'ADAPTER_EXISTS',
  );
});

test('training failures are typed: missing base, missing trainer, exit code, and no adapter', (t) => {
  const { root, baseModel } = trainingWorkspace(t);
  let ws = loadWorkspace(root);
  assert.throws(
    () => runTraining({ ws, expert: ws.byId.get('trainee'), baseModel, trainer: 'definitely-not-an-smf-trainer', env: {}, stdio: 'pipe' }),
    (error) => error.code === 'TRAINER_NOT_FOUND',
  );
  assert.throws(
    () => runTraining({ ws, expert: ws.byId.get('trainee'), baseModel: path.join(root, 'missing.gguf'), trainer: 'x' }),
    (error) => error.code === 'BASE_MODEL_NOT_FOUND',
  );
  const failScript = path.join(root, 'fail-trainer.mjs');
  fs.writeFileSync(failScript, 'process.exitCode = 3;');
  setCommand(root, [process.execPath, failScript, '{output}']);
  ws = loadWorkspace(root);
  assert.throws(
    () => runTraining({ ws, expert: ws.byId.get('trainee'), baseModel, stdio: 'pipe' }),
    (error) => error.code === 'TRAINING_FAILED' && error.details.status === 3,
  );
  const noAdapter = path.join(root, 'no-adapter-trainer.mjs');
  fs.writeFileSync(noAdapter, 'process.exitCode = 0;');
  setCommand(root, [process.execPath, noAdapter, '{output}']);
  ws = loadWorkspace(root);
  assert.throws(
    () => runTraining({ ws, expert: ws.byId.get('trainee'), baseModel, stdio: 'pipe' }),
    (error) => error.code === 'TRAINING_NO_ADAPTER',
  );
  assert.throws(
    () => runTraining({ ws, expert: ws.byId.get('trainee'), stdio: 'pipe' }),
    (error) => error.code === 'BASE_MODEL_REQUIRED',
  );
});

test('runTrainingAsync completes a real child process and can be cancelled', async (t) => {
  const { root, baseModel } = trainingWorkspace(t);
  const script = path.join(root, 'async-trainer.mjs');
  fs.writeFileSync(script, [
    "import fs from 'node:fs';",
    "import path from 'node:path';",
    "const out = process.argv[process.argv.indexOf('--out') + 1];",
    "if (process.argv.includes('--hang')) setInterval(() => {}, 1000);",
    "else { fs.mkdirSync(path.dirname(out), { recursive: true }); fs.writeFileSync(out, 'ASYNC-ADAPTER'); }",
  ].join('\n'));
  setCommand(root, [process.execPath, script, '--out', '{output}']);
  let ws = loadWorkspace(root);
  const result = await runTrainingAsync({ ws, expert: ws.byId.get('trainee'), baseModel });
  assert.equal(result.status, 'adapter-built');
  assert.equal(result.adapter.bytes, Buffer.byteLength('ASYNC-ADAPTER'));
  assert.equal(fs.existsSync(result.plan.outputFile + '.lock.json'), true);

  fs.rmSync(result.plan.outputFile);
  fs.rmSync(result.plan.outputFile + '.lock.json');
  setCommand(root, [process.execPath, script, '--out', '{output}', '--hang']);
  ws = loadWorkspace(root);
  const controller = new AbortController();
  const pending = runTrainingAsync({ ws, expert: ws.byId.get('trainee'), baseModel, signal: controller.signal });
  setTimeout(() => controller.abort(), 150);
  await assert.rejects(pending, (error) => error.code === 'ABORTED');
});
