import fs from 'node:fs';
import path from 'node:path';
import { spawn, spawnSync } from 'node:child_process';
import { fail } from './errors.mjs';
import { prepareDataset } from './dataset.mjs';
import { adapterPaths, lockAdapter } from './runtime.mjs';
import { assertInside } from './workspace.mjs';

const DEFAULT_TRAINER = 'llama-finetune-lora';
const PLACEHOLDERS = new Set([
  'trainer', 'baseModel', 'trainFile', 'valFile', 'output', 'rank', 'alpha',
  'modules', 'epochs', 'learningRate', 'contextSize', 'batchSize', 'seed', 'threads',
]);

export function findExecutable(command, env = process.env) {
  if (typeof command !== 'string' || !command) return null;
  const isFile = (candidate) => {
    try {
      if (!fs.statSync(candidate).isFile()) return false;
      fs.accessSync(candidate, fs.constants.X_OK);
      return true;
    } catch {
      return false;
    }
  };
  if (command.includes('/') || command.includes('\\') || path.isAbsolute(command)) {
    return isFile(path.resolve(command)) ? path.resolve(command) : null;
  }
  const pathValue = env.PATH || env.Path || '';
  const extensions = process.platform === 'win32'
    ? (env.PATHEXT || '.EXE;.CMD;.BAT;.COM').split(';').filter(Boolean)
    : [''];
  for (const dir of pathValue.split(path.delimiter).filter(Boolean)) {
    for (const extension of extensions) {
      const candidate = path.join(dir, command + extension);
      if (isFile(candidate)) return candidate;
    }
  }
  return null;
}

function settings(expert) {
  const t = expert.training;
  return {
    dataset: t.dataset,
    modules: t.modules ?? ['attn_q', 'attn_k', 'attn_v', 'attn_o'],
    rank: t.rank ?? 8,
    alpha: t.alpha ?? 16,
    epochs: t.epochs ?? 1,
    learningRate: t.learningRate ?? 0.0001,
    contextSize: t.contextSize ?? 512,
    batchSize: t.batchSize ?? 512,
    seed: t.seed ?? 42,
    threads: t.threads ?? 4,
    valRatio: t.valRatio ?? 0.2,
    splitSeed: t.splitSeed ?? 'smf-split-v1',
    template: t.template,
    baseModelPath: t.baseModelPath,
    trainer: t.trainer,
    command: t.command,
  };
}

function replacePlaceholders(argv, values) {
  const used = new Set();
  const out = argv.map((part) => part.replace(/\{([A-Za-z][A-Za-z0-9]*)\}/g, (match, name) => {
    if (!PLACEHOLDERS.has(name)) fail('INVALID_TRAINING_COMMAND', `Unknown training command placeholder ${match}`);
    used.add(name);
    return String(values[name] ?? match);
  }));
  return { out, used: [...used].sort() };
}

function defaultArgs() {
  return [
    '{trainer}',
    '-m', '{baseModel}',
    '-f', '{trainFile}',
    '-ngl', '0',
    '--lora-rank', '{rank}',
    '--lora-alpha', '{alpha}',
    '--lora-modules', '{modules}',
    '--output-adapter', '{output}',
    '-c', '{contextSize}',
    '-b', '{batchSize}',
    '-ub', '{batchSize}',
    '-lr', '{learningRate}',
    '--epochs', '{epochs}',
    '--seed', '{seed}',
    '-t', '{threads}',
  ];
}

/**
 * Produce a deterministic, inspectable training plan. Absolute paths are resolved at
 * execution time; a plan without --base-model keeps a visible placeholder.
 */
export function buildTrainingPlan({
  ws,
  expert,
  baseModel,
  trainer,
  datasetDir,
  overwrite = false,
  env = process.env,
}) {
  if (!expert.training) fail('TRAINING_NOT_CONFIGURED', `Expert "${expert.id}" has no training block`);
  if (expert.adapter.kind !== 'lora') fail('NOT_A_LORA_ADAPTER', `Expert "${expert.id}" uses adapter.kind "prompt"; training produces LoRA files`);
  const cfg = settings(expert);
  const resolvedBase = baseModel ?? cfg.baseModelPath ?? ws.config.base?.modelPath ?? null;
  const resolvedTrainer = trainer ?? cfg.trainer ?? env.SMF_TRAINER ?? DEFAULT_TRAINER;
  const trainerPath = findExecutable(resolvedTrainer, env);
  const outputFile = adapterPaths(ws, expert).file;
  const dataDir = datasetDir
    ? assertInside(ws.root, datasetDir, 'dataset output directory')
    : path.join(ws.root, '.smf', 'datasets', expert.id);
  const dataset = prepareDataset({ ws, expert, template: cfg.template });
  const output = overwrite ? outputFile : (fs.existsSync(outputFile) ? '<output-exists-use-overwrite>' : outputFile);
  const values = {
    trainer: trainerPath ?? resolvedTrainer,
    baseModel: resolvedBase ?? '<base-model.gguf>',
    trainFile: dataset.trainPath,
    valFile: dataset.valPath,
    output,
    rank: cfg.rank,
    alpha: cfg.alpha,
    modules: cfg.modules.join(','),
    epochs: cfg.epochs,
    learningRate: cfg.learningRate,
    contextSize: cfg.contextSize,
    batchSize: cfg.batchSize,
    seed: cfg.seed,
    threads: cfg.threads,
  };
  const template = cfg.command ?? defaultArgs();
  const { out: command, used } = replacePlaceholders(template, values);
  return {
    schema: 'smf.training-plan.v1',
    expertId: expert.id,
    adapterKind: 'lora',
    backend: cfg.command ? 'custom-command' : 'llama.cpp-finetune-lora',
    trainer: resolvedTrainer,
    trainerAvailable: Boolean(trainerPath),
    trainerPath,
    baseModel: resolvedBase,
    baseModelAvailable: resolvedBase ? fs.existsSync(resolvedBase) : false,
    datasetDir: path.relative(ws.root, dataDir).split(path.sep).join('/') || '.',
    datasetManifest: dataset.manifest,
    outputFile,
    outputRelative: path.relative(ws.root, outputFile).split(path.sep).join('/'),
    hyperparameters: {
      rank: cfg.rank,
      alpha: cfg.alpha,
      modules: cfg.modules,
      epochs: cfg.epochs,
      learningRate: cfg.learningRate,
      contextSize: cfg.contextSize,
      batchSize: cfg.batchSize,
      seed: cfg.seed,
      threads: cfg.threads,
      quantization: 'base file; llama.cpp examples require an unquantized or supported GGUF',
    },
    command,
    placeholdersUsed: used,
    dryRun: true,
    notes: [
      'The validation split is written for evaluation; the default trainer trains on train.txt only.',
      'llama-finetune-lora is an optional llama.cpp example binary and is not shipped in every release archive.',
      'Custom training.command arrays are executed without a shell and must produce adapter.output.',
    ],
  };
}

function prepareTrainingExecution({ ws, expert, baseModel, trainer, overwrite = false, env = process.env }) {
  const preflight = buildTrainingPlan({ ws, expert, baseModel, trainer, overwrite, env });
  if (!preflight.baseModel) fail('BASE_MODEL_REQUIRED', 'Provide --base-model or set training.baseModelPath / base.modelPath');
  if (!fs.existsSync(preflight.baseModel) || !fs.statSync(preflight.baseModel).isFile()) {
    fail('BASE_MODEL_NOT_FOUND', `Base model file not found: ${preflight.baseModel}`);
  }
  const needsTrainer = preflight.placeholdersUsed.includes('trainer');
  if (needsTrainer && !preflight.trainerAvailable) {
    fail('TRAINER_NOT_FOUND', `Trainer "${preflight.trainer}" was not found on PATH`, {
      hint: 'Install/build llama-finetune-lora, pass --trainer, set SMF_TRAINER, or use a custom training.command.',
    });
  }
  const outputFile = preflight.outputFile;
  if (fs.existsSync(outputFile) && !overwrite) {
    fail('ADAPTER_EXISTS', `Adapter output already exists: ${preflight.outputRelative}`, { hint: 'Pass --overwrite to replace it.' });
  }
  fs.mkdirSync(path.dirname(outputFile), { recursive: true });
  const command = preflight.command;
  const executable = preflight.trainerPath && preflight.placeholdersUsed.includes('trainer')
    ? preflight.trainerPath
    : (findExecutable(command[0], env) ?? command[0]);
  if (preflight.backend === 'custom-command' && !findExecutable(executable, env) && !path.isAbsolute(executable)) {
    fail('TRAINER_NOT_FOUND', `Custom training command executable was not found: ${executable}`);
  }
  if (preflight.backend === 'custom-command' && path.isAbsolute(executable) && !fs.existsSync(executable)) {
    fail('TRAINER_NOT_FOUND', `Custom training command executable was not found: ${executable}`);
  }
  return { preflight, outputFile, executable, command };
}

function finalizeTrainingRun({ ws, expert, preflight, command, startedAt, start, now }) {
  const outputFile = preflight.outputFile;
  if (!fs.existsSync(outputFile) || !fs.statSync(outputFile).isFile() || fs.statSync(outputFile).size === 0) {
    fail('TRAINING_NO_ADAPTER', 'Trainer exited successfully but did not produce a non-empty adapter file', {
      expected: preflight.outputRelative,
    });
  }
  const lock = lockAdapter(ws, expert, now());
  const metaDir = path.join(ws.root, '.smf', 'training', expert.id);
  fs.mkdirSync(metaDir, { recursive: true });
  const result = {
    schema: 'smf.training-result.v1',
    expertId: expert.id,
    startedAt,
    finishedAt: now(),
    elapsedMs: Math.round(performance.now() - start),
    backend: preflight.backend,
    command,
    plan: { ...preflight, dryRun: false },
    status: 'adapter-built',
    adapter: { file: lock.file, sha256: lock.sha256, bytes: lock.bytes },
  };
  delete result.plan.dryRun;
  fs.writeFileSync(path.join(metaDir, 'result.json'), JSON.stringify(result, null, 2) + '\n');
  return result;
}

export function runTraining({
  ws,
  expert,
  baseModel,
  trainer,
  overwrite = false,
  timeoutMs = 24 * 60 * 60 * 1000,
  env = process.env,
  spawn = spawnSync,
  stdio = 'inherit',
  now = () => new Date().toISOString(),
}) {
  const { preflight, outputFile, executable, command } = prepareTrainingExecution({ ws, expert, baseModel, trainer, overwrite, env });
  const startedAt = now();
  const start = performance.now();
  const run = spawn(executable, command.slice(1), {
    cwd: ws.root,
    env,
    stdio,
    timeout: timeoutMs,
    windowsHide: true,
    shell: false,
  });
  if (run.error) {
    fail('TRAINING_LAUNCH_FAILED', `Could not launch trainer: ${run.error.message}`, { executable });
  }
  if (run.status !== 0) {
    fail('TRAINING_FAILED', `Trainer exited with status ${run.status}${run.signal ? ` (signal ${run.signal})` : ''}`, {
      executable,
      status: run.status,
      signal: run.signal ?? null,
    }, 1);
  }
  return finalizeTrainingRun({ ws, expert, preflight, command, startedAt, start, now });
}

/** Non-blocking trainer execution for tool hosts; cancellation kills the child process. */
export async function runTrainingAsync({
  ws,
  expert,
  baseModel,
  trainer,
  overwrite = false,
  timeoutMs = 24 * 60 * 60 * 1000,
  env = process.env,
  stdio = 'ignore',
  signal,
  now = () => new Date().toISOString(),
}) {
  const { preflight, executable, command } = prepareTrainingExecution({ ws, expert, baseModel, trainer, overwrite, env });
  if (signal?.aborted) fail('ABORTED', 'Training was aborted before launch');
  const startedAt = now();
  const start = performance.now();
  const child = spawn(executable, command.slice(1), {
    cwd: ws.root,
    env,
    stdio,
    timeout: timeoutMs,
    windowsHide: true,
    shell: false,
  });
  if (child.stdout?.resume) child.stdout.resume();
  if (child.stderr?.resume) child.stderr.resume();
  const outcome = await new Promise((resolve) => {
    let settled = false;
    let aborted = false;
    const finish = (value) => {
      if (settled) return;
      settled = true;
      signal?.removeEventListener('abort', onAbort);
      resolve(value);
    };
    const onAbort = () => {
      aborted = true;
      try { child.kill(); } catch { /* already gone */ }
    };
    if (signal) signal.addEventListener('abort', onAbort, { once: true });
    child.on('error', (error) => finish({ error }));
    child.on('close', (code, closeSignal) => finish({ code, signal: closeSignal, aborted }));
  });
  if (outcome.aborted || signal?.aborted) fail('ABORTED', 'Training was aborted and its child process was signalled');
  if (outcome.error) {
    fail('TRAINING_LAUNCH_FAILED', `Could not launch trainer: ${outcome.error.message}`, { executable });
  }
  if (outcome.code !== 0) {
    fail('TRAINING_FAILED', `Trainer exited with status ${outcome.code}${outcome.signal ? ` (signal ${outcome.signal})` : ''}`, {
      executable,
      status: outcome.code,
      signal: outcome.signal ?? null,
    }, 1);
  }
  return finalizeTrainingRun({ ws, expert, preflight, command, startedAt, start, now });
}
