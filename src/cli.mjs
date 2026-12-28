import fs from 'node:fs';
import path from 'node:path';
import { isRecord, sha256 } from './canonical.mjs';
import { prepareDataset, loadExpertDataset } from './dataset.mjs';
import { runEvaluation } from './evaluate.mjs';
import { fail, FoundryError } from './errors.mjs';
import { createMcpHandler, runMcpServer } from './mcp.mjs';
import { assertTemplate } from './prompt.mjs';
import { buildPrivacyReport } from './privacy.mjs';
import { adapterPaths, callBase, callExpert, lockAdapter, verifyAdapterLock, resultDigest } from './runtime.mjs';
import { explainRoute, normalizeRequest, publicRoute, routeRequest } from './router.mjs';
import { appendTrace } from './trace.mjs';
import { buildTrainingPlan, runTraining } from './training.mjs';
import { loadWorkspace } from './workspace.mjs';

const VERSION = '0.2.0';
const BOOLEAN_FLAGS = new Set(['run', 'overwrite', 'no-trace', 'raw', 'online', 'help', 'json', 'force', 'quiet', 'summary-only', 'no-fail']);

function parseFlags(argv) {
  const flags = { _: [] };
  for (let i = 0; i < argv.length; i += 1) {
    const token = argv[i];
    if (token === '--') {
      flags._.push(...argv.slice(i + 1));
      break;
    }
    if (!token.startsWith('--')) {
      flags._.push(token);
      continue;
    }
    const eq = token.indexOf('=');
    if (eq > 0) {
      flags[token.slice(2, eq)] = token.slice(eq + 1);
      continue;
    }
    const key = token.slice(2);
    if (BOOLEAN_FLAGS.has(key)) {
      flags[key] = true;
      continue;
    }
    if (i + 1 < argv.length && !argv[i + 1].startsWith('--')) {
      flags[key] = argv[i + 1];
      i += 1;
    } else {
      flags[key] = true;
    }
  }
  return flags;
}

function print(value) {
  process.stdout.write(JSON.stringify(value, null, 2) + '\n');
}

async function readStdin() {
  if (process.stdin.isTTY) return '';
  const chunks = [];
  for await (const chunk of process.stdin) chunks.push(Buffer.isBuffer(chunk) ? chunk : Buffer.from(chunk));
  return Buffer.concat(chunks).toString('utf8');
}

function parseTags(flags) {
  const raw = [];
  if (flags.tags !== undefined && flags.tags !== true) raw.push(...String(flags.tags).split(','));
  if (flags.tag !== undefined && flags.tag !== true) raw.push(...String(flags.tag).split(','));
  return raw.map((item) => item.trim()).filter(Boolean);
}

async function requestFromFlags(flags, { requiredInput = false } = {}) {
  let request = {};
  if (flags['request-file'] !== undefined) {
    if (typeof flags['request-file'] !== 'string') fail('INVALID_REQUEST', '--request-file needs a path');
    let parsed;
    try {
      parsed = JSON.parse(fs.readFileSync(path.resolve(flags['request-file']), 'utf8'));
    } catch (error) {
      fail('INVALID_REQUEST', `Cannot read request file: ${flags['request-file']}`, { reason: error.message });
    }
    if (!isRecord(parsed)) fail('INVALID_REQUEST', 'Request file must contain a JSON object');
    request = parsed;
  }
  if (typeof flags.expert === 'string') request.expert = flags.expert;
  if (typeof flags.intent === 'string') request.intent = flags.intent;
  const tags = parseTags(flags);
  if (tags.length) request.tags = [...(Array.isArray(request.tags) ? request.tags : []), ...tags];
  if (typeof flags.input === 'string') request.input = flags.input;
  if (flags['input-file'] !== undefined) {
    if (typeof flags['input-file'] !== 'string') fail('INVALID_REQUEST', '--input-file needs a path');
    request.input = fs.readFileSync(path.resolve(flags['input-file']), 'utf8');
  }
  if (flags.input === true || flags['input-file'] === true) fail('INVALID_REQUEST', '--input and --input-file need values');
  if (request.input === undefined) {
    const stdin = await readStdin();
    if (stdin.trim()) request.input = stdin;
  }
  if (requiredInput && (typeof request.input !== 'string' || !request.input.trim())) {
    fail('INPUT_REQUIRED', 'Provide input with --input, --input-file, --request-file, or stdin');
  }
  return request;
}

function templateIssues(ws) {
  const checks = [];
  for (const expert of ws.experts) {
    let ok = true;
    let message = 'template ok';
    try {
      assertTemplate(expert.userTemplate, `Expert ${expert.id}: userTemplate`);
    } catch (error) {
      ok = false;
      message = error.message;
    }
    checks.push({ name: `expert:${expert.id}:template`, ok, detail: message });
    if (expert.adapter.kind === 'lora') {
      try {
        verifyAdapterLock(ws, expert);
        checks.push({ name: `expert:${expert.id}:adapter`, ok: true, detail: 'lock verified' });
      } catch (error) {
        checks.push({ name: `expert:${expert.id}:adapter`, ok: false, detail: `${error.code}: ${error.message}` });
      }
    } else {
      checks.push({ name: `expert:${expert.id}:adapter`, ok: true, detail: 'prompt adapter (no file)' });
    }
    if (expert.training) {
      try {
        loadExpertDataset(expert);
        checks.push({ name: `expert:${expert.id}:dataset`, ok: true, detail: 'dataset readable' });
      } catch (error) {
        checks.push({ name: `expert:${expert.id}:dataset`, ok: false, detail: `${error.code}: ${error.message}` });
      }
    }
  }
  return checks;
}

function validateWorkspaceObject(ws) {
  const checks = templateIssues(ws);
  return { valid: checks.every((check) => check.ok), checks };
}

function cmdInit(root, flags) {
  const target = path.resolve(root);
  if (fs.existsSync(target) && fs.readdirSync(target).length > 0 && !flags.force) {
    fail('INIT_TARGET_NOT_EMPTY', `Target directory is not empty: ${target}`, { hint: 'Choose a new directory or pass --force.' });
  }
  fs.mkdirSync(path.join(target, 'experts', 'general'), { recursive: true });
  const config = {
    schema: 'smf.workspace.v1',
    name: path.basename(target),
    base: {
      model: 'qwen2.5:0.5b',
      endpoint: 'http://127.0.0.1:11434/v1',
      contextTokens: 2048,
      requestTimeoutMs: 120000,
    },
    routing: { fallback: 'general' },
    limits: { maxInputChars: 12000, maxOutputTokens: 384, maxTags: 32 },
    expertsDir: 'experts',
    traceFile: '.smf/traces.jsonl',
  };
  const expert = {
    schema: 'smf.expert.v1',
    id: 'general',
    version: '1.0.0',
    description: 'Fallback assistant when no routing condition matches.',
    adapter: { kind: 'prompt' },
    system: 'You are a helpful local assistant. Be concise and follow any requested format exactly.',
    userTemplate: '{{input}}',
    response: { format: 'text' },
    decode: { temperature: 0, top_p: 1, seed: 0, maxTokens: 384 },
  };
  fs.writeFileSync(path.join(target, 'foundry.json'), JSON.stringify(config, null, 2) + '\n');
  fs.writeFileSync(path.join(target, 'experts', 'general', 'expert.json'), JSON.stringify(expert, null, 2) + '\n');
  print({
    ok: true,
    root: target,
    files: ['foundry.json', 'experts/general/expert.json'],
    next: [
      'Start an OpenAI-compatible local server and put its model name in foundry.json base.model.',
      'Add experts and verify them with: smf validate --root <dir>',
      'Call through the deterministic router with: smf call --root <dir> --input "..."',
    ],
  });
}

function cmdList(root) {
  const ws = loadWorkspace(root);
  print({
    ok: true,
    workspace: ws.config.name ?? path.basename(ws.root),
    base: { model: ws.config.base.model, endpoint: ws.config.base.endpoint },
    routing: ws.config.routing,
    experts: ws.experts.map((expert) => ({
      id: expert.id,
      version: expert.version,
      enabled: expert.enabled,
      priority: expert.priority,
      adapterKind: expert.adapter.kind,
      servedModel: expert.adapter.servedModel ?? ws.config.base.model,
      routable: Boolean(expert.when),
      when: expert.when ?? null,
      description: expert.description,
    })),
  });
}

function cmdValidate(root) {
  const ws = loadWorkspace(root);
  const result = validateWorkspaceObject(ws);
  print({ ok: true, root: ws.root, ...result });
  if (!result.valid) process.exitCode = 1;
}

function cmdRoute(root, flags) {
  const ws = loadWorkspace(root);
  const rawRequest = parseRequestSync(flags);
  const request = routeRequest(ws, rawRequest);
  const explained = explainRoute(ws, rawRequest);
  print({
    ok: true,
    route: publicRoute(request),
    expert: request.expert ? {
      id: request.expert.id,
      version: request.expert.version,
      adapterKind: request.expert.adapter.kind,
      priority: request.expert.priority,
    } : null,
    matches: explained.matches,
  });
}

function parseRequestSync(flags) {
  if (flags['request-file'] !== undefined) {
    if (typeof flags['request-file'] !== 'string') fail('INVALID_REQUEST', '--request-file needs a path');
    try {
      const parsed = JSON.parse(fs.readFileSync(path.resolve(flags['request-file']), 'utf8'));
      if (!isRecord(parsed)) fail('INVALID_REQUEST', 'Request file must contain a JSON object');
      return overlayRequest(parsed, flags);
    } catch (error) {
      if (error instanceof FoundryError) throw error;
      fail('INVALID_REQUEST', `Cannot read request file: ${flags['request-file']}`, { reason: error.message });
    }
  }
  return overlayRequest({}, flags);
}

function overlayRequest(request, flags) {
  const out = { ...request };
  if (typeof flags.expert === 'string') out.expert = flags.expert;
  if (typeof flags.intent === 'string') out.intent = flags.intent;
  const tags = parseTags(flags);
  if (tags.length) out.tags = [...(Array.isArray(out.tags) ? out.tags : []), ...tags];
  if (typeof flags.input === 'string') out.input = flags.input;
  if (typeof flags['input-file'] === 'string') out.input = fs.readFileSync(path.resolve(flags['input-file']), 'utf8');
  if (flags.input === true || flags['input-file'] === true) fail('INVALID_REQUEST', '--input and --input-file need values');
  return out;
}

async function cmdCall(root, flags) {
  const ws = loadWorkspace(root);
  const request = normalizeRequest(await requestFromFlags(flags, { requiredInput: true }), ws);
  const route = routeRequest(ws, request);
  const trace = flags['no-trace'] !== true;
  const started = performance.now();
  let result;
  try {
    result = route.expert
      ? await callExpert({ ws, expert: route.expert, request, endpoint: flags.endpoint, timeoutMs: numberFlag(flags, 'timeout') })
      : await callBase({ ws, request, endpoint: flags.endpoint, timeoutMs: numberFlag(flags, 'timeout') });
  } catch (error) {
    if (trace) appendTrace(ws, {
      op: 'call', ok: false, errorCode: error.code || 'SMF_ERROR', route: publicRoute(route),
      elapsedMs: Math.round(performance.now() - started),
    });
    throw error;
  }
  if (trace) {
    appendTrace(ws, {
      op: 'call', ok: true, route: publicRoute(route), expertId: result.expertId,
      expertVersion: result.expertVersion, servedModel: result.servedModel, adapterApplied: result.adapterApplied,
      usage: result.usage, elapsedMs: result.elapsedMs, content: result.content, resultSha256: resultDigest(result),
    });
  }
  if (flags.raw) {
    process.stdout.write(result.content.endsWith('\n') ? result.content : result.content + '\n');
    return;
  }
  print({ schema: 'smf.call-response.v1', ok: true, route: publicRoute(route), result });
}

function numberFlag(flags, name) {
  if (flags[name] === undefined) return undefined;
  if (flags[name] === true) fail('INVALID_FLAG', `--${name} needs a number`);
  const value = Number(flags[name]);
  if (!Number.isFinite(value) || value < 0) fail('INVALID_FLAG', `--${name} must be a non-negative number`);
  return value;
}

function cmdDataset(root, flags, id) {
  if (!id) fail('MISSING_EXPERT_ID', 'Usage: smf dataset <expert-id>');
  const ws = loadWorkspace(root);
  const expert = ws.byId.get(id);
  if (!expert) fail('EXPERT_NOT_FOUND', `Unknown expert "${id}"`);
  const dataset = prepareDataset({ ws, expert });
  print({
    ok: true,
    expertId: id,
    outDir: path.relative(ws.root, dataset.outDir).split(path.sep).join('/'),
    manifest: dataset.manifest,
    trainPath: path.relative(ws.root, dataset.trainPath).split(path.sep).join('/'),
    valPath: path.relative(ws.root, dataset.valPath).split(path.sep).join('/'),
  });
}

function cmdTrain(root, flags, id) {
  if (!id) fail('MISSING_EXPERT_ID', 'Usage: smf train <expert-id> [--run]');
  const ws = loadWorkspace(root);
  const expert = ws.byId.get(id);
  if (!expert) fail('EXPERT_NOT_FOUND', `Unknown expert "${id}"`);
  const options = {
    baseModel: typeof flags['base-model'] === 'string' ? flags['base-model'] : undefined,
    trainer: typeof flags.trainer === 'string' ? flags.trainer : undefined,
    overwrite: flags.overwrite === true,
  };
  if (flags.run === true) {
    const result = runTraining({ ws, expert, ...options });
    print({ ok: true, ...result });
  } else {
    const plan = buildTrainingPlan({ ws, expert, ...options });
    print({ ok: true, plan });
  }
}

function cmdAdapter(root, flags) {
  const action = flags._[1];
  const id = flags._[2];
  if (!['lock', 'modelfile'].includes(action) || !id) fail('USAGE', 'Usage: smf adapter lock <expert-id> | smf adapter modelfile <expert-id> [--out file]');
  const ws = loadWorkspace(root);
  const expert = ws.byId.get(id);
  if (!expert) fail('EXPERT_NOT_FOUND', `Unknown expert "${id}"`);
  if (action === 'lock') {
    print({ ok: true, lock: lockAdapter(ws, expert) });
    return;
  }
  if (expert.adapter.kind !== 'lora') fail('NOT_A_LORA_ADAPTER', `Expert "${id}" uses a prompt adapter, not a LoRA file`);
  verifyAdapterLock(ws, expert);
  const from = typeof flags.from === 'string' ? flags.from : ws.config.base.model;
  const adapter = adapterPaths(ws, expert).file.split(path.sep).join('/');
  const quote = (value) => /\s/.test(value) ? JSON.stringify(value) : value;
  const content = [
    `FROM ${quote(from)}`,
    `ADAPTER ${quote(adapter)}`,
    `PARAMETER num_ctx ${ws.config.base.contextTokens ?? 2048}`,
    '',
  ].join('\n');
  let out = null;
  if (typeof flags.out === 'string') {
    const outFile = path.resolve(flags.out);
    fs.mkdirSync(path.dirname(outFile), { recursive: true });
    fs.writeFileSync(outFile, content);
    out = outFile;
  }
  print({
    ok: true,
    expertId: id,
    servedModel: expert.adapter.servedModel,
    from,
    adapter,
    content,
    ...(out ? { out } : {}),
    next: `ollama create ${expert.adapter.servedModel} -f ${out ?? '<saved Modelfile>'}`,
  });
}

async function cmdEval(root, flags) {
  const casesFile = flags._[1];
  if (!casesFile) fail('USAGE', 'Usage: smf eval <cases.json> [--modes routed,base,target,prompt] [--out file]');
  const ws = loadWorkspace(root);
  const modeArg = flags.modes ?? 'routed,base,target';
  const modes = modeArg === 'all'
    ? ['routed', 'base', 'target', 'prompt']
    : String(modeArg).split(',').map((item) => item.trim()).filter(Boolean);
  const quiet = flags.quiet === true;
  const result = await runEvaluation({
    ws,
    cases: path.resolve(casesFile),
    modes,
    endpoint: flags.endpoint,
    timeoutMs: numberFlag(flags, 'timeout'),
    onProgress: quiet ? () => {} : (event) => {
      process.stderr.write(JSON.stringify({ progress: event.caseId, mode: event.mode, ok: event.result.ok, passed: event.result.grade?.passed ?? false }) + '\n');
    },
  });
  if (typeof flags.out === 'string') {
    const outFile = path.resolve(flags.out);
    fs.mkdirSync(path.dirname(outFile), { recursive: true });
    fs.writeFileSync(outFile, JSON.stringify(result, null, 2) + '\n');
  }
  if (flags['summary-only']) print({ ok: true, schema: result.schema, modes: result.modes, summary: result.summary });
  else print({ ok: true, ...result });
}

async function cmdDoctor(root, flags) {
  const checks = [];
  const major = Number(process.versions.node.split('.')[0]);
  checks.push({ name: 'node', ok: major >= 20, detail: process.versions.node });
  let ws;
  try {
    ws = loadWorkspace(root);
    checks.push({ name: 'workspace', ok: true, detail: `${ws.experts.length} experts loaded` });
  } catch (error) {
    checks.push({ name: 'workspace', ok: false, detail: `${error.code || 'SMF_ERROR'}: ${error.message}` });
    print({ ok: true, ready: false, checks });
    process.exitCode = 1;
    return;
  }
  const validation = validateWorkspaceObject(ws);
  checks.push({ name: 'validation', ok: validation.valid, detail: validation.valid ? 'all descriptors valid' : validation.checks.filter((c) => !c.ok).map((c) => c.name).join(', ') });
  if (flags.online) {
    const url = ws.config.base.endpoint.replace(/\/+$/, '') + '/models';
    const apiKey = ws.config.base.apiKeyEnv ? process.env[ws.config.base.apiKeyEnv] : undefined;
    try {
      const response = await fetch(url, {
        headers: { 'user-agent': 'small-model-foundry/0.2.0', ...(apiKey ? { authorization: `Bearer ${apiKey}` } : {}) },
        signal: AbortSignal.timeout(ws.config.base.requestTimeoutMs),
      });
      const text = await response.text();
      let json = null;
      try { json = JSON.parse(text); } catch { /* handled below */ }
      const ids = Array.isArray(json?.data) ? json.data.map((item) => item.id).filter(Boolean).slice(0, 20) : [];
      checks.push({ name: 'endpoint', ok: response.ok, detail: `HTTP ${response.status}; models: ${ids.join(', ') || '(none listed)'}` });
    } catch (error) {
      checks.push({ name: 'endpoint', ok: false, detail: error.name === 'TimeoutError' ? 'timeout' : 'unreachable' });
    }
  } else {
    checks.push({ name: 'endpoint', ok: true, skipped: true, detail: 'not contacted; add --online to probe /models' });
  }
  const ready = checks.every((check) => check.ok || check.skipped);
  print({ ok: true, ready, checks, experts: ws.experts.map((expert) => ({ id: expert.id, adapterKind: expert.adapter.kind })) });
  if (!ready) process.exitCode = 1;
}

function cmdAudit(flags) {
  const root = typeof flags._[1] === 'string' ? flags._[1] : '.';
  const report = buildPrivacyReport(root);
  print({ ok: true, ...report });
  if (!report.pass) process.exitCode = 1;
}

function helpText() {
  return [
    'small-model-foundry (smf) - one base, many lightweight experts, deterministic routing',
    '',
    'Usage: smf <command> [options]',
    '',
    'Commands:',
    '  init [dir]                  Create a starter workspace',
    '  list                        List configured experts',
    '  validate                    Validate descriptors, templates, adapters, datasets',
    '  route                       Show a route without calling a model',
    '  call                        Route and call the selected local model',
    '  dataset <expert>            Build deterministic train/validation files',
    '  train <expert> [--run]      Print a training plan, or run it with --run',
    '  adapter lock <expert>       Hash an existing LoRA file into its lock',
    '  adapter modelfile <expert>  Print or write an Ollama Modelfile for a locked LoRA',
    '  eval <cases.json>           Compare routed, base, target, and prompt modes',
    '  doctor [--online]           Check the workspace and optionally the model server',
    '  audit [dir]                 Scan text files for credential-like strings and personal paths',
    '  mcp                         Run the MCP stdio server (smf_route, smf_call)',
    '  version                     Print the version',
    '',
    'Common options:',
    '  --root <dir>                Workspace directory (default: .)',
    '  --request-file <file>       JSON request: {expert?, intent?, input?, tags?}',
    '  --input <text> | --input-file <file> | stdin',
    '  --expert <id> --intent <id> --tags a,b',
    '  --endpoint <url>            Override the OpenAI-compatible /v1 endpoint',
    '  --json                      Accepted for scripting symmetry; output is JSON by default',
    '',
    'Read README.md for schemas, training adapters, examples, and measurement rules.',
  ].join('\n');
}

export async function runCli(argv) {
  const flags = parseFlags(argv);
  const command = flags._[0];
  const root = typeof flags.root === 'string' ? flags.root : '.';
  if (!command || command === 'help' || flags.help === true) {
    process.stdout.write(helpText() + '\n');
    return;
  }
  if (command === 'version' || command === '--version') {
    print({ ok: true, version: VERSION });
    return;
  }
  if (command === 'init') return cmdInit(flags._[1] ?? root, flags);
  if (command === 'list') return cmdList(root);
  if (command === 'validate') return cmdValidate(root);
  if (command === 'route') return cmdRoute(root, flags);
  if (command === 'call') return cmdCall(root, flags);
  if (command === 'dataset') return cmdDataset(root, flags, flags._[1]);
  if (command === 'train') return cmdTrain(root, flags, flags._[1]);
  if (command === 'adapter') return cmdAdapter(root, flags);
  if (command === 'eval') return cmdEval(root, flags);
  if (command === 'doctor') return cmdDoctor(root, flags);
  if (command === 'audit') return cmdAudit(flags);
  if (command === 'mcp') return runMcpServer({ root });
  fail('UNKNOWN_COMMAND', `Unknown command "${command}"`, { hint: 'Run smf help' });
}
