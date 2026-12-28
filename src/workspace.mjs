import fs from 'node:fs';
import path from 'node:path';
import { canonicalJson, isRecord, sha256 } from './canonical.mjs';
import { fail } from './errors.mjs';
import { assertTemplate } from './prompt.mjs';

export const WORKSPACE_SCHEMA = 'smf.workspace.v1';
export const EXPERT_SCHEMA = 'smf.expert.v1';
const EXPERT_ID = /^[a-z][a-z0-9]*(?:-[a-z0-9]+)*$/;
const WHEN_KEYS = new Set(['intents', 'anyTags', 'allTags', 'anyKeywords', 'allKeywords']);
const ADAPTER_KINDS = new Set(['prompt', 'lora']);
const EXTRACT_MODES = new Set(['strict', 'fence']);

function readJson(file, label) {
  let text;
  try {
    text = fs.readFileSync(file, 'utf8');
  } catch (error) {
    fail('FILE_READ_FAILED', `Cannot read ${label}: ${file}`, { reason: error.code || String(error) });
  }
  try {
    return JSON.parse(text);
  } catch (error) {
    fail('INVALID_JSON', `${label} is not valid JSON: ${file}`, { reason: error.message });
  }
}

function requireString(value, field, { min = 1, max = 100_000 } = {}) {
  if (typeof value !== 'string' || value.trim().length < min || value.length > max) {
    fail('INVALID_WORKSPACE', `${field} must be a string with length ${min}..${max}`);
  }
  return value;
}

function optionalBoolean(value, field) {
  if (value !== undefined && typeof value !== 'boolean') fail('INVALID_WORKSPACE', `${field} must be a boolean`);
}

function numeric(value, field, { integer = false, min = -Infinity, max = Infinity } = {}) {
  if (value === undefined) return;
  if (typeof value !== 'number' || !Number.isFinite(value) || (integer && !Number.isInteger(value)) || value < min || value > max) {
    fail('INVALID_WORKSPACE', `${field} must be ${integer ? 'an integer' : 'a number'} in [${min}, ${max}]`);
  }
}

function stringList(value, field, { allowEmpty = false, maxItems = 256, maxLength = 256 } = {}) {
  if (!Array.isArray(value) || (!allowEmpty && value.length === 0) || value.length > maxItems) {
    fail('INVALID_WORKSPACE', `${field} must be an array of 1..${maxItems} strings`);
  }
  const out = [];
  for (const item of value) {
    if (typeof item !== 'string' || !item.trim() || item.length > maxLength) {
      fail('INVALID_WORKSPACE', `${field} must contain non-empty strings of at most ${maxLength} characters`);
    }
    const normalized = item.normalize('NFKC').trim();
    if (!allowEmpty && normalized.length === 0) fail('INVALID_WORKSPACE', `${field} contains an empty string`);
    out.push(normalized);
  }
  return [...new Set(out)];
}

export function assertInside(baseDir, relativePath, label) {
  if (typeof relativePath !== 'string' || !relativePath || path.isAbsolute(relativePath)) {
    fail('INVALID_PATH', `${label} must be a relative path`);
  }
  const base = path.resolve(baseDir);
  const target = path.resolve(base, relativePath);
  const rel = path.relative(base, target);
  if (rel === '' || rel.startsWith('..') || path.isAbsolute(rel)) {
    fail('PATH_ESCAPE', `${label} must stay inside ${base}`, { relativePath });
  }
  return target;
}

function validateWhen(when, id) {
  if (when === undefined) return undefined;
  if (!isRecord(when)) fail('INVALID_EXPERT', `Expert ${id}: "when" must be an object`);
  const keys = Object.keys(when);
  if (keys.length === 0) fail('INVALID_EXPERT', `Expert ${id}: an empty "when" would match everything; omit it for explicit-only or add conditions`);
  for (const key of keys) {
    if (!WHEN_KEYS.has(key)) fail('INVALID_EXPERT', `Expert ${id}: unknown routing condition "${key}"`);
    if (key === 'intents') stringList(when[key], `Expert ${id}: when.intents`);
    else stringList(when[key], `Expert ${id}: when.${key}`, { maxItems: 512 });
  }
  return when;
}

function validateAdapter(adapter, id) {
  if (!isRecord(adapter) || !ADAPTER_KINDS.has(adapter.kind)) {
    fail('INVALID_EXPERT', `Expert ${id}: adapter.kind must be "prompt" or "lora"`);
  }
  if (adapter.kind === 'lora') {
    requireString(adapter.file, `Expert ${id}: adapter.file`, { max: 512 });
  } else if (adapter.file !== undefined) {
    fail('INVALID_EXPERT', `Expert ${id}: a prompt adapter must not declare adapter.file`);
  }
  if (adapter.kind === 'lora') {
    requireString(adapter.servedModel, `Expert ${id}: adapter.servedModel`, { max: 256 });
  }
  if (adapter.servedModel !== undefined) requireString(adapter.servedModel, `Expert ${id}: adapter.servedModel`, { max: 256 });
  numeric(adapter.scale, `Expert ${id}: adapter.scale`, { min: 0, max: 4 });
  return adapter;
}

function validateResponse(response, id) {
  if (response === undefined) return { format: 'text', extract: 'strict' };
  if (!isRecord(response)) fail('INVALID_EXPERT', `Expert ${id}: response must be an object`);
  const format = response.format ?? 'text';
  if (!['text', 'json'].includes(format)) fail('INVALID_EXPERT', `Expert ${id}: response.format must be "text" or "json"`);
  const extract = response.extract ?? 'strict';
  if (!EXTRACT_MODES.has(extract)) fail('INVALID_EXPERT', `Expert ${id}: response.extract must be "strict" or "fence"`);
  if (response.schema !== undefined && format !== 'json') {
    fail('INVALID_EXPERT', `Expert ${id}: response.schema requires response.format "json"`);
  }
  if (response.schema !== undefined && (!isRecord(response.schema) && typeof response.schema !== 'boolean')) {
    fail('INVALID_EXPERT', `Expert ${id}: response.schema must be an object or boolean`);
  }
  return { format, extract, ...(response.schema === undefined ? {} : { schema: response.schema }) };
}

function validateTraining(training, id) {
  if (training === undefined) return undefined;
  if (!isRecord(training)) fail('INVALID_EXPERT', `Expert ${id}: training must be an object`);
  requireString(training.dataset, `Expert ${id}: training.dataset`, { max: 512 });
  stringList(training.modules ?? ['attn_q', 'attn_k', 'attn_v', 'attn_o'], `Expert ${id}: training.modules`, { maxItems: 16 });
  numeric(training.rank ?? 8, `Expert ${id}: training.rank`, { integer: true, min: 1, max: 256 });
  numeric(training.alpha ?? 16, `Expert ${id}: training.alpha`, { min: 0.01, max: 1024 });
  numeric(training.epochs ?? 1, `Expert ${id}: training.epochs`, { integer: true, min: 1, max: 100 });
  numeric(training.learningRate ?? 0.0001, `Expert ${id}: training.learningRate`, { min: 1e-10, max: 1 });
  numeric(training.contextSize ?? 512, `Expert ${id}: training.contextSize`, { integer: true, min: 32, max: 32768 });
  numeric(training.batchSize ?? 512, `Expert ${id}: training.batchSize`, { integer: true, min: 1, max: 65536 });
  numeric(training.seed ?? 42, `Expert ${id}: training.seed`, { integer: true, min: 0, max: 2 ** 31 - 1 });
  if (training.valRatio !== undefined) numeric(training.valRatio, `Expert ${id}: training.valRatio`, { min: 0.05, max: 0.5 });
  if (training.splitSeed !== undefined) requireString(training.splitSeed, `Expert ${id}: training.splitSeed`, { max: 256 });
  if (training.template !== undefined) requireString(training.template, `Expert ${id}: training.template`, { max: 20_000 });
  if (training.command !== undefined) {
    if (!Array.isArray(training.command) || training.command.length === 0 || training.command.length > 64) {
      fail('INVALID_EXPERT', `Expert ${id}: training.command must be a non-empty argv array`);
    }
    for (const part of training.command) requireString(part, `Expert ${id}: training.command[]`, { max: 2000 });
  }
  if (training.trainer !== undefined) requireString(training.trainer, `Expert ${id}: training.trainer`, { max: 512 });
  return training;
}

export function validateExpert(raw, { file = '<inline>' } = {}) {
  if (!isRecord(raw)) fail('INVALID_EXPERT', `Expert descriptor must be an object: ${file}`);
  if (raw.schema !== EXPERT_SCHEMA) fail('INVALID_EXPERT', `Expert ${file}: schema must be "${EXPERT_SCHEMA}"`);
  if (typeof raw.id !== 'string' || raw.id.length > 48 || !EXPERT_ID.test(raw.id)) {
    fail('INVALID_EXPERT', `Expert ${file}: id must be lower-kebab-case, at most 48 characters`);
  }
  requireString(raw.version, `Expert ${raw.id}: version`, { max: 64 });
  requireString(raw.description, `Expert ${raw.id}: description`, { max: 4000 });
  requireString(raw.system, `Expert ${raw.id}: system`, { min: 2, max: 100_000 });
  requireString(raw.userTemplate ?? '{{input}}', `Expert ${raw.id}: userTemplate`, { max: 20_000 });
  assertTemplate(raw.userTemplate ?? '{{input}}', `Expert ${raw.id}: userTemplate`);
  optionalBoolean(raw.enabled, `Expert ${raw.id}: enabled`);
  numeric(raw.priority ?? 0, `Expert ${raw.id}: priority`, { integer: true, min: -10000, max: 10000 });
  const when = validateWhen(raw.when, raw.id);
  const adapter = validateAdapter(raw.adapter, raw.id);
  const response = validateResponse(raw.response, raw.id);
  const decode = raw.decode ?? {};
  if (!isRecord(decode)) fail('INVALID_EXPERT', `Expert ${raw.id}: decode must be an object`);
  numeric(decode.temperature, `Expert ${raw.id}: decode.temperature`, { min: 0, max: 2 });
  numeric(decode.top_p, `Expert ${raw.id}: decode.top_p`, { min: 0, max: 1 });
  numeric(decode.seed, `Expert ${raw.id}: decode.seed`, { integer: true, min: 0, max: 2 ** 31 - 1 });
  numeric(decode.maxTokens, `Expert ${raw.id}: decode.maxTokens`, { integer: true, min: 1, max: 32768 });
  if (raw.dataset !== undefined) requireString(raw.dataset, `Expert ${raw.id}: dataset`, { max: 512 });
  const training = validateTraining(raw.training, raw.id);
  return {
    ...raw,
    enabled: raw.enabled !== false,
    priority: raw.priority ?? 0,
    userTemplate: raw.userTemplate ?? '{{input}}',
    adapter,
    response,
    decode,
    ...(when === undefined ? {} : { when }),
    ...(training === undefined ? {} : { training }),
    _file: file,
  };
}

function validateConfig(raw) {
  if (!isRecord(raw) || raw.schema !== WORKSPACE_SCHEMA) fail('INVALID_WORKSPACE', `foundry.json schema must be "${WORKSPACE_SCHEMA}"`);
  if (!isRecord(raw.base)) fail('INVALID_WORKSPACE', 'foundry.json: "base" must be an object');
  requireString(raw.base.model, 'base.model', { max: 256 });
  requireString(raw.base.endpoint, 'base.endpoint', { max: 2048 });
  let url;
  try {
    url = new URL(raw.base.endpoint);
  } catch {
    fail('INVALID_WORKSPACE', 'base.endpoint must be an absolute http(s) URL');
  }
  if (!['http:', 'https:'].includes(url.protocol)) fail('INVALID_WORKSPACE', 'base.endpoint must use http or https');
  if (raw.base.apiKeyEnv !== undefined) requireString(raw.base.apiKeyEnv, 'base.apiKeyEnv', { max: 128 });
  numeric(raw.base.contextTokens ?? 2048, 'base.contextTokens', { integer: true, min: 64, max: 2_000_000 });
  numeric(raw.base.requestTimeoutMs ?? 120000, 'base.requestTimeoutMs', { integer: true, min: 100, max: 3_600_000 });
  const routing = raw.routing ?? {};
  if (!isRecord(routing)) fail('INVALID_WORKSPACE', 'routing must be an object');
  const fallback = routing.fallback ?? 'reject';
  if (typeof fallback !== 'string' || (!['reject', 'base'].includes(fallback) && !EXPERT_ID.test(fallback))) {
    fail('INVALID_WORKSPACE', 'routing.fallback must be "reject", "base", or an expert id');
  }
  const limits = raw.limits ?? {};
  if (!isRecord(limits)) fail('INVALID_WORKSPACE', 'limits must be an object');
  numeric(limits.maxInputChars ?? 12000, 'limits.maxInputChars', { integer: true, min: 1, max: 2_000_000 });
  numeric(limits.maxOutputTokens ?? 512, 'limits.maxOutputTokens', { integer: true, min: 1, max: 32768 });
  numeric(limits.maxTags ?? 32, 'limits.maxTags', { integer: true, min: 1, max: 256 });
  if (raw.expertsDir !== undefined) requireString(raw.expertsDir, 'expertsDir', { max: 512 });
  if (raw.traceFile !== undefined) requireString(raw.traceFile, 'traceFile', { max: 512 });
  return { ...raw, routing: { ...routing, fallback }, limits: { ...limits, maxInputChars: limits.maxInputChars ?? 12000, maxOutputTokens: limits.maxOutputTokens ?? 512, maxTags: limits.maxTags ?? 32 } };
}

export function loadExpert(expertDir, fileName = 'expert.json') {
  const file = path.join(expertDir, fileName);
  const raw = readJson(file, 'expert descriptor');
  if (!isRecord(raw)) fail('INVALID_EXPERT', `expert descriptor must be an object: ${file}`);
  return validateExpert(raw, { file: file.split(path.sep).join('/') });
}

export function loadWorkspace(rootInput = '.') {
  const root = path.resolve(rootInput);
  const configFile = path.join(root, 'foundry.json');
  const config = validateConfig(readJson(configFile, 'workspace config'));
  const expertsDir = assertInside(root, config.expertsDir ?? 'experts', 'expertsDir');
  if (!fs.existsSync(expertsDir) || !fs.statSync(expertsDir).isDirectory()) {
    fail('WORKSPACE_MISSING_EXPERTS', `Experts directory not found: ${expertsDir}`);
  }
  const experts = [];
  const byId = new Map();
  for (const entry of fs.readdirSync(expertsDir, { withFileTypes: true }).sort((a, b) => a.name.localeCompare(b.name))) {
    if (!entry.isDirectory()) continue;
    const dir = path.join(expertsDir, entry.name);
    const descriptor = path.join(dir, 'expert.json');
    if (!fs.existsSync(descriptor)) continue;
    const expert = loadExpert(dir);
    if (byId.has(expert.id)) fail('DUPLICATE_EXPERT_ID', `Duplicate expert id: ${expert.id}`);
    byId.set(expert.id, { ...expert, _dir: dir });
    experts.push(byId.get(expert.id));
  }
  if (experts.length === 0) fail('WORKSPACE_MISSING_EXPERTS', 'No experts with expert.json were found');
  experts.sort((a, b) => a.id.localeCompare(b.id));
  const fallback = config.routing.fallback;
  if (fallback !== 'reject' && fallback !== 'base') {
    const target = byId.get(fallback);
    if (!target) fail('INVALID_WORKSPACE', `routing.fallback refers to unknown expert "${fallback}"`);
    if (!target.enabled) fail('INVALID_WORKSPACE', `routing.fallback refers to disabled expert "${fallback}"`);
  }
  return { root, config, experts, byId, expertsDir };
}

/** Hash only fields that can change routing. Expert directory order cannot affect it. */
export function workspaceFingerprint(ws) {
  return sha256(canonicalJson({
    schema: 'smf.routing-fingerprint.v1',
    fallback: ws.config.routing.fallback,
    experts: ws.experts.map((expert) => ({
      id: expert.id,
      enabled: expert.enabled,
      priority: expert.priority,
      ...(expert.when ? { when: expert.when } : {}),
    })),
  }));
}
