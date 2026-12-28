import fs from 'node:fs';
import path from 'node:path';
import { canonicalJson, sha256 } from './canonical.mjs';
import { fail } from './errors.mjs';
import { buildMessages } from './prompt.mjs';
import { extractJson, validateJsonSchema } from './schema.mjs';
import { assertInside } from './workspace.mjs';

export const BASE_SYSTEM = 'You are a helpful local assistant. Be concise and follow any requested output format exactly. When JSON is requested, return one JSON value only.';

export function adapterPaths(ws, expert) {
  if (expert.adapter.kind !== 'lora') return null;
  const file = assertInside(expert._dir, expert.adapter.file, `Expert ${expert.id}: adapter.file`);
  return {
    file,
    lock: `${file}.lock.json`,
    relativeFile: path.relative(expert._dir, file).split(path.sep).join('/'),
  };
}

/** Verify an adapter's recorded SHA-256 before it is sent to a model server. */
export function verifyAdapterLock(ws, expert) {
  const paths = adapterPaths(ws, expert);
  if (!paths) return { adapterApplied: false, servedModel: ws.config.base.model };
  if (!fs.existsSync(paths.file) || !fs.statSync(paths.file).isFile()) {
    fail('ADAPTER_FILE_MISSING', `Adapter file for "${expert.id}" is missing`, { expected: expert.adapter.file });
  }
  if (!fs.existsSync(paths.lock) || !fs.statSync(paths.lock).isFile()) {
    fail('ADAPTER_UNLOCKED', `Adapter for "${expert.id}" has no lock file; run: smf adapter lock ${expert.id}`);
  }
  let lock;
  try {
    lock = JSON.parse(fs.readFileSync(paths.lock, 'utf8'));
  } catch {
    fail('ADAPTER_LOCK_INVALID', `Adapter lock is not valid JSON: ${paths.lock}`);
  }
  if (lock.schema !== 'smf.adapter-lock.v1' || lock.expertId !== expert.id || lock.file !== paths.relativeFile) {
    fail('ADAPTER_LOCK_MISMATCH', `Adapter lock does not describe this expert's adapter file`, {
      expertId: expert.id,
      lockedExpert: lock.expertId ?? null,
      lockedFile: lock.file ?? null,
    });
  }
  const bytes = fs.readFileSync(paths.file);
  const actual = sha256(bytes);
  if (lock.sha256 !== actual) {
    fail('ADAPTER_DIGEST_MISMATCH', 'Adapter bytes do not match the lock file', { expected: lock.sha256, actual });
  }
  if (lock.bytes !== bytes.length) {
    fail('ADAPTER_DIGEST_MISMATCH', 'Adapter size does not match the lock file', { expected: lock.bytes, actual: bytes.length });
  }
  return { adapterApplied: true, servedModel: expert.adapter.servedModel };
}

/** Write a lock for an existing adapter. Kept separate so training can call it after producing bytes. */
export function lockAdapter(ws, expert, now = new Date().toISOString()) {
  const paths = adapterPaths(ws, expert);
  if (!paths) fail('NOT_A_LORA_ADAPTER', `Expert "${expert.id}" uses a prompt adapter, not a LoRA file`);
  if (!fs.existsSync(paths.file) || !fs.statSync(paths.file).isFile()) {
    fail('ADAPTER_FILE_MISSING', `Adapter file for "${expert.id}" is missing`, { expected: expert.adapter.file });
  }
  const bytes = fs.readFileSync(paths.file);
  const lock = {
    schema: 'smf.adapter-lock.v1',
    expertId: expert.id,
    file: paths.relativeFile,
    sha256: sha256(bytes),
    bytes: bytes.length,
    lockedAt: now,
  };
  fs.writeFileSync(paths.lock, JSON.stringify(lock, null, 2) + '\n');
  return lock;
}

function endpointUrl(endpoint, suffix = '/chat/completions') {
  const url = new URL(endpoint);
  if (!['http:', 'https:'].includes(url.protocol)) fail('INVALID_ENDPOINT', 'Endpoint must use http or https');
  return endpoint.replace(/\/+$/, '') + suffix;
}

function redact(text, secret) {
  let out = String(text);
  if (secret) out = out.split(secret).join('[REDACTED]');
  return out.slice(0, 500);
}

async function postCompletion({ ws, body, fetchImpl = globalThis.fetch, env = process.env, endpoint, timeoutMs, signal }) {
  if (typeof fetchImpl !== 'function') fail('FETCH_UNAVAILABLE', 'This Node.js runtime has no fetch implementation');
  const apiKey = ws.config.base.apiKeyEnv ? env[ws.config.base.apiKeyEnv] : undefined;
  const headers = {
    'content-type': 'application/json',
    'user-agent': 'small-model-foundry/0.2.0',
    ...(apiKey ? { authorization: `Bearer ${apiKey}` } : {}),
  };
  const url = endpointUrl(endpoint || ws.config.base.endpoint);
  const limit = timeoutMs ?? ws.config.base.requestTimeoutMs;
  let response;
  const requestSignal = signal ? AbortSignal.any([AbortSignal.timeout(limit), signal]) : AbortSignal.timeout(limit);
  try {
    response = await fetchImpl(url, {
      method: 'POST',
      headers,
      body: JSON.stringify(body),
      signal: requestSignal,
    });
  } catch (error) {
    if (signal?.aborted) fail('ABORTED', 'Local model request was aborted', { endpoint: url });
    if (error?.name === 'TimeoutError' || error?.name === 'AbortError') {
      fail('MODEL_TIMEOUT', `Local model request exceeded ${limit} ms`, { endpoint: url, timeoutMs: limit });
    }
    fail('MODEL_UNREACHABLE', `Cannot reach local model endpoint: ${url}`, {
      endpoint: url,
      reason: redact(error?.cause?.message || error?.message || error, apiKey),
    });
  }
  const raw = await response.text();
  let json;
  try {
    json = JSON.parse(raw);
  } catch {
    json = null;
  }
  if (!response.ok) {
    fail('MODEL_HTTP_ERROR', `Local model endpoint returned HTTP ${response.status}`, {
      status: response.status,
      body: redact(json?.error?.message || json?.message || raw, apiKey),
    });
  }
  const content = json?.choices?.[0]?.message?.content;
  if (typeof content !== 'string' || content.trim() === '') {
    fail('MODEL_BAD_RESPONSE', 'Model endpoint did not return non-empty choices[0].message.content', {
      contentType: typeof content,
      hasChoices: Array.isArray(json?.choices),
    });
  }
  return { content, json, finishReason: json?.choices?.[0]?.finish_reason ?? null };
}

function parseAndValidate(expert, content) {
  if (expert.response.format !== 'json') return { value: undefined, content, extractor: null, valid: true };
  const extracted = extractJson(content, expert.response.extract);
  if (expert.response.schema !== undefined) {
    const errors = validateJsonSchema(expert.response.schema, extracted.value);
    if (errors.length) {
      fail('OUTPUT_SCHEMA_MISMATCH', `Model output for "${expert.id}" does not satisfy its response schema`, {
        errors: errors.slice(0, 20),
      });
    }
  }
  return { value: extracted.value, content, extractor: extracted.extractor, valid: true };
}

/**
 * Call one expert. Prompt-only mode uses the shared base without its LoRA file so that
 * "same prompt, no adapter" is directly runnable by the evaluation harness.
 */
export async function callExpert({
  ws,
  expert,
  request,
  endpoint,
  env = process.env,
  fetchImpl = globalThis.fetch,
  promptOnly = false,
  timeoutMs,
  signal,
}) {
  const adapter = promptOnly ? { adapterApplied: false, servedModel: ws.config.base.model } : verifyAdapterLock(ws, expert);
  if (expert.adapter.kind === 'prompt' && expert.adapter.servedModel && !promptOnly) {
    adapter.servedModel = expert.adapter.servedModel;
  }
  const messages = buildMessages(expert, request);
  const maxTokens = Math.min(expert.decode.maxTokens ?? ws.config.limits.maxOutputTokens, ws.config.limits.maxOutputTokens);
  const body = {
    model: adapter.servedModel,
    messages,
    temperature: expert.decode.temperature ?? 0,
    top_p: expert.decode.top_p ?? 1,
    seed: expert.decode.seed ?? 0,
    max_tokens: maxTokens,
    stream: false,
    cache_prompt: false,
    ...(expert.response.format === 'json' ? { response_format: { type: 'json_object' } } : {}),
  };
  const started = performance.now();
  const result = await postCompletion({ ws, body, fetchImpl, env, endpoint, timeoutMs, signal });
  const parsed = parseAndValidate(expert, result.content);
  return {
    schema: 'smf.call-result.v1',
    kind: 'expert',
    expertId: expert.id,
    expertVersion: expert.version,
    servedModel: body.model,
    adapterKind: expert.adapter.kind,
    adapterApplied: adapter.adapterApplied,
    promptOnly,
    content: result.content,
    ...(expert.response.format === 'json' ? { value: parsed.value, extractor: parsed.extractor } : {}),
    finishReason: result.finishReason,
    usage: result.json?.usage ?? null,
    elapsedMs: Math.round(performance.now() - started),
  };
}

export async function callBase({
  ws,
  request,
  endpoint,
  env = process.env,
  fetchImpl = globalThis.fetch,
  timeoutMs,
  signal,
  system = BASE_SYSTEM,
}) {
  const body = {
    model: ws.config.base.model,
    messages: [
      { role: 'system', content: system },
      { role: 'user', content: request.input },
    ],
    temperature: 0,
    top_p: 1,
    seed: 0,
    max_tokens: Math.min(256, ws.config.limits.maxOutputTokens),
    stream: false,
    cache_prompt: false,
  };
  const started = performance.now();
  const result = await postCompletion({ ws, body, fetchImpl, env, endpoint, timeoutMs, signal });
  return {
    schema: 'smf.call-result.v1',
    kind: 'base',
    expertId: null,
    expertVersion: null,
    servedModel: body.model,
    adapterKind: null,
    adapterApplied: false,
    promptOnly: false,
    content: result.content,
    finishReason: result.finishReason,
    usage: result.json?.usage ?? null,
    elapsedMs: Math.round(performance.now() - started),
  };
}

export function resultDigest(result) {
  return sha256(canonicalJson({
    expertId: result.expertId ?? null,
    expertVersion: result.expertVersion ?? null,
    servedModel: result.servedModel,
    content: result.content,
    ...(result.value === undefined ? {} : { value: result.value }),
  }));
}
