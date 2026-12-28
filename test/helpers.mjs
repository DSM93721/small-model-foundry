import fs from 'node:fs';
import http from 'node:http';
import os from 'node:os';
import path from 'node:path';

export const BASE_MODEL = 'test-base-model.gguf';
export const ENDPOINT = 'http://127.0.0.1:1/v1';

export function baseConfig(overrides = {}) {
  return {
    schema: 'smf.workspace.v1',
    name: 'test-workspace',
    base: {
      model: BASE_MODEL,
      endpoint: ENDPOINT,
      contextTokens: 1024,
      requestTimeoutMs: 2000,
    },
    routing: { fallback: 'reject' },
    limits: { maxInputChars: 2000, maxOutputTokens: 128, maxTags: 8 },
    expertsDir: 'experts',
    traceFile: '.smf/traces.jsonl',
    ...overrides,
  };
}

export function makeExpert(id, overrides = {}) {
  return {
    schema: 'smf.expert.v1',
    id,
    version: '1.0.0',
    description: `Test expert ${id}`,
    adapter: { kind: 'prompt' },
    system: `You are expert ${id}.`,
    userTemplate: '{{input}}',
    response: { format: 'text' },
    decode: { temperature: 0, top_p: 1, seed: 0, maxTokens: 64 },
    ...overrides,
  };
}

export function jsonExpert(id, schema, overrides = {}) {
  return makeExpert(id, {
    system: `You are expert ${id}. Return one JSON object.`,
    response: { format: 'json', extract: 'strict', schema },
    ...overrides,
  });
}

export const stringSchema = {
  type: 'object',
  additionalProperties: false,
  required: ['answer'],
  properties: { answer: { type: 'string' } },
};

/** Create a self-contained workspace. expert.entries is [{ dir?, descriptor }]. */
export function makeWorkspace(t, { config = baseConfig(), experts = [] } = {}) {
  const root = fs.mkdtempSync(path.join(os.tmpdir(), 'smf-test-'));
  fs.mkdirSync(path.join(root, 'experts'), { recursive: true });
  fs.writeFileSync(path.join(root, 'foundry.json'), JSON.stringify(config, null, 2));
  for (const item of experts) {
    const descriptor = item.descriptor ? item : { descriptor: item };
    const dir = path.join(root, 'experts', descriptor.dir ?? descriptor.descriptor.id);
    fs.mkdirSync(dir, { recursive: true });
    fs.writeFileSync(path.join(dir, 'expert.json'), JSON.stringify(descriptor.descriptor, null, 2));
  }
  t.after(() => fs.rmSync(root, { recursive: true, force: true }));
  return root;
}

export async function startFakeModel(handler) {
  const requests = [];
  const server = http.createServer(async (req, res) => {
    const chunks = [];
    for await (const chunk of req) chunks.push(chunk);
    const raw = Buffer.concat(chunks).toString('utf8');
    let body = null;
    try { body = JSON.parse(raw); } catch { /* some tests send invalid bodies */ }
    const entry = { method: req.method, url: req.url, headers: req.headers, body, raw };
    requests.push(entry);
    try {
      const reply = await handler(entry, requests.length - 1);
      if (reply.delayMs) await new Promise((resolve) => setTimeout(resolve, reply.delayMs));
      const status = reply.status ?? 200;
      res.writeHead(status, { 'content-type': 'application/json' });
      res.end(typeof reply.body === 'string' ? reply.body : JSON.stringify(reply.body));
    } catch (error) {
      res.writeHead(500, { 'content-type': 'application/json' });
      res.end(JSON.stringify({ error: { message: String(error.message || error) } }));
    }
  });
  await new Promise((resolve) => server.listen(0, '127.0.0.1', resolve));
  const address = server.address();
  return {
    requests,
    endpoint: `http://127.0.0.1:${address.port}/v1`,
    close: () => new Promise((resolve) => server.close(resolve)),
  };
}

export function completion(content, { usage, finish = 'stop' } = {}) {
  return {
    id: 'fake-completion',
    choices: [{ index: 0, message: { role: 'assistant', content }, finish_reason: finish }],
    usage: usage ?? { prompt_tokens: 12, completion_tokens: 4, total_tokens: 16 },
  };
}

export function jsonResponse(content, options) {
  return { status: 200, body: completion(content, options) };
}
