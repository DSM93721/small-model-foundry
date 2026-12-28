import test from 'node:test';
import assert from 'node:assert/strict';
import fs from 'node:fs';
import path from 'node:path';
import os from 'node:os';
import { spawn, spawnSync } from 'node:child_process';
import { promisify } from 'node:util';
import { execFile } from 'node:child_process';
import readline from 'node:readline';
import { completion, makeExpert, makeWorkspace, startFakeModel } from './helpers.mjs';

const execFileP = promisify(execFile);
const REPO = path.resolve(import.meta.dirname, '..');
const BIN = path.join(REPO, 'bin', 'smf.mjs');

async function run(args, options = {}) {
  try {
    const { stdout, stderr } = await execFileP(process.execPath, [BIN, ...args], {
      cwd: REPO,
      encoding: 'utf8',
      maxBuffer: 8 * 1024 * 1024,
      ...options,
    });
    return { status: 0, stdout, stderr };
  } catch (error) {
    return { status: error.code, stdout: error.stdout ?? '', stderr: error.stderr ?? '' };
  }
}

function runSync(args) {
  const result = spawnSync(process.execPath, [BIN, ...args], { cwd: REPO, encoding: 'utf8', maxBuffer: 8 * 1024 * 1024 });
  return { status: result.status, stdout: result.stdout, stderr: result.stderr };
}

function tempDir(t) {
  const dir = fs.mkdtempSync(path.join(os.tmpdir(), 'smf-cli-'));
  t.after(() => fs.rmSync(dir, { recursive: true, force: true }));
  return dir;
}

test('init creates a valid workspace and list/route are machine-readable', async (t) => {
  const target = path.join(tempDir(t), 'desk');
  const init = await run(['init', target]);
  assert.equal(init.status, 0);
  assert.equal(JSON.parse(init.stdout).ok, true);
  const validate = await run(['validate', '--root', target]);
  assert.equal(validate.status, 0);
  assert.equal(JSON.parse(validate.stdout).valid, true);
  const listed = JSON.parse((await run(['list', '--root', target])).stdout);
  assert.equal(listed.experts[0].id, 'general');
  const routed = JSON.parse((await run(['route', '--root', target, '--tags', 'unknown,helpful', '--input', 'hi'])).stdout);
  assert.equal(routed.route.mode, 'fallback');
  assert.equal(routed.route.expertId, 'general');
  const again = JSON.parse((await run(['route', '--root', target, '--tags', 'unknown,helpful', '--input', 'hi'])).stdout);
  assert.deepEqual(routed.route, again.route);
});

test('CLI call works through the real HTTP path and returns raw text only on request', async (t) => {
  const target = path.join(tempDir(t), 'desk');
  await run(['init', target]);
  const fake = await startFakeModel(() => ({ status: 200, body: completion('hello from fake') }));
  t.after(fake.close);
  const called = await run(['call', '--root', target, '--input', 'hello', '--endpoint', fake.endpoint, '--no-trace']);
  assert.equal(called.status, 0);
  const payload = JSON.parse(called.stdout);
  assert.equal(payload.result.content, 'hello from fake');
  assert.equal(payload.route.mode, 'fallback');
  const raw = await run(['call', '--root', target, '--input', 'hello', '--endpoint', fake.endpoint, '--no-trace', '--raw']);
  assert.equal(raw.stdout, 'hello from fake\n');
  assert.equal(fake.requests.length, 2);
  assert.equal(fs.existsSync(path.join(target, '.smf', 'traces.jsonl')), false);
});

test('no-route and ambiguity errors exit nonzero with a typed JSON error', async (t) => {
  const noRoute = await run(['call', '--root', path.join(REPO, 'examples'), '--input', 'unmatched text', '--no-trace']);
  assert.equal(noRoute.status, 2);
  assert.equal(JSON.parse(noRoute.stderr).error.code, 'NO_ROUTE');
  const root = makeWorkspace(t, {
    config: {
      schema: 'smf.workspace.v1', name: 'amb', base: { model: 'b.gguf', endpoint: 'http://127.0.0.1:1/v1', contextTokens: 128, requestTimeoutMs: 1000 },
      routing: { fallback: 'reject' }, limits: { maxInputChars: 100, maxOutputTokens: 32, maxTags: 4 }, expertsDir: 'experts',
    },
    experts: [
      { descriptor: makeExpert('x', { when: { anyTags: ['same'] }, priority: 5 }) },
      { descriptor: makeExpert('y', { when: { anyTags: ['same'] }, priority: 5 }) },
    ],
  });
  const ambiguous = await run(['route', '--root', root, '--tags', 'same', '--input', 'x']);
  assert.equal(ambiguous.status, 2);
  assert.equal(JSON.parse(ambiguous.stderr).error.code, 'ROUTE_AMBIGUOUS');
});

test('CLI audit succeeds on clean files and fails on a credential-like string', async (t) => {
  const root = tempDir(t);
  fs.writeFileSync(path.join(root, 'clean.md'), 'nothing private\n');
  const clean = await run(['audit', root]);
  assert.equal(clean.status, 0);
  assert.equal(JSON.parse(clean.stdout).pass, true);
  fs.writeFileSync(path.join(root, 'leak.txt'), 'mail ' + ['person', 'example.org'].join('@'));
  const failed = await run(['audit', root]);
  assert.equal(failed.status, 1);
  const report = JSON.parse(failed.stdout);
  assert.equal(report.pass, false);
  assert.equal(report.findings[0].pattern, 'email');
});

test('adapter lock and modelfile commands produce auditable LoRA serving instructions', async (t) => {
  const root = makeWorkspace(t, {
    experts: [makeExpert('lora-x', {
      adapter: { kind: 'lora', file: 'adapters/x.gguf', servedModel: 'served-lora-x' },
    })],
  });
  fs.mkdirSync(path.join(root, 'experts', 'lora-x', 'adapters'), { recursive: true });
  fs.writeFileSync(path.join(root, 'experts', 'lora-x', 'adapters', 'x.gguf'), 'adapter-bytes');
  const locked = await run(['adapter', 'lock', 'lora-x', '--root', root]);
  assert.equal(locked.status, 0);
  const lock = JSON.parse(locked.stdout).lock;
  assert.equal(lock.expertId, 'lora-x');
  assert.equal(lock.bytes, Buffer.byteLength('adapter-bytes'));
  const modelfilePath = path.join(root, 'Modelfile');
  const generated = await run(['adapter', 'modelfile', 'lora-x', '--root', root, '--out', modelfilePath]);
  assert.equal(generated.status, 0);
  const payload = JSON.parse(generated.stdout);
  assert.equal(payload.servedModel, 'served-lora-x');
  assert.match(payload.content, /^FROM test-base-model\.gguf$/m);
  assert.match(payload.content, /^ADAPTER .*x\.gguf$/m);
  assert.match(payload.content, /^PARAMETER num_ctx 1024$/m);
  assert.equal(fs.readFileSync(modelfilePath, 'utf8'), payload.content);
});

test('CLI MCP stdio server answers initialize, tools/list, and tools/call', async (t) => {
  const target = path.join(tempDir(t), 'desk');
  await run(['init', target]);
  const child = spawn(process.execPath, [BIN, 'mcp', '--root', target], { cwd: REPO, stdio: ['pipe', 'pipe', 'pipe'] });
  let stderr = '';
  child.stderr.on('data', (chunk) => { stderr += chunk; });
  const messages = [];
  const waiters = [];
  const rl = readline.createInterface({ input: child.stdout });
  rl.on('line', (line) => {
    messages.push(JSON.parse(line));
    while (waiters.length && messages.length >= waiters[0].count) waiters.shift().resolve(messages.slice());
  });
  const waitFor = (count, ms = 15000) => new Promise((resolve, reject) => {
    if (messages.length >= count) return resolve(messages.slice());
    const timer = setTimeout(() => reject(new Error(`timeout waiting for ${count} messages; got ${messages.length}; stderr=${stderr}`)), ms);
    waiters.push({ count, resolve: (value) => { clearTimeout(timer); resolve(value); } });
  });
  t.after(() => { rl.close(); child.kill(); });
  child.stdin.write(JSON.stringify({ jsonrpc: '2.0', id: 1, method: 'initialize', params: { protocolVersion: '2025-06-18' } }) + '\n');
  child.stdin.write(JSON.stringify({ jsonrpc: '2.0', method: 'notifications/initialized' }) + '\n');
  child.stdin.write(JSON.stringify({ jsonrpc: '2.0', id: 2, method: 'tools/list' }) + '\n');
  child.stdin.write(JSON.stringify({ jsonrpc: '2.0', id: 3, method: 'tools/call', params: { name: 'smf_route', arguments: { input: 'hello' } } }) + '\n');
  const got = await waitFor(3);
  assert.deepEqual(got.map((message) => message.id), [1, 2, 3]);
  assert.equal(got[0].result.serverInfo.name, 'small-model-foundry');
  assert.deepEqual(got[1].result.tools.map((tool) => tool.name), ['smf_route', 'smf_call']);
  assert.equal(got[2].result.structuredContent.route.expertId, 'general');
  child.stdin.end();
});

test('eval creates missing output parents and compares all requested modes', async (t) => {
  const root = path.join(tempDir(t), 'desk');
  await run(['init', root]);
  const configFile = path.join(root, 'foundry.json');
  const casesFile = path.join(root, 'cases.json');
  fs.writeFileSync(casesFile, JSON.stringify({
    schema: 'smf.cases.v1',
    cases: [{
      id: 'one', target: 'general', request: { input: 'hello' },
      expect: { contains: ['from fake', 'eval'], notContains: ['FORBIDDEN'] },
    }],
  }));
  const fake = await startFakeModel(() => ({ status: 200, body: completion('from fake evaluator') }));
  t.after(fake.close);
  const config = JSON.parse(fs.readFileSync(configFile, 'utf8'));
  config.base.endpoint = fake.endpoint;
  fs.writeFileSync(configFile, JSON.stringify(config, null, 2));
  const outFile = path.join(root, 'nested', 'deeper', 'result.json');
  const result = await run(['eval', casesFile, '--root', root, '--modes', 'routed,base,target', '--out', outFile, '--quiet']);
  assert.equal(result.status, 0, result.stderr);
  const saved = JSON.parse(fs.readFileSync(outFile, 'utf8'));
  assert.equal(saved.schema, 'smf.eval-result.v1');
  assert.deepEqual(saved.modes, ['routed', 'base', 'target']);
  assert.equal(saved.summary.routed.passed, 1);
  assert.equal(saved.summary.routed.routeCorrect, 1);
  assert.equal(saved.summary.base.passed, 1);
  assert.equal(saved.summary.target.passed, 1);
  assert.ok(fake.requests.length >= 3);
});
