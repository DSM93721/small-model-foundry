import test from 'node:test';
import assert from 'node:assert/strict';
import { completion, jsonExpert, makeWorkspace, stringSchema } from './helpers.mjs';
import { createMcpHandler } from '../src/mcp.mjs';

function fakeFetch(calls) {
  return async (url, options) => {
    const body = JSON.parse(options.body);
    calls.push(body);
    return new Response(JSON.stringify(completion('{"answer":"mcp-ok"}')), { status: 200, headers: { 'content-type': 'application/json' } });
  };
}

test('MCP handler exposes only deterministic route and call tools', async (t) => {
  const root = makeWorkspace(t, { experts: [jsonExpert('answer', stringSchema, { when: { intents: ['answer'] } })] });
  const calls = [];
  const handle = createMcpHandler({ root, fetchImpl: fakeFetch(calls), trace: false, env: {} });
  const initialized = await handle({ jsonrpc: '2.0', id: 1, method: 'initialize', params: { protocolVersion: '2025-06-18' } });
  assert.equal(initialized.result.protocolVersion, '2025-06-18');
  assert.equal(initialized.result.serverInfo.name, 'small-model-foundry');
  assert.deepEqual(initialized.result.capabilities, { tools: { listChanged: false } });
  assert.equal(await handle({ jsonrpc: '2.0', method: 'notifications/initialized' }), null);
  assert.deepEqual((await handle({ jsonrpc: '2.0', id: 2, method: 'ping' })).result, {});
  const listed = await handle({ jsonrpc: '2.0', id: 3, method: 'tools/list' });
  assert.deepEqual(listed.result.tools.map((tool) => tool.name), ['smf_route', 'smf_call']);
  assert.equal(listed.result.tools[0].inputSchema.additionalProperties, false);

  const routed = await handle({ jsonrpc: '2.0', id: 4, method: 'tools/call', params: { name: 'smf_route', arguments: { intent: 'answer', input: 'hello' } } });
  assert.equal(routed.result.isError, false);
  assert.equal(routed.result.structuredContent.route.expertId, 'answer');
  assert.equal(calls.length, 0);

  const called = await handle({ jsonrpc: '2.0', id: 5, method: 'tools/call', params: { name: 'smf_call', arguments: { intent: 'answer', input: 'hello' } } });
  assert.equal(called.result.isError, false);
  assert.equal(called.result.structuredContent.result.value.answer, 'mcp-ok');
  assert.equal(called.result.structuredContent.route.expertId, 'answer');
  assert.equal(calls.length, 1);
  assert.equal(calls[0].model, 'test-base-model.gguf');
});

test('MCP tool failures are structured and protocol failures use JSON-RPC codes', async (t) => {
  const root = makeWorkspace(t, { experts: [jsonExpert('answer', stringSchema, { when: { intents: ['answer'] } })] });
  const handle = createMcpHandler({ root, fetchImpl: fakeFetch([]), trace: false, env: {} });
  const noRoute = await handle({ jsonrpc: '2.0', id: 1, method: 'tools/call', params: { name: 'smf_call', arguments: { input: 'unmatched' } } });
  assert.equal(noRoute.result.isError, true);
  assert.equal(noRoute.result.structuredContent.error.code, 'NO_ROUTE');
  const badArgs = await handle({ jsonrpc: '2.0', id: 2, method: 'tools/call', params: { name: 'smf_route', arguments: { input: 'x', surprise: true } } });
  assert.equal(badArgs.result.isError, true);
  assert.equal(badArgs.result.structuredContent.error.code, 'INVALID_TOOL_ARGUMENTS');
  const unknownTool = await handle({ jsonrpc: '2.0', id: 3, method: 'tools/call', params: { name: 'smf_rm_rf', arguments: {} } });
  assert.equal(unknownTool.error.code, -32602);
  const unknownMethod = await handle({ jsonrpc: '2.0', id: 4, method: 'resources/read' });
  assert.equal(unknownMethod.error.code, -32601);
  const malformed = await handle(['not', 'an', 'object']);
  assert.equal(malformed.error.code, -32600);
});
