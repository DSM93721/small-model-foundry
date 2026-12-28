import readline from 'node:readline';
import { fail } from './errors.mjs';
import { callBase, callExpert } from './runtime.mjs';
import { publicRoute, routeRequest } from './router.mjs';
import { appendTrace } from './trace.mjs';
import { loadWorkspace } from './workspace.mjs';

const VERSION = '0.2.0';
const TOOL_SCHEMA = {
  type: 'object',
  properties: {
    expert: { type: 'string', description: 'Explicit expert id. Omit to use deterministic routing.' },
    intent: { type: 'string', description: 'Structured intent label, for example ticket.triage.' },
    input: { type: 'string', description: 'The user input or task text.' },
    tags: { type: 'array', items: { type: 'string' }, description: 'Routing tags.' },
  },
  additionalProperties: false,
};

const TOOLS = [
  {
    name: 'smf_route',
    description: 'Return the deterministic expert route for a request without calling a model.',
    inputSchema: TOOL_SCHEMA,
  },
  {
    name: 'smf_call',
    description: 'Route a request to one lightweight local expert and return its output, validation result, and route.',
    inputSchema: TOOL_SCHEMA,
  },
];

function asRequest(args) {
  if (args === null || typeof args !== 'object' || Array.isArray(args)) fail('INVALID_TOOL_ARGUMENTS', 'Tool arguments must be an object');
  for (const key of Object.keys(args)) {
    if (!['expert', 'intent', 'input', 'tags'].includes(key)) fail('INVALID_TOOL_ARGUMENTS', `Unknown tool argument "${key}"`);
  }
  if (args.expert !== undefined && typeof args.expert !== 'string') fail('INVALID_TOOL_ARGUMENTS', 'expert must be a string');
  if (args.intent !== undefined && typeof args.intent !== 'string') fail('INVALID_TOOL_ARGUMENTS', 'intent must be a string');
  if (args.input !== undefined && typeof args.input !== 'string') fail('INVALID_TOOL_ARGUMENTS', 'input must be a string');
  if (args.tags !== undefined && (!Array.isArray(args.tags) || args.tags.some((tag) => typeof tag !== 'string'))) {
    fail('INVALID_TOOL_ARGUMENTS', 'tags must be an array of strings');
  }
  return { ...args, input: args.input ?? '' };
}

function toolContent(payload, isError = false) {
  return {
    content: [{ type: 'text', text: JSON.stringify(payload) }],
    structuredContent: payload,
    isError,
  };
}

export function createMcpHandler({ root = '.', env = process.env, fetchImpl = globalThis.fetch, trace = true, log = () => {} } = {}) {
  let ws;
  function workspace() {
    if (!ws) ws = loadWorkspace(root);
    return ws;
  }
  async function dispatch(method, params) {
    if (method === 'initialize') {
      return {
        protocolVersion: params?.protocolVersion || '2024-11-05',
        capabilities: { tools: { listChanged: false } },
        serverInfo: { name: 'small-model-foundry', version: VERSION },
      };
    }
    if (method === 'notifications/initialized' || method === 'notifications/cancelled') return null;
    if (method === 'ping') return {};
    if (method === 'tools/list') return { tools: TOOLS };
    if (method === 'tools/call') {
      const name = params?.name;
      const tool = TOOLS.find((item) => item.name === name);
      if (!tool) throw Object.assign(new Error(`Unknown tool: ${String(name)}`), { rpcCode: -32602 });
      try {
        const request = asRequest(params?.arguments ?? {});
        const state = workspace();
        const route = routeRequest(state, request);
        if (name === 'smf_route') {
          const summary = {
            route: publicRoute(route),
            expert: route.expert ? { id: route.expert.id, version: route.expert.version, adapterKind: route.expert.adapter.kind } : null,
          };
          return toolContent(summary);
        }
        const started = performance.now();
        let result;
        try {
          result = route.expert
            ? await callExpert({ ws: state, expert: route.expert, request: { ...request, input: request.input ?? '' }, env, fetchImpl })
            : await callBase({ ws: state, request: { ...request, input: request.input ?? '' }, env, fetchImpl });
        } catch (error) {
          if (trace) {
            appendTrace(state, {
              op: 'mcp_call', ok: false, errorCode: error.code || 'SMF_ERROR', route: publicRoute(route),
              elapsedMs: Math.round(performance.now() - started),
            });
          }
          throw error;
        }
        if (trace) {
          appendTrace(state, {
            op: 'mcp_call', ok: true, route: publicRoute(route), expertId: result.expertId,
            expertVersion: result.expertVersion, servedModel: result.servedModel, usage: result.usage,
            elapsedMs: result.elapsedMs, content: result.content,
          });
        }
        log(`smf_call ${route.expertId ?? 'base'} ok`);
        return toolContent({ route: publicRoute(route), result });
      } catch (error) {
        return toolContent({ ok: false, error: { code: error.code || 'SMF_ERROR', message: error.message || String(error), ...(error.details === undefined ? {} : { details: error.details }) } }, true);
      }
    }
    throw Object.assign(new Error(`Method not found: ${String(method)}`), { rpcCode: -32601 });
  }
  return async function handle(message) {
    if (!message || typeof message !== 'object' || Array.isArray(message)) {
      return { jsonrpc: '2.0', id: null, error: { code: -32600, message: 'Invalid Request' } };
    }
    const isNotification = message.id === undefined;
    try {
      const result = await dispatch(message.method, message.params);
      if (isNotification) return null;
      return { jsonrpc: '2.0', id: message.id, result };
    } catch (error) {
      if (isNotification) return null;
      return { jsonrpc: '2.0', id: message.id, error: { code: error.rpcCode || -32603, message: error.message || String(error) } };
    }
  };
}

/** Newline-delimited JSON-RPC over stdio. stdout carries protocol messages only. */
export async function runMcpServer({ root = '.', env = process.env, fetchImpl = globalThis.fetch } = {}) {
  const handle = createMcpHandler({ root, env, fetchImpl, log: (text) => process.stderr.write(text + '\n') });
  const rl = readline.createInterface({ input: process.stdin, crlfDelay: Infinity, terminal: false });
  let chain = Promise.resolve();
  for await (const line of rl) {
    if (!line.trim()) continue;
    chain = chain.then(async () => {
      let message;
      try {
        message = JSON.parse(line);
      } catch {
        process.stdout.write(JSON.stringify({ jsonrpc: '2.0', id: null, error: { code: -32700, message: 'Parse error' } }) + '\n');
        return;
      }
      const response = await handle(message);
      if (response) process.stdout.write(JSON.stringify(response) + '\n');
    });
  }
  await chain;
}
