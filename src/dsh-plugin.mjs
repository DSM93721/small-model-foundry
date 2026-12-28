import path from 'node:path';
import { isRecord } from './canonical.mjs';
import { fail } from './errors.mjs';
import { callBase, callExpert, resultDigest, verifyAdapterLock } from './runtime.mjs';
import { explainRoute, normalizeRequest, publicRoute, routeRequest } from './router.mjs';
import { appendTrace } from './trace.mjs';
import { buildTrainingPlan, runTrainingAsync } from './training.mjs';
import { loadWorkspace } from './workspace.mjs';

export const name = 'tool-small-model-foundry';
export const inject = ['tools'];

const PACKAGE_ROOT = path.resolve(import.meta.dirname, '..');
const REQUEST_PROPERTIES = {
  expert: { type: 'string', description: '显式专家 id；不确定时省略，让确定性路由器按 intent/tags/关键词 选择。' },
  intent: { type: 'string', description: '结构化意图，例如 ticket.triage、invoice.extract、reply.draft。优先填这个。' },
  input: { type: 'string', description: '要交给本地小模型的原始输入文本。' },
  tags: { type: 'array', items: { type: 'string' }, description: '可选的领域/路由标签。' },
};

function toolSchema(extra = {}) {
  return { type: 'object', properties: { ...REQUEST_PROPERTIES, ...extra }, additionalProperties: false };
}

function asRequest(args, { requireInput = false } = {}) {
  if (!isRecord(args)) fail('INVALID_REQUEST', 'Tool arguments must be an object');
  for (const key of Object.keys(args)) {
    if (!['expert', 'intent', 'input', 'tags'].includes(key)) fail('INVALID_REQUEST', `Unknown request field "${key}"`);
  }
  if (args.expert !== undefined && typeof args.expert !== 'string') fail('INVALID_REQUEST', 'expert must be a string');
  if (args.intent !== undefined && typeof args.intent !== 'string') fail('INVALID_REQUEST', 'intent must be a string');
  if (args.input !== undefined && typeof args.input !== 'string') fail('INVALID_REQUEST', 'input must be a string');
  if (args.tags !== undefined && (!Array.isArray(args.tags) || args.tags.some((tag) => typeof tag !== 'string'))) {
    fail('INVALID_REQUEST', 'tags must be an array of strings');
  }
  const request = { ...args, input: args.input ?? '' };
  if (requireInput && !request.input.trim()) fail('INPUT_REQUIRED', 'Provide input with the task text');
  return request;
}

function toolOutput(payload) {
  return { ...payload, text: JSON.stringify(payload) };
}

function outputDefinition(meta = () => ({})) {
  return {
    schema: { type: 'object' },
    render: (_args, value) => [{ type: 'text', text: value.text }],
    presentationMeta: (_args, value) => meta(value),
  };
}

/** Build plain ToolDefinition objects; exported so tests and other hosts can reuse them. */
export function buildToolDefinitions({ config = {}, env = process.env, fetchImpl = globalThis.fetch } = {}) {
  const configured = typeof config?.workspace === 'string' && config.workspace.trim() ? config.workspace.trim() : 'examples';
  const workspaceRoot = path.isAbsolute(configured) ? configured : path.resolve(PACKAGE_ROOT, configured);
  const workspace = () => loadWorkspace(workspaceRoot);

  const experts = {
    name: 'smf_experts',
    description: '列出已配置的本地小模型专家、底座模型端点、每个专家的适用条件与训练就绪状态。判断一个任务是否该交给本地小模型、或需要专家 id/intent 时，先调用本工具。',
    parameters: { type: 'object', properties: {}, additionalProperties: false },
    output: outputDefinition((value) => ({ experts: value.counts })),
    host: 'bound',
    isConcurrencySafe: () => true,
    async execute() {
      const ws = workspace();
      const views = ws.experts.map((expert) => {
        let adapterReady = true;
        let adapterError = null;
        if (expert.adapter.kind === 'lora') {
          try {
            verifyAdapterLock(ws, expert);
          } catch (error) {
            adapterReady = false;
            adapterError = { code: error.code || 'SMF_ERROR', message: error.message || String(error) };
          }
        }
        return {
          id: expert.id,
          version: expert.version,
          description: expert.description,
          adapterKind: expert.adapter.kind,
          servedModel: expert.adapter.servedModel ?? ws.config.base.model,
          priority: expert.priority,
          enabled: expert.enabled,
          routable: Boolean(expert.when),
          when: expert.when ?? null,
          trainable: Boolean(expert.training),
          adapterReady,
          ...(adapterError ? { adapterError } : {}),
        };
      });
      const payload = {
        schema: 'smf.dsh-experts.v1',
        workspace: path.basename(ws.root),
        base: { model: ws.config.base.model, endpoint: ws.config.base.endpoint },
        routing: ws.config.routing,
        experts: views,
        counts: {
          total: views.length,
          enabled: views.filter((view) => view.enabled).length,
          routable: views.filter((view) => view.enabled && view.routable).length,
          adapterReady: views.filter((view) => view.enabled && view.adapterReady).length,
        },
        howToDelegate: '如果用户明确要求调用本地小模型，或任务匹配某专家的 when 条件，用 smf_call；不确定选哪个专家时传 intent/tags/input，不要自己猜 expert id。smf_route 只预览选择，不调用模型。',
      };
      return toolOutput(payload, { counts: payload.counts });
    },
  };

  const route = {
    name: 'smf_route',
    description: '用确定性规则预览本地专家选择，不调用模型、不消耗本地推理。用于在 smf_call 前确认路由；它不决定大模型是否应该委托，只回答“该交给哪个专家”。',
    parameters: toolSchema(),
    output: outputDefinition((value) => ({ expertId: value.route?.expertId ?? null, mode: value.route?.mode })),
    host: 'bound',
    isConcurrencySafe: () => true,
    async execute(args, exec) {
      if (exec?.signal?.aborted) fail('ABORTED', 'smf_route aborted before start');
      const raw = asRequest(args ?? {});
      const ws = workspace();
      const routed = routeRequest(ws, raw);
      const explained = explainRoute(ws, raw);
      const payload = {
        schema: 'smf.dsh-route.v1',
        route: publicRoute(routed),
        expert: routed.expert ? {
          id: routed.expert.id,
          version: routed.expert.version,
          adapterKind: routed.expert.adapter.kind,
          description: routed.expert.description,
        } : null,
        matches: explained.matches.map(({ id, priority, matched, failed }) => ({ id, priority, matched, failed })),
      };
      return toolOutput(payload, { expertId: routed.expertId, mode: routed.mode });
    },
  };

  const call = {
    name: 'smf_call',
    description: '把一条任务交给本地小模型专家：按确定性规则选专家，调用配置的本地 OpenAI 兼容端点，校验响应结构并记录哈希轨迹。用户明确要求本地小模型，或任务匹配 smf_experts 中某专家的 when 条件时使用。输入必须包含要处理的文本。',
    parameters: toolSchema(),
    output: outputDefinition((value) => ({ expertId: value.route?.expertId ?? null, mode: value.route?.mode, adapterApplied: value.result?.adapterApplied })),
    host: 'bound',
    isConcurrencySafe: () => false,
    async execute(args, exec) {
      if (exec?.signal?.aborted) fail('ABORTED', 'smf_call aborted before start');
      const ws = workspace();
      const request = normalizeRequest(asRequest(args ?? {}, { requireInput: true }), ws);
      const routed = routeRequest(ws, request);
      const started = performance.now();
      let result;
      try {
        result = routed.expert
          ? await callExpert({ ws, expert: routed.expert, request, env, fetchImpl, signal: exec?.signal })
          : await callBase({ ws, request, env, fetchImpl, signal: exec?.signal });
      } catch (error) {
        appendTrace(ws, {
          op: 'dsh_call', ok: false, errorCode: error.code || 'SMF_ERROR', route: publicRoute(routed),
          elapsedMs: Math.round(performance.now() - started),
        });
        throw error;
      }
      appendTrace(ws, {
        op: 'dsh_call', ok: true, route: publicRoute(routed), expertId: result.expertId,
        expertVersion: result.expertVersion, servedModel: result.servedModel, adapterApplied: result.adapterApplied,
        usage: result.usage, elapsedMs: result.elapsedMs, content: result.content, resultSha256: resultDigest(result),
      });
      const payload = { schema: 'smf.dsh-call.v1', route: publicRoute(routed), expert: routed.expert ? { id: routed.expert.id, version: routed.expert.version } : null, result };
      return toolOutput(payload, { expertId: result.expertId, mode: routed.mode });
    },
  };

  const train = {
    name: 'smf_train',
    description: '为指定的 LoRA 专家生成确定性 train/validation 数据与可审计训练计划。只有 run=true 时才执行工作区声明的真实训练器并锁定适配器；这可能耗时数分钟到数小时。先不带 run 查看计划。不会使用假训练器。',
    parameters: {
      type: 'object',
      properties: {
        expert: { type: 'string', description: '要训练的 LoRA 专家 id。' },
        run: { type: 'boolean', description: 'false/省略：只生成计划；true：执行真实训练器并锁定产物。' },
        overwrite: { type: 'boolean', description: '已有适配器时是否允许替换，默认 false。' },
        baseModel: { type: 'string', description: '底座 GGUF 路径；相对路径按工作区根目录解析。' },
        trainer: { type: 'string', description: '可选训练器可执行文件覆盖；默认取专家或环境设置。' },
      },
      required: ['expert'],
      additionalProperties: false,
    },
    output: outputDefinition((value) => ({ expertId: value.plan?.expertId ?? value.result?.expertId, run: value.run })),
    host: 'bound',
    isConcurrencySafe: () => false,
    async execute(args, exec) {
      if (!isRecord(args)) fail('INVALID_REQUEST', 'Tool arguments must be an object');
      for (const key of Object.keys(args)) {
        if (!['expert', 'run', 'overwrite', 'baseModel', 'trainer'].includes(key)) fail('INVALID_REQUEST', `Unknown training field "${key}"`);
      }
      if (typeof args.expert !== 'string' || !args.expert.trim()) fail('INVALID_REQUEST', 'expert is required');
      if (args.run !== undefined && typeof args.run !== 'boolean') fail('INVALID_REQUEST', 'run must be boolean');
      if (args.overwrite !== undefined && typeof args.overwrite !== 'boolean') fail('INVALID_REQUEST', 'overwrite must be boolean');
      if (args.baseModel !== undefined && (typeof args.baseModel !== 'string' || !args.baseModel.trim())) fail('INVALID_REQUEST', 'baseModel must be a non-empty path');
      if (args.trainer !== undefined && (typeof args.trainer !== 'string' || !args.trainer.trim())) fail('INVALID_REQUEST', 'trainer must be a non-empty string');
      if (exec?.signal?.aborted) fail('ABORTED', 'smf_train aborted before start');
      const ws = workspace();
      const expert = ws.byId.get(args.expert);
      if (!expert) fail('EXPERT_NOT_FOUND', `Unknown expert "${args.expert}"`);
      const baseModel = args.baseModel
        ? (path.isAbsolute(args.baseModel) ? args.baseModel : path.resolve(ws.root, args.baseModel))
        : undefined;
      const options = {
        baseModel,
        trainer: args.trainer,
        overwrite: args.overwrite === true,
      };
      if (args.run === true) {
        const result = await runTrainingAsync({ ws, expert, ...options, stdio: 'ignore', env, signal: exec?.signal });
        return toolOutput({ schema: 'smf.dsh-train.v1', run: true, result }, { expertId: expert.id, run: true });
      }
      const plan = buildTrainingPlan({ ws, expert, ...options, env });
      return toolOutput({ schema: 'smf.dsh-train.v1', run: false, plan }, { expertId: expert.id, run: false });
    },
  };

  return [experts, route, call, train];
}

export function apply(ctx, config = {}) {
  const definitions = buildToolDefinitions({ config });
  const disposers = definitions.map((definition) => ctx.tools.register(definition));
  const cleanup = () => {
    for (const dispose of disposers) {
      try { dispose(); } catch { /* already disposed */ }
    }
  };
  if (typeof ctx.effect === 'function') ctx.effect(() => cleanup);
  return cleanup;
}
