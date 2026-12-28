import fs from 'node:fs';
import { isRecord } from './canonical.mjs';
import { fail } from './errors.mjs';
import { callBase, callExpert } from './runtime.mjs';
import { routeRequest } from './router.mjs';
import { extractJson } from './schema.mjs';
import { normalizeRequest } from './router.mjs';

export const EVAL_MODES = ['routed', 'base', 'target', 'prompt'];

function partialMatch(expected, actual) {
  if (Array.isArray(expected)) {
    return Array.isArray(actual) && actual.length === expected.length && expected.every((item, index) => partialMatch(item, actual[index]));
  }
  if (isRecord(expected)) {
    if (!isRecord(actual)) return false;
    return Object.keys(expected).every((key) => Object.hasOwn(actual, key) && partialMatch(expected[key], actual[key]));
  }
  return Object.is(expected, actual);
}

export function gradeOutput(content, expect = {}, value = undefined) {
  const checks = [];
  if (expect.json !== undefined) {
    let candidate = value;
    if (candidate === undefined) {
      try {
        candidate = extractJson(content, 'loose').value;
      } catch {
        candidate = undefined;
      }
    }
    const passed = candidate !== undefined && partialMatch(expect.json, candidate);
    checks.push({ kind: 'json', passed, expected: expect.json, actual: candidate ?? null });
  }
  for (const needle of expect.contains ?? []) {
    checks.push({ kind: 'contains', passed: typeof content === 'string' && content.includes(needle), expected: needle });
  }
  for (const needle of expect.notContains ?? []) {
    checks.push({ kind: 'notContains', passed: typeof content === 'string' && !content.includes(needle), forbidden: needle });
  }
  if (checks.length === 0) checks.push({ kind: 'nonempty', passed: typeof content === 'string' && content.trim().length > 0 });
  return { passed: checks.every((check) => check.passed), checks };
}

export function loadCases(input) {
  let parsed = input;
  if (typeof input === 'string') {
    try {
      parsed = JSON.parse(fs.readFileSync(input, 'utf8'));
    } catch (error) {
      fail('INVALID_CASES', `Cannot read evaluation cases: ${input}`, { reason: error.message });
    }
  }
  const rawCases = Array.isArray(parsed) ? parsed : parsed?.cases;
  if (!Array.isArray(rawCases) || rawCases.length === 0) fail('INVALID_CASES', 'Evaluation file needs a non-empty "cases" array');
  const seen = new Set();
  const cases = rawCases.map((item, index) => {
    const label = `cases[${index}]`;
    if (!isRecord(item)) fail('INVALID_CASES', `${label} must be an object`);
    if (typeof item.id !== 'string' || !item.id.trim()) fail('INVALID_CASES', `${label}: id must be a non-empty string`);
    if (seen.has(item.id)) fail('INVALID_CASES', `${label}: duplicate case id "${item.id}"`);
    seen.add(item.id);
    if (typeof item.target !== 'string' || !item.target.trim()) fail('INVALID_CASES', `${label}: target expert id is required`);
    if (!isRecord(item.request)) fail('INVALID_CASES', `${label}: request must be an object`);
    if (Object.hasOwn(item.request, 'expert')) {
      fail('INVALID_CASES', `${label}: request.expert is forbidden in evaluation; use target for the label`);
    }
    const req = { ...item.request };
    // Validate without needing a workspace instance.
    if (req.input !== undefined && typeof req.input !== 'string') fail('INVALID_CASES', `${label}: request.input must be a string`);
    const expect = item.expect ?? {};
    if (!isRecord(expect)) fail('INVALID_CASES', `${label}: expect must be an object`);
    for (const key of Object.keys(expect)) {
      if (!['json', 'contains', 'notContains'].includes(key)) fail('INVALID_CASES', `${label}: unknown expect field "${key}"`);
    }
    return { id: item.id.trim(), target: item.target.trim(), request: req, expect };
  });
  return cases;
}

function outcomeSummary(ok, extra = {}) {
  return ok ? { ok: true, ...extra } : { ok: false, ...extra };
}

/**
 * Compare four fixed baselines:
 *   routed  - the production deterministic route + named expert
 *   base    - the shared base with a generic system prompt, no specialist instruction
 *   target  - the labelled expert, bypassing the router (routing-cost ceiling)
 *   prompt  - the labelled expert's prompt on the base weights, without its LoRA file
 */
export async function runEvaluation({
  ws,
  cases: caseInput,
  modes = ['routed', 'base', 'target'],
  endpoint,
  env = process.env,
  fetchImpl = globalThis.fetch,
  timeoutMs,
  onProgress = () => {},
}) {
  const cases = Array.isArray(caseInput) ? loadCases(caseInput) : loadCases(caseInput);
  for (const mode of modes) {
    if (!EVAL_MODES.includes(mode)) fail('INVALID_EVAL_MODE', `Unknown evaluation mode "${mode}"`);
  }
  for (const item of cases) {
    if (!ws.byId.has(item.target)) fail('INVALID_CASES', `Case "${item.id}" targets unknown expert "${item.target}"`);
    normalizeRequest(item.request, ws);
  }

  const rows = [];
  for (const item of cases) {
    const row = {
      schema: 'smf.eval-row.v1',
      id: item.id,
      target: item.target,
      modes: {},
    };
    for (const mode of modes) {
      const started = performance.now();
      let route = null;
      let routeCorrect = mode === 'routed' ? false : null;
      try {
        let result;
        if (mode === 'base') {
          const request = normalizeRequest(item.request, ws);
          result = await callBase({ ws, request, endpoint, env, fetchImpl, timeoutMs });
        } else if (mode === 'target') {
          const expert = ws.byId.get(item.target);
          const request = normalizeRequest(item.request, ws);
          route = { mode: 'target', expertId: expert.id };
          routeCorrect = true;
          result = await callExpert({ ws, expert, request, endpoint, env, fetchImpl, timeoutMs });
        } else if (mode === 'prompt') {
          const expert = ws.byId.get(item.target);
          const request = normalizeRequest(item.request, ws);
          route = { mode: 'prompt', expertId: expert.id };
          routeCorrect = true;
          result = await callExpert({ ws, expert, request, endpoint, env, fetchImpl, timeoutMs, promptOnly: true });
        } else {
          route = routeRequest(ws, item.request);
          routeCorrect = route.expertId === item.target;
          const request = normalizeRequest(item.request, ws);
          result = route.expert
            ? await callExpert({ ws, expert: route.expert, request, endpoint, env, fetchImpl, timeoutMs })
            : await callBase({ ws, request, endpoint, env, fetchImpl, timeoutMs });
        }
        const grade = gradeOutput(result.content, item.expect, result.value);
        row.modes[mode] = outcomeSummary(true, {
          route: route ? { mode: route.mode, expertId: route.expertId } : null,
          routeCorrect,
          grade,
          content: result.content,
          ...(result.value === undefined ? {} : { value: result.value }),
          usage: result.usage,
          servedModel: result.servedModel,
          adapterApplied: result.adapterApplied,
        });
      } catch (error) {
        row.modes[mode] = outcomeSummary(false, {
          ...(route ? { route: { mode: route.mode, expertId: route.expertId } } : {}),
          routeCorrect,
          error: { code: error.code || 'SMF_ERROR', message: error.message || String(error) },
        });
      }
      row.modes[mode].elapsedMs = Math.round(performance.now() - started);
      onProgress({ caseId: item.id, mode, result: row.modes[mode] });
    }
    rows.push(row);
  }

  const summary = {};
  for (const mode of modes) {
    const cells = rows.map((row) => row.modes[mode]);
    const completed = cells.filter((cell) => cell.ok);
    const errors = cells.length - completed.length;
    summary[mode] = {
      attempted: cells.length,
      completed: completed.length,
      errors,
      passed: completed.filter((cell) => cell.grade.passed).length,
      passRate: completed.length ? completed.filter((cell) => cell.grade.passed).length / cells.length : null,
      routeCorrect: mode === 'routed' ? cells.filter((cell) => cell.routeCorrect === true).length : null,
      routeAccuracy: mode === 'routed' ? cells.filter((cell) => cell.routeCorrect === true).length / cells.length : null,
      meanElapsedMs: Math.round(cells.reduce((sum, cell) => sum + cell.elapsedMs, 0) / cells.length),
      errorCodes: Object.fromEntries(
        [...new Set(cells.filter((cell) => !cell.ok).map((cell) => cell.error.code).sort())]
          .map((code) => [code, cells.filter((cell) => !cell.ok && cell.error.code === code).length]),
      ),
    };
  }
  return { schema: 'smf.eval-result.v1', modes, cases: rows, summary };
}
