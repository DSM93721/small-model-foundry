import { canonicalJson, isRecord, sha256 } from './canonical.mjs';
import { fail } from './errors.mjs';
import { workspaceFingerprint } from './workspace.mjs';

export function normalizeText(value) {
  return String(value).normalize('NFKC').trim().toLowerCase();
}

/** Reject typos and unknown fields instead of silently ignoring them. */
export function normalizeRequest(raw, ws) {
  if (!isRecord(raw)) fail('INVALID_REQUEST', 'Request must be an object');
  const allowed = new Set(['expert', 'intent', 'input', 'tags']);
  for (const key of Object.keys(raw)) {
    if (!allowed.has(key)) fail('INVALID_REQUEST', `Unknown request field "${key}"`);
  }
  if (raw.expert !== undefined && (typeof raw.expert !== 'string' || !raw.expert.trim())) {
    fail('INVALID_REQUEST', 'request.expert must be a non-empty string');
  }
  if (raw.intent !== undefined && (typeof raw.intent !== 'string' || raw.intent.length > 256)) {
    fail('INVALID_REQUEST', 'request.intent must be a string of at most 256 characters');
  }
  if (raw.input !== undefined && typeof raw.input !== 'string') fail('INVALID_REQUEST', 'request.input must be a string');
  const input = raw.input ?? '';
  if (input.length > ws.config.limits.maxInputChars) {
    fail('INPUT_TOO_LARGE', `Input has ${input.length} characters; limit is ${ws.config.limits.maxInputChars}`, {
      characters: input.length,
      limit: ws.config.limits.maxInputChars,
    });
  }
  if (raw.tags !== undefined && !Array.isArray(raw.tags)) fail('INVALID_REQUEST', 'request.tags must be an array');
  if ((raw.tags?.length ?? 0) > ws.config.limits.maxTags) {
    fail('TOO_MANY_TAGS', `Request has more than ${ws.config.limits.maxTags} tags`);
  }
  const tags = [];
  for (const tag of raw.tags ?? []) {
    if (typeof tag !== 'string' || !tag.trim() || tag.length > 128) {
      fail('INVALID_REQUEST', 'Each request tag must be a non-empty string of at most 128 characters');
    }
    const normalized = normalizeText(tag);
    if (!tags.includes(normalized)) tags.push(normalized);
  }
  tags.sort();
  return {
    ...(raw.expert === undefined ? {} : { expert: raw.expert.trim() }),
    ...(raw.intent === undefined ? {} : { intent: normalizeText(raw.intent) }),
    input,
    tags,
  };
}

function conditionFailures(when, request) {
  const failures = [];
  if (when.intents) {
    const allowed = when.intents.map(normalizeText);
    if (request.intent === undefined || !allowed.includes(request.intent)) failures.push('intents');
  }
  if (when.anyTags) {
    const allowed = when.anyTags.map(normalizeText);
    if (!request.tags.some((tag) => allowed.includes(tag))) failures.push('anyTags');
  }
  if (when.allTags) {
    const required = when.allTags.map(normalizeText);
    if (!required.every((tag) => request.tags.includes(tag))) failures.push('allTags');
  }
  const haystack = normalizeText(request.input);
  if (when.anyKeywords) {
    if (!when.anyKeywords.some((keyword) => haystack.includes(normalizeText(keyword)))) failures.push('anyKeywords');
  }
  if (when.allKeywords) {
    if (!when.allKeywords.every((keyword) => haystack.includes(normalizeText(keyword)))) failures.push('allKeywords');
  }
  return failures;
}

export function explainRoute(ws, rawRequest) {
  const request = normalizeRequest(rawRequest, ws);
  const matches = ws.experts
    .filter((expert) => expert.enabled && expert.when)
    .map((expert) => {
      const failures = conditionFailures(expert.when, request);
      return { id: expert.id, priority: expert.priority, matched: failures.length === 0, failed: failures };
    })
    .sort((a, b) => a.id.localeCompare(b.id));
  return { request, matches, fingerprint: workspaceFingerprint(ws) };
}

function baseRoute(ws, request, fields) {
  return {
    schema: 'smf.route.v1',
    ...fields,
    servedModel: fields.expert?.adapter.servedModel || ws.config.base.model,
    requestSha256: sha256(canonicalJson(request)),
    fingerprint: workspaceFingerprint(ws),
  };
}

/**
 * Deterministic router:
 *   explicit id > all matching rules > unique highest priority > configured fallback > error.
 * Ambiguity is an error, never resolved by directory order or by an LLM.
 */
export function routeRequest(ws, rawRequest) {
  const request = normalizeRequest(rawRequest, ws);
  if (request.expert !== undefined) {
    const expert = ws.byId.get(request.expert);
    if (!expert) fail('EXPERT_NOT_FOUND', `Unknown expert "${request.expert}"`);
    if (!expert.enabled) fail('EXPERT_DISABLED', `Expert "${request.expert}" is disabled`);
    return baseRoute(ws, request, {
      mode: 'explicit',
      expertId: expert.id,
      expert,
      candidates: [{ id: expert.id, priority: expert.priority }],
    });
  }

  const matches = ws.experts
    .filter((expert) => expert.enabled && expert.when && conditionFailures(expert.when, request).length === 0)
    .sort((a, b) => b.priority - a.priority || a.id.localeCompare(b.id));
  const candidates = matches.map((expert) => ({ id: expert.id, priority: expert.priority }));

  if (matches.length === 1) {
    return baseRoute(ws, request, {
      mode: 'condition',
      expertId: matches[0].id,
      expert: matches[0],
      candidates,
    });
  }
  if (matches.length > 1) {
    if (matches[0].priority > matches[1].priority) {
      return baseRoute(ws, request, {
        mode: 'priority',
        expertId: matches[0].id,
        expert: matches[0],
        candidates,
      });
    }
    fail('ROUTE_AMBIGUOUS', `Multiple experts match at priority ${matches[0].priority}: ${matches.map((m) => m.id).join(', ')}`, {
      candidates,
      hint: 'Add an intent/tag condition or give exactly one expert the highest priority.',
    });
  }

  const fallback = ws.config.routing.fallback;
  if (fallback === 'reject') {
    fail('NO_ROUTE', 'No expert matched and routing.fallback is "reject"', {
      fingerprint: workspaceFingerprint(ws),
      failed: explainRoute(ws, rawRequest).matches,
    });
  }
  if (fallback === 'base') {
    return baseRoute(ws, request, {
      mode: 'fallback',
      expertId: null,
      expert: null,
      candidates: [],
    });
  }
  const expert = ws.byId.get(fallback);
  if (!expert || !expert.enabled) fail('INVALID_WORKSPACE', `Fallback expert "${fallback}" is unavailable`);
  return baseRoute(ws, request, {
    mode: 'fallback',
    expertId: expert.id,
    expert,
    candidates: [],
  });
}

/** Public route object (no prompt or internal paths). */
export function publicRoute(route) {
  const out = {
    schema: route.schema,
    mode: route.mode,
    expertId: route.expertId,
    servedModel: route.servedModel,
    requestSha256: route.requestSha256,
    fingerprint: route.fingerprint,
    candidates: route.candidates,
  };
  return out;
}
