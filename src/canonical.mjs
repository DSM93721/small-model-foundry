import crypto from 'node:crypto';
import { FoundryError } from './errors.mjs';

function normalize(value, seen, path) {
  if (value === null || typeof value === 'string' || typeof value === 'boolean') return value;
  if (typeof value === 'number') {
    if (!Number.isFinite(value)) throw new FoundryError('NON_JSON_NUMBER', `Non-JSON number at ${path}`);
    return value;
  }
  if (typeof value === 'bigint') throw new FoundryError('NON_JSON_VALUE', `BigInt at ${path}`);
  if (typeof value === 'undefined' || typeof value === 'function' || typeof value === 'symbol') return undefined;
  if (seen.has(value)) throw new FoundryError('CYCLIC_VALUE', `Cyclic value at ${path}`);
  seen.add(value);
  let out;
  if (Array.isArray(value)) {
    out = value.map((item, index) => {
      const normalized = normalize(item, seen, `${path}[${index}]`);
      return normalized === undefined ? null : normalized;
    });
  } else if (Object.getPrototypeOf(value) === Object.prototype || Object.getPrototypeOf(value) === null) {
    out = {};
    for (const key of Object.keys(value).sort()) {
      const normalized = normalize(value[key], seen, `${path}.${key}`);
      if (normalized !== undefined) out[key] = normalized;
    }
  } else {
    throw new FoundryError('NON_JSON_VALUE', `Unsupported object at ${path}`);
  }
  seen.delete(value);
  return out;
}

export function canonicalJson(value) {
  return JSON.stringify(normalize(value, new Set(), '$'));
}

export function sha256(value, encoding = 'hex') {
  const input = Buffer.isBuffer(value) ? value : Buffer.from(String(value), 'utf8');
  return crypto.createHash('sha256').update(input).digest(encoding);
}

export function isRecord(value) {
  return value !== null && typeof value === 'object' && !Array.isArray(value);
}
