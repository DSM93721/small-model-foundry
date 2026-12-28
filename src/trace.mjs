import fs from 'node:fs';
import path from 'node:path';
import { sha256 } from './canonical.mjs';
import { assertInside } from './workspace.mjs';

/** Traces are append-only JSONL; raw text is hashed, not stored, unless explicitly requested. */
export function appendTrace(ws, entry, { raw = false, enabled = true } = {}) {
  if (!enabled) return null;
  const relative = ws.config.traceFile ?? '.smf/traces.jsonl';
  const file = assertInside(ws.root, relative, 'traceFile');
  fs.mkdirSync(path.dirname(file), { recursive: true });
  const record = {
    schema: 'smf.trace.v1',
    at: new Date().toISOString(),
    ...entry,
    ...(raw ? {} : { contentSha256: entry.content === undefined ? undefined : sha256(entry.content) }),
  };
  if (!raw) delete record.content;
  for (const key of Object.keys(record)) if (record[key] === undefined) delete record[key];
  fs.appendFileSync(file, JSON.stringify(record) + '\n');
  return file;
}
