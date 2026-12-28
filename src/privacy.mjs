import fs from 'node:fs';
import path from 'node:path';
import { fail } from './errors.mjs';

const SECRET_PATTERNS = [
  { name: 'private-key', regex: /-----BEGIN [A-Z0-9 ]*PRIVATE KEY-----/g },
  { name: 'github-token', regex: /\b(?:gh[pousr]_[A-Za-z0-9]{20,}|github_pat_[A-Za-z0-9_]{20,})\b/g },
  { name: 'api-key', regex: /\b(?:sk-[A-Za-z0-9_-]{20,}|xai-[A-Za-z0-9_-]{20,}|AIza[0-9A-Za-z_-]{30,})\b/g },
  { name: 'aws-access-key', regex: /\bAKIA[0-9A-Z]{16}\b/g },
  { name: 'windows-user-path', regex: /[A-Za-z]:[\\/]+Users[\\/]+[^\\/\s"'`<>]+/g },
  { name: 'unix-home-path', regex: /(?:^|[\s"'`(])\/(?:home|Users)\/[A-Za-z0-9._-]+/gm },
  { name: 'email', regex: /\b[A-Za-z0-9._%+-]+@[A-Za-z0-9-]+(?:\.[A-Za-z0-9-]+)*\.[A-Za-z]{2,}\b/g },
];

const SKIP_DIRS = new Set(['.git', 'node_modules', '.cache', '.smf', 'coverage']);
const BINARY_EXTENSIONS = new Set(['.png', '.jpg', '.jpeg', '.gif', '.webp', '.ico', '.pdf', '.zip', '.gz', '.gguf', '.bin', '.exe', '.dll', '.woff', '.woff2']);

/** Return pattern names and line numbers only; never return the matched secret. */
export function scanTextForSecrets(text) {
  const findings = [];
  for (const { name, regex } of SECRET_PATTERNS) {
    regex.lastIndex = 0;
    for (const match of text.matchAll(regex)) {
      const line = text.slice(0, match.index).split('\n').length;
      findings.push({ pattern: name, line });
    }
  }
  return findings.sort((a, b) => a.line - b.line || a.pattern.localeCompare(b.pattern));
}

function walk(dir, skip) {
  const out = [];
  for (const entry of fs.readdirSync(dir, { withFileTypes: true }).sort((a, b) => a.name.localeCompare(b.name))) {
    if (entry.isSymbolicLink()) continue;
    const full = path.join(dir, entry.name);
    const rel = path.relative(skip.root, full).split(path.sep).join('/');
    if (entry.isDirectory()) {
      if (SKIP_DIRS.has(entry.name) || skip.dirs?.has(entry.name)) continue;
      out.push(...walk(full, skip));
    } else if (entry.isFile()) {
      if (BINARY_EXTENSIONS.has(path.extname(entry.name).toLowerCase())) continue;
      if (skip.files?.has(rel)) continue;
      out.push(full);
    }
  }
  return out;
}

/** Audit a directory tree for credential-like strings and personal paths. */
export function buildPrivacyReport(rootInput, { excludeFiles = [], excludeDirs = [] } = {}) {
  const root = path.resolve(rootInput);
  if (!fs.existsSync(root) || !fs.statSync(root).isDirectory()) fail('PATH_NOT_FOUND', `Not a directory: ${root}`);
  const skip = {
    root,
    files: new Set(excludeFiles),
    dirs: new Set(excludeDirs),
  };
  const findings = [];
  let filesScanned = 0;
  let bytesScanned = 0;
  for (const file of walk(root, skip)) {
    const bytes = fs.readFileSync(file);
    const probe = bytes.subarray(0, 8192);
    if (probe.includes(0)) continue;
    const text = bytes.toString('utf8');
    filesScanned += 1;
    bytesScanned += bytes.length;
    for (const finding of scanTextForSecrets(text)) {
      findings.push({
        file: path.relative(root, file).split(path.sep).join('/'),
        ...finding,
      });
    }
  }
  return {
    schema: 'smf.privacy-report.v1',
    filesScanned,
    bytesScanned,
    findingCount: findings.length,
    pass: findings.length === 0,
    findings,
  };
}
