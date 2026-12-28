import test from 'node:test';
import assert from 'node:assert/strict';
import fs from 'node:fs';
import path from 'node:path';
import { buildPrivacyReport, scanTextForSecrets } from '../src/privacy.mjs';
import { makeWorkspace } from './helpers.mjs';

test('secret scanner catches high-signal credentials without returning values', () => {
  const githubLike = 'ghp_' + 'A1b2C3d4E5f6G7h8I9j0K1l2M3n4';
  const genericKey = 'sk-' + 'proj-' + 'a'.repeat(26);
  const privateKeyHeader = ['-----BEGIN', 'PRIVATE KEY-----'].join(' ');
  const findings = scanTextForSecrets(`line one\n${githubLike}\n${genericKey}\n${privateKeyHeader}\n`);
  const patterns = findings.map((item) => `${item.pattern}@${item.line}`).sort();
  assert.deepEqual(patterns, ['api-key@3', 'github-token@2', 'private-key@4'].sort());
  assert.equal(JSON.stringify(findings).includes(githubLike), false);
  assert.equal(JSON.stringify(findings).includes(genericKey), false);
});

test('personal paths and emails are findings, ordinary JSON is not', () => {
  const winPath = ['C:', 'Users', 'sample-person', 'project'].join('\\');
  const unixPath = ['/home', 'sample-person', 'notes'].join('/');
  const email = ['person@', 'example.org'].join('');
  assert.deepEqual(scanTextForSecrets(`path ${winPath}\npath ${unixPath}\nmail ${email}\n`).map((item) => item.pattern), ['windows-user-path', 'unix-home-path', 'email']);
  assert.deepEqual(scanTextForSecrets('{"schema":"smf.route.v1","sha256":"' + '0'.repeat(64) + '"}'), []);
});

test('privacy report walks text files, skips binaries and cache directories', (t) => {
  const root = makeWorkspace(t, { experts: [] });
  fs.writeFileSync(path.join(root, 'clean.md'), 'No personal data here.\n');
  fs.mkdirSync(path.join(root, '.cache'), { recursive: true });
  fs.writeFileSync(path.join(root, '.cache', 'ignored.txt'), ['person', 'example.org'].join('@'));
  fs.writeFileSync(path.join(root, 'image.png'), Buffer.from([0, 1, 2, 3, 64]));
  const clean = buildPrivacyReport(root);
  assert.equal(clean.pass, true);
  assert.equal(clean.findingCount, 0);
  assert.equal(clean.filesScanned, 2);
  fs.writeFileSync(path.join(root, 'leak.md'), 'contact: ' + ['person', 'example.org'].join('@'));
  const failed = buildPrivacyReport(root);
  assert.equal(failed.pass, false);
  assert.deepEqual(failed.findings.map((item) => `${item.file}:${item.pattern}`), ['leak.md:email']);
});
