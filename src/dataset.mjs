import fs from 'node:fs';
import path from 'node:path';
import { canonicalJson, isRecord, sha256 } from './canonical.mjs';
import { fail } from './errors.mjs';
import { renderTemplate } from './prompt.mjs';
import { assertInside } from './workspace.mjs';

const DEFAULT_TRAINING_TEMPLATE = [
  '### System',
  '{{system}}',
  '',
  '### User',
  '{{input}}',
  '',
  '### Assistant',
  '{{output}}',
  '',
].join('\n');

function normalizeOutput(output, line) {
  if (typeof output === 'string') {
    if (!output.trim()) fail('INVALID_DATASET', `Line ${line}: output must not be empty`);
    return output;
  }
  if (output !== null && typeof output === 'object') {
    try {
      return canonicalJson(output);
    } catch (error) {
      fail('INVALID_DATASET', `Line ${line}: output is not JSON-serializable`, { reason: error.message });
    }
  }
  fail('INVALID_DATASET', `Line ${line}: output must be a string or object`);
}

export function parseDatasetText(text) {
  const records = [];
  const ids = new Set();
  const inputs = new Map();
  const lines = text.split(/\r?\n/);
  lines.forEach((lineText, index) => {
    const line = index + 1;
    if (!lineText.trim()) return;
    let raw;
    try {
      raw = JSON.parse(lineText);
    } catch {
      fail('INVALID_DATASET', `Line ${line}: invalid JSON`);
    }
    if (!isRecord(raw)) fail('INVALID_DATASET', `Line ${line}: record must be an object`);
    for (const key of Object.keys(raw)) {
      if (!['id', 'input', 'output', 'group'].includes(key)) fail('INVALID_DATASET', `Line ${line}: unknown field "${key}"`);
    }
    if (typeof raw.id !== 'string' || !raw.id.trim() || raw.id.length > 196) {
      fail('INVALID_DATASET', `Line ${line}: id must be a non-empty string of at most 196 characters`);
    }
    const id = raw.id.trim();
    if (ids.has(id)) fail('DUPLICATE_DATASET_ID', `Line ${line}: duplicate id "${id}"`);
    if (typeof raw.input !== 'string' || !raw.input.trim()) fail('INVALID_DATASET', `Line ${line}: input must be a non-empty string`);
    if (raw.input.length > 100_000) fail('INVALID_DATASET', `Line ${line}: input exceeds 100,000 characters`);
    if (raw.group !== undefined && (typeof raw.group !== 'string' || !raw.group.trim() || raw.group.length > 128)) {
      fail('INVALID_DATASET', `Line ${line}: group must be a non-empty string of at most 128 characters`);
    }
    const inputSha = sha256(raw.input);
    const prior = inputs.get(inputSha);
    if (prior && prior.id !== id) {
      fail('DATASET_INPUT_DUPLICATE', `Line ${line}: input duplicates record "${prior.id}"`, { id, duplicateOf: prior.id });
    }
    const record = {
      id,
      input: raw.input,
      output: normalizeOutput(raw.output, line),
      ...(raw.group === undefined ? {} : { group: raw.group.trim() }),
    };
    ids.add(id);
    inputs.set(inputSha, { id });
    records.push(record);
  });
  if (records.length === 0) fail('EMPTY_DATASET', 'Dataset has no records');
  return records;
}

/**
 * Deterministic group-aware split. Groups are ranked by sha256(seed + NUL + group);
 * no directory, clock, or Math.random state participates.
 */
export function splitDataset(records, { seed = 'smf-split-v1', valRatio = 0.2 } = {}) {
  if (!Array.isArray(records) || records.length === 0) fail('EMPTY_DATASET', 'Dataset has no records');
  if (!(valRatio > 0 && valRatio < 1)) fail('INVALID_SPLIT', 'valRatio must be between 0 and 1');
  const groups = new Map();
  for (const record of records) {
    const key = record.group ?? record.id;
    if (!groups.has(key)) groups.set(key, []);
    groups.get(key).push(record);
  }
  if (groups.size < 2) {
    fail('SPLIT_TOO_SMALL', 'At least two independent groups/records are needed for a train/validation split', {
      groups: groups.size,
      hint: 'Add records with distinct ids or assign a shared group to records that must stay together.',
    });
  }
  const ranked = [...groups.keys()]
    .map((group) => ({ group, key: sha256(`${seed}\0${group}`) }))
    .sort((a, b) => a.key.localeCompare(b.key) || a.group.localeCompare(b.group));
  const valGroups = Math.min(groups.size - 1, Math.max(1, Math.round(groups.size * valRatio)));
  const valSet = new Set(ranked.slice(0, valGroups).map((item) => item.group));
  const train = [];
  const val = [];
  for (const record of records) {
    (valSet.has(record.group ?? record.id) ? val : train).push(record);
  }
  train.sort((a, b) => a.id.localeCompare(b.id));
  val.sort((a, b) => a.id.localeCompare(b.id));
  if (train.length === 0 || val.length === 0) fail('EMPTY_SPLIT', 'Deterministic split produced an empty train or validation set');
  return {
    train,
    val,
    manifest: {
      seed,
      valRatio,
      groups: groups.size,
      valGroups: sortedGroupList(valSet),
      trainCount: train.length,
      valCount: val.length,
    },
  };
}

function sortedGroupList(set) {
  return [...set].sort((a, b) => a.localeCompare(b));
}

function renderTrainingTemplate(template, expert, record) {
  const text = String(template);
  const placeholders = [...text.matchAll(/\{\{([^{}]+)\}\}/g)].map((match) => match[1].trim());
  for (const name of placeholders) {
    if (!['system', 'input', 'output'].includes(name)) {
      fail('INVALID_TEMPLATE', `training.template may only use {{system}}, {{input}}, {{output}}; found {{${name}}}`);
    }
  }
  if (!placeholders.includes('output')) fail('INVALID_TEMPLATE', 'training.template must include {{output}}');
  const userInput = renderTemplate(expert.userTemplate, { input: record.input });
  return text
    .replaceAll('{{system}}', expert.system)
    .replaceAll('{{input}}', userInput)
    .replaceAll('{{output}}', record.output);
}

export function trainingText(expert, record, template = DEFAULT_TRAINING_TEMPLATE) {
  const text = renderTrainingTemplate(template, expert, record);
  return text.endsWith('\n') ? text : text + '\n';
}

function serializeRecords(records) {
  return records.map((record) => JSON.stringify(record)).join('\n') + '\n';
}

export function loadExpertDataset(expert) {
  const relative = expert.training?.dataset ?? expert.dataset;
  if (!relative) fail('DATASET_NOT_CONFIGURED', `Expert "${expert.id}" has no dataset path in training.dataset or dataset`);
  const file = assertInside(expert._dir, relative, `Expert ${expert.id}: dataset path`);
  let text;
  try {
    text = fs.readFileSync(file, 'utf8');
  } catch (error) {
    fail('DATASET_FILE_MISSING', `Cannot read dataset for "${expert.id}"`, { file: relative, reason: error.code || String(error) });
  }
  return { file, relative, records: parseDatasetText(text), sourceSha256: sha256(text) };
}

/** Build split files, plain-text train files, and a content-addressed manifest. */
export function prepareDataset({ ws, expert, outDir, template }) {
  if (!expert.training) fail('TRAINING_NOT_CONFIGURED', `Expert "${expert.id}" has no training block`);
  const dataset = loadExpertDataset(expert);
  if (dataset.records.length < 4) fail('DATASET_TOO_SMALL', `Dataset for "${expert.id}" needs at least 4 records`);
  const seed = expert.training.splitSeed ?? 'smf-split-v1';
  const valRatio = expert.training.valRatio ?? 0.2;
  const split = splitDataset(dataset.records, { seed, valRatio });
  const textTemplate = template ?? expert.training.template ?? DEFAULT_TRAINING_TEMPLATE;
  const target = outDir
    ? assertInside(ws.root, outDir, 'dataset output directory')
    : assertInside(ws.root, path.join('.smf', 'datasets', expert.id), 'dataset output directory');
  fs.mkdirSync(target, { recursive: true });
  const trainJsonl = serializeRecords(split.train);
  const valJsonl = serializeRecords(split.val);
  const trainTxt = split.train.map((record) => trainingText(expert, record, textTemplate)).join('\n');
  const valTxt = split.val.map((record) => trainingText(expert, record, textTemplate)).join('\n');
  fs.writeFileSync(path.join(target, 'train.jsonl'), trainJsonl);
  fs.writeFileSync(path.join(target, 'val.jsonl'), valJsonl);
  fs.writeFileSync(path.join(target, 'train.txt'), trainTxt);
  fs.writeFileSync(path.join(target, 'val.txt'), valTxt);
  const manifest = {
    schema: 'smf.dataset.v1',
    expertId: expert.id,
    sourceDatasetSha256: dataset.sourceSha256,
    templateSha256: sha256(textTemplate),
    split: {
      seed,
      valRatio,
      groups: split.manifest.groups,
      valGroups: split.manifest.valGroups,
      trainCount: split.train.length,
      valCount: split.val.length,
    },
    files: {
      trainJsonlSha256: sha256(trainJsonl),
      valJsonlSha256: sha256(valJsonl),
      trainTxtSha256: sha256(trainTxt),
      valTxtSha256: sha256(valTxt),
      trainTxtBytes: Buffer.byteLength(trainTxt),
      valTxtBytes: Buffer.byteLength(valTxt),
    },
  };
  fs.writeFileSync(path.join(target, 'manifest.json'), JSON.stringify(manifest, null, 2) + '\n');
  return { outDir: target, manifest, trainPath: path.join(target, 'train.txt'), valPath: path.join(target, 'val.txt') };
}

export { DEFAULT_TRAINING_TEMPLATE };
