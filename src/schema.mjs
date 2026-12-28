import { canonicalJson, isRecord } from './canonical.mjs';
import { FoundryError, fail } from './errors.mjs';

function matchesType(type, value) {
  if (type === 'null') return value === null;
  if (type === 'array') return Array.isArray(value);
  if (type === 'object') return isRecord(value);
  if (type === 'integer') return Number.isInteger(value);
  if (type === 'number') return typeof value === 'number' && Number.isFinite(value);
  return typeof value === type;
}

function pathFor(base, key) {
  return /^[A-Za-z_$][\w$]*$/.test(key) ? `${base}.${key}` : `${base}[${JSON.stringify(key)}]`;
}

/**
 * Validate a JSON value against a deliberately small, side-effect-free JSON Schema subset.
 * Supported: type, enum, const, required, properties, additionalProperties, items,
 * minItems, maxItems, minLength, maxLength, minimum, maximum, anyOf, oneOf.
 */
export function validateJsonSchema(schema, value, path = '$', errors = []) {
  if (schema === true || schema === undefined) return errors;
  if (schema === false) {
    errors.push(`${path}: no value is allowed`);
    return errors;
  }
  if (!isRecord(schema)) {
    errors.push(`${path}: schema must be an object or boolean`);
    return errors;
  }
  if (schema.type !== undefined) {
    const types = Array.isArray(schema.type) ? schema.type : [schema.type];
    if (!types.some((type) => matchesType(type, value))) {
      errors.push(`${path}: expected ${types.join('|')}`);
      return errors;
    }
  }
  if (Object.hasOwn(schema, 'const') && canonicalJson(schema.const) !== canonicalJson(value)) {
    errors.push(`${path}: must equal ${canonicalJson(schema.const)}`);
  }
  if (schema.enum !== undefined) {
    if (!Array.isArray(schema.enum) || schema.enum.length === 0) {
      errors.push(`${path}: enum must be a non-empty array`);
    } else if (!schema.enum.some((candidate) => canonicalJson(candidate) === canonicalJson(value))) {
      errors.push(`${path}: must be one of ${canonicalJson(schema.enum)}`);
    }
  }
  if (typeof value === 'string') {
    if (Number.isInteger(schema.minLength) && value.length < schema.minLength) {
      errors.push(`${path}: shorter than minLength ${schema.minLength}`);
    }
    if (Number.isInteger(schema.maxLength) && value.length > schema.maxLength) {
      errors.push(`${path}: longer than maxLength ${schema.maxLength}`);
    }
  }
  if (typeof value === 'number') {
    if (typeof schema.minimum === 'number' && value < schema.minimum) errors.push(`${path}: below minimum ${schema.minimum}`);
    if (typeof schema.maximum === 'number' && value > schema.maximum) errors.push(`${path}: above maximum ${schema.maximum}`);
  }
  if (Array.isArray(value)) {
    if (Number.isInteger(schema.minItems) && value.length < schema.minItems) errors.push(`${path}: fewer than minItems ${schema.minItems}`);
    if (Number.isInteger(schema.maxItems) && value.length > schema.maxItems) errors.push(`${path}: more than maxItems ${schema.maxItems}`);
    if (schema.items !== undefined) {
      value.forEach((item, index) => validateJsonSchema(schema.items, item, `${path}[${index}]`, errors));
    }
  }
  if (isRecord(value)) {
    if (Array.isArray(schema.required)) {
      for (const key of schema.required) {
        if (!Object.hasOwn(value, key)) errors.push(`${path}: missing required key ${JSON.stringify(key)}`);
      }
    }
    const properties = isRecord(schema.properties) ? schema.properties : {};
    for (const [key, child] of Object.entries(value)) {
      if (Object.hasOwn(properties, key)) {
        validateJsonSchema(properties[key], child, pathFor(path, key), errors);
      } else if (schema.additionalProperties === false) {
        errors.push(`${path}: unexpected key ${JSON.stringify(key)}`);
      } else if (isRecord(schema.additionalProperties)) {
        validateJsonSchema(schema.additionalProperties, child, pathFor(path, key), errors);
      }
    }
  }
  if (Array.isArray(schema.anyOf)) {
    if (!schema.anyOf.some((part) => validateJsonSchema(part, value, path, []).length === 0)) {
      errors.push(`${path}: does not match any anyOf branch`);
    }
  }
  if (Array.isArray(schema.oneOf)) {
    const matches = schema.oneOf.filter((part) => validateJsonSchema(part, value, path, []).length === 0).length;
    if (matches !== 1) errors.push(`${path}: matches ${matches} oneOf branches, expected exactly 1`);
  }
  return errors;
}

function parseStrict(text) {
  try {
    return { value: JSON.parse(text) };
  } catch {
    return null;
  }
}

function parseFence(text) {
  const blocks = [...text.matchAll(/```(?:json)?\s*\r?\n([\s\S]*?)```/gi)];
  if (blocks.length !== 1) return null;
  return parseStrict(blocks[0][1].trim());
}

function parseBalanced(text) {
  const starts = [];
  for (let i = 0; i < text.length; i += 1) {
    if (text[i] === '{' || text[i] === '[') starts.push(i);
  }
  for (const start of starts) {
    let depth = 0;
    let inString = false;
    let escaped = false;
    for (let i = start; i < text.length; i += 1) {
      const ch = text[i];
      if (inString) {
        if (escaped) escaped = false;
        else if (ch === '\\') escaped = true;
        else if (ch === '"') inString = false;
        continue;
      }
      if (ch === '"') {
        inString = true;
      } else if (ch === '{' || ch === '[') {
        depth += 1;
      } else if (ch === '}' || ch === ']') {
        depth -= 1;
        if (depth === 0) {
          const parsed = parseStrict(text.slice(start, i + 1));
          if (parsed) return parsed;
          break;
        }
      }
    }
  }
  return null;
}

/** Extract exactly one JSON value. "loose" exists for evaluation baselines, not normal calls. */
export function extractJson(content, mode = 'strict') {
  if (typeof content !== 'string') fail('MODEL_CONTENT_TYPE', 'Model content must be a string');
  if (content.length > 2_000_000) fail('MODEL_OUTPUT_TOO_LARGE', 'Model output exceeds 2,000,000 characters');
  const text = content.trim();
  if (mode === 'strict') {
    const parsed = parseStrict(text);
    if (parsed) return { value: parsed.value, extractor: 'strict' };
  } else if (mode === 'fence') {
    const direct = parseStrict(text);
    if (direct) return { value: direct.value, extractor: 'strict' };
    const fenced = parseFence(text);
    if (fenced) return { value: fenced.value, extractor: 'fence' };
  } else if (mode === 'loose') {
    const direct = parseStrict(text);
    if (direct) return { value: direct.value, extractor: 'strict' };
    const fenced = parseFence(text);
    if (fenced) return { value: fenced.value, extractor: 'fence' };
    const balanced = parseBalanced(text);
    if (balanced) return { value: balanced.value, extractor: 'balanced' };
  } else {
    throw new FoundryError('INVALID_EXTRACTOR', `Unknown JSON extractor: ${mode}`);
  }
  fail('MODEL_JSON_NOT_FOUND', `No valid JSON found using extractor "${mode}"`);
}
