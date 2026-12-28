import test from 'node:test';
import assert from 'node:assert/strict';
import { canonicalJson, sha256 } from '../src/canonical.mjs';
import { extractJson, validateJsonSchema } from '../src/schema.mjs';

test('canonical JSON sorts object keys deeply and hashes known bytes', () => {
  assert.equal(canonicalJson({ b: 1, a: { d: [2, { z: 1, y: 2 }], c: true } }), '{"a":{"c":true,"d":[2,{"y":2,"z":1}]},"b":1}');
  assert.equal(canonicalJson({ a: undefined, b: 1 }), '{"b":1}');
  assert.equal(canonicalJson([{ b: 1, a: 2 }]), '[{"a":2,"b":1}]');
  assert.equal(sha256('abc'), 'ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad');
  assert.throws(() => canonicalJson({ x: Number.NaN }), (error) => error.code === 'NON_JSON_NUMBER');
  const cyclic = {};
  cyclic.self = cyclic;
  assert.throws(() => canonicalJson(cyclic), (error) => error.code === 'CYCLIC_VALUE');
});

test('schema validator accepts and rejects typed values with useful paths', () => {
  const schema = {
    type: 'object',
    additionalProperties: false,
    required: ['label', 'score', 'tags'],
    properties: {
      label: { enum: ['a', 'b'] },
      score: { type: 'number', minimum: 0, maximum: 1 },
      tags: { type: 'array', minItems: 1, maxItems: 2, items: { type: 'string', minLength: 2 } },
      maybe: { anyOf: [{ type: 'string' }, { type: 'null' }] },
    },
  };
  assert.deepEqual(validateJsonSchema(schema, { label: 'a', score: 0.5, tags: ['xx'], maybe: null }), []);
  const errors = validateJsonSchema(schema, { label: 'c', score: 2, tags: ['x'], extra: 1 });
  assert.ok(errors.some((line) => line.includes('$.label: must be one of')));
  assert.ok(errors.some((line) => line.includes('$.score: above maximum')));
  assert.ok(errors.some((line) => line.includes('$.tags[0]: shorter than minLength')));
  assert.ok(errors.some((line) => line.includes('unexpected key "extra"')));
  assert.equal(validateJsonSchema({ type: 'integer' }, 1.2).length, 1);
  assert.equal(validateJsonSchema({ oneOf: [{ type: 'number' }, { type: 'integer' }] }, 2).length, 1);
});

test('strict, fence, and loose JSON extraction have distinct behavior', () => {
  assert.deepEqual(extractJson('{"a":1}', 'strict').value, { a: 1 });
  assert.throws(() => extractJson('Here is JSON: {"a":1}', 'strict'), (error) => error.code === 'MODEL_JSON_NOT_FOUND');
  assert.deepEqual(extractJson('```json\n{"a":1}\n```', 'fence').value, { a: 1 });
  assert.throws(() => extractJson('prefix {"a":1} suffix', 'fence'), (error) => error.code === 'MODEL_JSON_NOT_FOUND');
  assert.deepEqual(extractJson('prefix {"a":"}"} suffix', 'loose').value, { a: '}' });
  assert.throws(() => extractJson('{"a":1} {"b":2}', 'strict'), (error) => error.code === 'MODEL_JSON_NOT_FOUND');
  assert.throws(() => extractJson('```json\n{}\n```\n```json\n{}\n```', 'fence'), (error) => error.code === 'MODEL_JSON_NOT_FOUND');
});
