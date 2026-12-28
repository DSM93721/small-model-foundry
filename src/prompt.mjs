import { FoundryError, fail } from './errors.mjs';

const PLACEHOLDER = /\{\{([^{}]+)\}\}/g;

export function assertTemplate(template, field = 'userTemplate') {
  const names = [...String(template).matchAll(PLACEHOLDER)].map((match) => match[1].trim());
  for (const name of names) {
    if (name !== 'input') fail('INVALID_TEMPLATE', `${field} may only use {{input}}, found {{${name}}}`);
  }
  return names;
}

export function renderTemplate(template, { input }) {
  assertTemplate(template);
  const rendered = String(template).replaceAll('{{input}}', String(input));
  if (PLACEHOLDER.test(rendered)) {
    PLACEHOLDER.lastIndex = 0;
    throw new FoundryError('INVALID_TEMPLATE', 'Unresolved placeholder after rendering');
  }
  PLACEHOLDER.lastIndex = 0;
  return rendered;
}

export function buildMessages(expert, request) {
  const content = renderTemplate(expert.userTemplate, request);
  return [
    { role: 'system', content: expert.system },
    { role: 'user', content },
  ];
}
