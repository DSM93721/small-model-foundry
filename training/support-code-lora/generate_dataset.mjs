#!/usr/bin/env node
// Deterministic, synthetic support-queue dataset. No real customer data is used.
import fs from 'node:fs';
import path from 'node:path';
import crypto from 'node:crypto';

const here = import.meta.dirname;
const task = JSON.parse(fs.readFileSync(path.join(here, 'task.json'), 'utf8'));
const sha256 = (value) => crypto.createHash('sha256').update(value).digest('hex');

const categories = {
  billing: {
    pools: {
      item: ['the Pro plan', 'our Team subscription', 'the annual license', 'the support retainer'],
      amount: ['$29', '$99', '$149', '$240'],
      method: ['card', 'invoice', 'bank transfer'],
    },
    train: [
      'I was billed twice for {item} and need a refund.',
      'Why did {item} renew at {amount}? Please correct the charge on my {method}.',
      'My payment for {item} failed, but your system still marked it paid.',
      'There is an unknown charge of {amount} on my {method} statement from your service.',
    ],
    eval: [
      'Please send a corrected invoice for {item}; the tax line is wrong.',
      'Cancel the upcoming renewal for {item} and confirm the final {amount} charge to my {method}.',
    ],
  },
  technical: {
    pools: {
      feature: ['reports', 'dashboard', 'invoice export', 'contacts', 'activity feed'],
      device: ['desktop app', 'iPhone', 'Android phone', 'work laptop'],
    },
    train: [
      'The {feature} page crashes every time I open it on the {device}.',
      'Exporting the {feature} report fails with an error after a few seconds.',
      'Since this morning, the {feature} sync has stopped updating on the {device}.',
      'The app freezes when I attach a CSV to the {feature} record.',
    ],
    eval: [
      'Clicking save in {feature} returns a blank error and loses my changes on the {device}.',
      'The {device} client cannot load {feature}; the spinner runs forever.',
    ],
  },
  account: {
    pools: {
      login: ['work account', 'email login', 'admin profile', 'SSO account', 'team workspace'],
      person: ['a former contractor', 'our old office manager', 'a departing employee', 'a temporary reviewer'],
      channel: ['email', 'authenticator app', 'SMS', 'recovery phone'],
    },
    train: [
      'I am locked out after resetting my {login} and the code never arrives by {channel}.',
      'Please remove {person} from our workspace; they no longer need access.',
      'How can I turn on two-factor authentication for my {login}?',
      'I need to change the contact details on my {login} before the migration.',
    ],
    eval: [
      'Our new teammate cannot accept the workspace invitation for the {login}.',
      'I lost access to the {channel} for my {login}; how do I regain access?',
    ],
  },
  other: {
    pools: {
      tool: ['Slack', 'Excel', 'GitHub', 'Zapier', 'Notion'],
      feature: ['reports', 'contacts', 'billing', 'dashboard'],
      team: ['sales', 'design', 'operations', 'finance'],
      event: ["next quarter's summit", 'the spring meetup', 'our partner day', 'a customer webinar'],
    },
    train: [
      'Do you have a guide for connecting {tool} to your API?',
      'Please add a dark mode option to the {feature} dashboard.',
      'Can we schedule a training session for our {team} team next week?',
      'We would like to discuss a partnership for {event}.',
    ],
    eval: [
      'Is there a webhook event when the {feature} status changes for our {team} team?',
      'Could you share your security questionnaire for our {team} vendor review?',
    ],
  },
};

function render(template, pools, index) {
  let text = template;
  const keys = [...template.matchAll(/\{([a-z]+)\}/g)].map((match) => match[1]);
  for (const [offset, key] of [...new Set(keys)].entries()) {
    const values = pools[key];
    if (!values) throw new Error(`missing pool ${key}`);
    text = text.replaceAll(`{${key}}`, values[(index + offset) % values.length]);
  }
  return text;
}

function build(split, repeats) {
  const rows = [];
  for (const [category, spec] of Object.entries(categories)) {
    spec[split].forEach((template, templateIndex) => {
      for (let variant = 0; variant < repeats; variant += 1) {
        const input = render(template, spec.pools, variant);
        rows.push({
          id: `${split}-${category}-${String(templateIndex + 1).padStart(2, '0')}-${variant + 1}`,
          group: `${split}-${category}-${templateIndex + 1}`,
          input,
          output: { category, code: task.labels[category] },
        });
      }
    });
  }
  return rows;
}

function writeJsonl(name, rows) {
  const body = rows.map((row) => JSON.stringify(row)).join('\n') + '\n';
  fs.writeFileSync(path.join(here, name), body);
  return { name, records: rows.length, bytes: Buffer.byteLength(body), sha256: sha256(body) };
}

const train = build('train', 4);
const evalRows = build('eval', 3);
const seenIds = new Set();
const seenInputs = new Set();
for (const row of [...train, ...evalRows]) {
  if (seenIds.has(row.id)) throw new Error(`duplicate id: ${row.id}`);
  if (seenInputs.has(row.input)) throw new Error(`duplicate input: ${row.input}`);
  seenIds.add(row.id);
  seenInputs.add(row.input);
}
const trainFile = writeJsonl('train.jsonl', train);
const evalFile = writeJsonl('eval.jsonl', evalRows);
const manifest = {
  schema: 'smf.support-code-dataset.v1',
  generatedBy: 'generate_dataset.mjs',
  synthetic: true,
  realCustomerData: false,
  taskSha256: sha256(fs.readFileSync(path.join(here, 'task.json'))),
  counts: { train: train.length, eval: evalRows.length },
  splitPolicy: 'train and eval use disjoint message templates; every category is balanced',
  labelBalance: Object.fromEntries(Object.keys(categories).map((category) => [category, {
    train: train.filter((row) => row.output.category === category).length,
    eval: evalRows.filter((row) => row.output.category === category).length,
  }])),
  files: [trainFile, evalFile],
};
fs.writeFileSync(path.join(here, 'manifest.json'), JSON.stringify(manifest, null, 2) + '\n');
console.log(JSON.stringify(manifest, null, 2));
