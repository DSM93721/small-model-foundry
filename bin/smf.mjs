#!/usr/bin/env node
import { runCli } from '../src/cli.mjs';

runCli(process.argv.slice(2)).catch((error) => {
  const payload = {
    ok: false,
    error: {
      code: error.code || 'SMF_UNEXPECTED',
      message: error.message || String(error),
      ...(error.details === undefined ? {} : { details: error.details }),
    },
  };
  process.stderr.write(JSON.stringify(payload) + '\n');
  process.exitCode = Number.isInteger(error.exitCode) ? error.exitCode : 2;
});
