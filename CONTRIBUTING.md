# Contributing

Issues and focused pull requests are welcome.

Before opening a change:

1. Run `node --test`.
2. Run `node bin/smf.mjs validate --root examples`.
3. Run `node bin/smf.mjs audit .` and keep the report at zero findings.
4. Add a failing test for a new behaviour or bug before changing implementation.
5. Keep runtime code dependency-free and Node.js 20+ compatible.
6. Do not commit model weights, adapters, credentials, `.smf/`, or raw data with personal information.

Changes to routing semantics must update [DESIGN.md](docs/DESIGN.md) and a boundary test. Changes to descriptors must update [SCHEMAS.md](docs/SCHEMAS.md). Do not weaken fail-closed checks (ambiguity, adapter digest, JSON strictness, or privacy scanning) without an explicit compatibility discussion.
