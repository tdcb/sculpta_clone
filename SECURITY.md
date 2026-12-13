# Security Policy

## Reporting a vulnerability

Please **do not** open a public issue for security problems.

Report them privately through GitHub's private vulnerability reporting:
**[Security → Report a vulnerability](https://github.com/wrong-nebula/sculta/security/advisories/new)**.

Include what you can of:

- the affected component (e.g. `sculta-mcp` / `bin/sculta-mcp.mjs`, `sculta` CLI, `sculta-server`, WASM/npm package, an importer or exporter),
- the version or commit you tested,
- steps or a script to reproduce, and the impact you observed,
- a suggested fix, if you have one.

We will acknowledge the report in the advisory, keep you updated as we investigate, and coordinate a fix and disclosure date with you. Reporters are credited in the published advisory unless they prefer otherwise.

## Supported versions

Security fixes go into `main` and ship in the next release. Only the latest published release (npm `sculta-3d` and GitHub releases) is supported.

## Scope

Examples of issues we want to hear about:

- reading or writing files outside the folders allowed by `--root` / `SCULTA_MCP_ROOT` in the MCP servers,
- path traversal or arbitrary file writes through export or import paths,
- crashes, hangs or memory exhaustion triggered by crafted scripts or imported model files,
- anything that lets untrusted `Sculta-Pipe` input escape the evaluator.
