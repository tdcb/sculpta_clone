# Contributing to Sculta

Contributions are very welcome! Check [`ROADMAP.md`](ROADMAP.md) or the blueprints in [`contribute/`](contribute/README.md) to see what's planned.

*(If you're an AI agent, see [`AGENTS.md`](AGENTS.md) and [`SKILL.md`](SKILL.md).)*

## Build & Test

```bash
cargo test                # core unit, integration & fuzz-invariant tests
cargo build --release     # native CLI + MCP binaries
npm run build:wasm && npm test   # WASM bundle + npm smoke tests
```

Optional crates (excluded from `default-members`): `cargo build --release -p sculta-server`.

## Repo Layout

- `crates/sculta-core` — mesh kernel, booleans, ops, UVs, spatial queries, preview renderer, import/export
- `crates/sculta-lang` — `Sculta-Pipe` DSL, parser, evaluator, GBNF grammar
- `crates/sculta-cli` / `sculta-mcp` / `sculta-wasm` — CLI, stdio MCP server, and `sculta` WASM package
- `crates/sculta-server` — opt-in headless HTTP worker
- `contribute/` — blueprints and notes for upcoming features and addons

## Four Rules to Keep in Mind

1. **Keep core tiny:** Core `sculta` stays ~1.7–1.8 MB native / ~0.8 MB WASM (pure Rust, minimal deps).
2. **Keep MCP compact:** Core `sculta-mcp` stays under **800 `o200k` tokens** (currently 723).
3. **Strict watertightness by default:** `--strict` must reject non-manifold, open-boundary, inverted-winding, `NaN`, or zero-volume results and roll back cleanly.
4. **Domain pipelines live in opt-in crates:** Big domain workflows (3D printing, UE5, etc.) go in their own workspace crate excluded from `default-members` (`0` bytes / `0` tokens added to core). Rigging, animation, map baking, and full PBR/EEVEE-class rendering are separate companion apps, not part of core Sculta.

## Sending Changes

- **Bug fix or small improvement?** Just open a PR with a test covering the change.
- **Big new feature, op, or addon crate?** Open a quick GitHub Issue first so we agree on the shape before you spend time building it.
- License: `GPL-3.0-or-later` ([`LICENSE`](LICENSE)).

## Versioning

`main` carries the next pre-release version (currently `0.4.7-dev`), never the last released
number: right after cutting `vX.Y.Z`, bump the `version` in `Cargo.toml`, `package.json` and
`package-lock.json` (the top-level entry and the root `packages[""]` entry) to `X.(Y+1)-dev`
in the same commit, then rebuild the bundled WASM with `npm run build:wasm` so the checked-in
`wasm/sculta.wasm` carries the same number. That way `--version`, MCP `serverInfo`, and the
`generator` / `extras.sculta_version` GLB stamps of any build from `main` — including the
bundled WASM used straight from a checkout — say "not a release", and `main` can never share a
version number with what is on npm or in GitHub Releases (#456). After bumping, verify that
`node bin/sculta.mjs --version` and the stamps of a `--out file.glb` export agree. Cutting a
release bumps the same files to the exact `X.Y.Z` being tagged.
