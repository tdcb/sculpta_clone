#!/usr/bin/env node
/**
 * sculta-mcp — Compact stdio JSON-RPC 2.0 MCP server (4 tools, ~1,000 o200k tokens).
 * Powered by Sculta's bundled pure-Rust WebAssembly engine (zero external dependencies).
 * Full parity with native `sculta-mcp`: fused `eval(out=[...])`, batched `export(paths=[...])`,
 * named `view`, single-part `inspect(part=...)`, staleness tracking, and `--log`/`SCULTA_MCP_LOG`.
 */

import { lstatSync, readFileSync, readlinkSync, realpathSync } from "node:fs";
import { appendFile, mkdir, readFile, stat, writeFile } from "node:fs/promises";
import { delimiter, dirname, extname, isAbsolute, join, parse, sep } from "node:path";
import { performance } from "node:perf_hooks";
import { createInterface } from "node:readline";
import { loadSculta } from "../lib/index.mjs";
import { writeBlendFromGlbBytes } from "./blend-bridge.mjs";

const VERSION = JSON.parse(
  readFileSync(new URL("../package.json", import.meta.url), "utf-8")
).version;

function buildToolsSchema(specPipe) {
  return [
    {
      name: "eval",
      description: `Run Sculta-Pipe (strict=true default auto-rolls back; auto-lints; out[] exports + inline PNG).\n${specPipe}`,
      inputSchema: {
        type: "object",
        properties: {
          code: { type: "string" },
          strict: { type: "boolean" },
          out: {
            type: "array",
            items: { type: "string" },
            description: "Export/render paths (.png returns inline).",
          },
          part: { type: "string" },
          scene: { type: "boolean", description: "All parts." },
          size: { type: "integer" },
          view: {
            type: "string",
            enum: ["quad", "front", "back", "right", "left", "top", "iso"],
          },
        },
        required: ["code"],
      },
    },
    {
      name: "inspect",
      description: "Scene invariants, single-part features, full lint/contacts, or topic spec.",
      inputSchema: {
        type: "object",
        properties: {
          topic: {
            type: "string",
            enum: ["deform", "curves", "uv", "normals", "remesh", "scene"],
            description: "Spec topic.",
          },
          part: { type: "string" },
          lint: { type: "boolean" },
        },
      },
    },
    {
      name: "tx",
      description: "CoW snapshot (eval strict=true already auto-rolls back errors).",
      inputSchema: {
        type: "object",
        properties: {
          action: { type: "string", enum: ["checkpoint", "rollback", "undo", "reset"] },
          tag: { type: "string" },
        },
        required: ["action"],
      },
    },
    {
      name: "export",
      description: "Export .glb/.step/.3mf/.stl/.obj/.svg/.blend/.png (PNGs return inline).",
      inputSchema: {
        type: "object",
        properties: {
          path: { type: "string" },
          paths: { type: "array", items: { type: "string" } },
          part: { type: "string" },
          scene: { type: "boolean", description: "All parts." },
          size: { type: "integer", description: "PNG px." },
          view: { type: "string", description: "quad|front|back|right|left|top|iso" },
        },
      },
    },
  ];
}

function parseRoots(argv, envRoot) {
  const roots = [];
  for (let i = 0; i < argv.length; i++) {
    if (argv[i] === "--root" && i + 1 < argv.length) {
      roots.push(argv[++i]);
    } else if (argv[i].startsWith("--root=")) {
      roots.push(argv[i].slice("--root=".length));
    }
  }
  if (typeof envRoot === "string") roots.push(...envRoot.split(delimiter));
  const given = roots.map((r) => r.trim()).filter(Boolean);
  // A root that cannot be resolved allows nothing, as in the native server.
  return { limited: given.length > 0, dirs: given.map((r) => realPath(r)).filter((r) => r !== null) };
}

/** Most symlinks followed while resolving one path, as Linux's own limit. */
const MAX_LINK_HOPS = 40;

/**
 * Where `p` really points: symlinks (dangling ones too) resolved on the nearest existing
 * ancestor, then the missing tail appended. Returns null for a symlink loop, an unreadable
 * link, or a ".." after a missing folder: collapsing that on paper would skip any symlink
 * before it, so the caller refuses it rather than guess. Uses realpath(3), not Node's
 * JS realpath, which collapses ".." before looking at the disk.
 *
 * A path is checked, then opened again by name, so a symlink swapped inside a root between
 * the two can escape. Exploiting that needs a second writer inside the root.
 */
function realPath(p, hops = 0) {
  // A drive-relative path ("D:foo" on Windows) is relative to that drive's own folder, not ours.
  if (!isAbsolute(p) && parse(p).root !== "") return null;
  const abs = isAbsolute(p) ? p : process.cwd() + sep + p;
  // Split by hand: path.join and path.resolve would collapse ".." on paper.
  const top = parse(abs).root;
  const parts = abs
    .slice(top.length)
    .split(sep === "\\" ? /[\\/]/ : "/")
    .filter((s) => s !== "" && s !== ".");
  const tail = [];
  for (;;) {
    const cur = top + parts.join(sep);
    try {
      return join(realpathSync.native(cur), ...tail);
    } catch {
      // Not resolvable as it stands: a dangling link, or a part that does not exist yet.
    }
    let isLink = false;
    try {
      isLink = lstatSync(cur).isSymbolicLink();
    } catch {
      // Does not exist yet.
    }
    if (isLink) {
      if (hops >= MAX_LINK_HOPS) return null;
      let target;
      try {
        target = readlinkSync(cur);
      } catch {
        return null;
      }
      if (!isAbsolute(target) && parse(target).root !== "") return null;
      // A rooted target with no drive (\foo on Windows) stays on the link's drive.
      const noDrive = sep === "\\" && /^[\\/](?![\\/])/.test(target);
      const next = !isAbsolute(target)
        ? top + [...parts.slice(0, -1), target].join(sep)
        : noDrive
          ? top.replace(/[\\/]+$/, "") + target
          : target;
      return realPath([next, ...tail].join(sep), hops + 1);
    }
    if (parts.length === 0 || parts[parts.length - 1] === "..") return null;
    tail.unshift(parts.pop());
  }
}

// Opt-in file-access roots (`--root DIR`, repeatable, or `SCULTA_MCP_ROOT=DIR[:DIR]`).
// Empty = unrestricted (previous behaviour).
const ROOTS = parseRoots(process.argv.slice(2), process.env.SCULTA_MCP_ROOT);

function insideRoots(real) {
  return (
    real !== null &&
    ROOTS.dirs.some((root) => real === root || real.startsWith(root.endsWith(sep) ? root : root + sep))
  );
}

function assertInsideRoots(p, what) {
  if (!ROOTS.limited) return;
  if (insideRoots(realPath(p))) return;
  if (ROOTS.dirs.length === 0) throw new Error(`${what} '${p}' refused: no --root folder could be resolved`);
  throw new Error(`${what} '${p}' is outside the allowed --root folder(s): ${ROOTS.dirs.join(", ")}`);
}

function parseLogPath(argv, envLog) {
  for (let i = 0; i < argv.length; i++) {
    if (argv[i] === "--log" && i + 1 < argv.length) {
      const val = argv[i + 1].trim();
      if (val) return val;
    } else if (argv[i].startsWith("--log=")) {
      const val = argv[i].slice("--log=".length).trim();
      if (val) return val;
    }
  }
  const envVal = typeof envLog === "string" ? envLog.trim() : "";
  return envVal || null;
}

function collectEvalOutPaths(args) {
  if (args?.out == null) return [];
  if (typeof args.out === "string") {
    const s = args.out.trim();
    if (!s) throw new Error("'out' path must be non-empty");
    return [s];
  }
  if (!Array.isArray(args.out)) {
    throw new Error("'out' must be a path string or array of path strings");
  }
  const out = [];
  for (const item of args.out) {
    if (typeof item !== "string" || !item.trim()) {
      throw new Error("every entry in 'out' must be a non-empty string");
    }
    const s = item.trim();
    if (!out.includes(s)) out.push(s);
  }
  return out;
}

function collectExportPaths(args) {
  const out = [];
  if (args?.path !== undefined) {
    if (typeof args.path !== "string" || !args.path.trim()) {
      throw new Error("'path' must be a non-empty string");
    }
    out.push(args.path.trim());
  }
  if (args?.paths !== undefined) {
    if (!Array.isArray(args.paths)) {
      throw new Error("'paths' must be an array of non-empty strings");
    }
    for (const item of args.paths) {
      if (typeof item !== "string" || !item.trim()) {
        throw new Error("every entry in 'paths' must be a non-empty string");
      }
      const s = item.trim();
      if (!out.includes(s)) out.push(s);
    }
  }
  if (out.length === 0) {
    throw new Error("missing 'path' or non-empty 'paths'");
  }
  return out;
}

const ARG_KINDS = {
  boolean: ["a boolean", (v) => typeof v === "boolean"],
  string: ["a string", (v) => typeof v === "string"],
  size: ["an integer", Number.isInteger],
};

/**
 * An optional argument: absent or null is undefined; any other value must be of `kind`, so
 * `"scene": "true"` is an error instead of quietly meaning the default (as in the native server).
 */
function optArg(args, key, kind) {
  const v = args?.[key];
  if (v == null) return undefined;
  const [what, ok] = ARG_KINDS[kind];
  if (!ok(v)) throw new Error(`'${key}' must be ${what}, got ${JSON.stringify(v)}`);
  return v;
}

/** A non-empty trimmed string, or undefined. */
function optStr(args, key) {
  const s = optArg(args, key, "string")?.trim();
  return s ? s : undefined;
}

function pngDimensions(bytes, fallback) {
  if (
    bytes instanceof Uint8Array &&
    bytes.length >= 24 &&
    bytes[0] === 0x89 &&
    bytes[1] === 0x50 &&
    bytes[2] === 0x4e &&
    bytes[3] === 0x47 &&
    bytes[12] === 0x49 &&
    bytes[13] === 0x48 &&
    bytes[14] === 0x44 &&
    bytes[15] === 0x52
  ) {
    const view = new DataView(bytes.buffer, bytes.byteOffset, bytes.byteLength);
    return [view.getUint32(16, false), view.getUint32(20, false)];
  }
  return [fallback, fallback];
}

async function exportSinglePath(session, p, { part, isScene, size, view }) {
  const parent = dirname(p);
  if (parent && parent !== ".") {
    await mkdir(parent, { recursive: true });
  }
  const ext = extname(p).replace(/^\./, "").toLowerCase();
  if (isScene) {
    const partsCount = Object.keys(session.inspect().parts ?? {}).length;
    if (ext === "png") {
      const t0 = performance.now();
      const deferMark = typeof session.canMarkRendered === "function" && session.canMarkRendered();
      const bytes = session.exportViewPngBytes({ size, view, scene: true, markRendered: !deferMark });
      await writeFile(p, bytes);
      if (deferMark) session.markRendered();
      const [w, h] = pngDimensions(bytes, size);
      const ms = performance.now() - t0;
      return [
        `OK rendered ${w}x${h} scene ${view} preview '${p}' (parts=${partsCount}) [${ms.toFixed(2)}ms]`,
        bytes,
      ];
    }
    if (ext === "svg") {
      const t0 = performance.now();
      const svg = session.exportSceneSvg();
      await writeFile(p, svg, "utf-8");
      const ms = performance.now() - t0;
      return [
        `OK drew scene engineering blueprint '${p}' (parts=${partsCount}) [${ms.toFixed(2)}ms]`,
        null,
      ];
    }
    if (ext === "blend") {
      await writeBlendFromGlbBytes(session.exportSceneBytes("glb"), p);
      const byteLen = (await stat(p)).size;
      return [`OK exported multi-node scene '${p}' (${byteLen} bytes, parts=${partsCount})`, null];
    }
    const bytes = session.exportSceneBytes(ext);
    await writeFile(p, bytes);
    return [`OK exported multi-node scene '${p}' (${bytes.length} bytes, parts=${partsCount})`, null];
  }

  const t0 = performance.now();
  if (ext === "png") {
    const deferMark = typeof session.canMarkRendered === "function" && session.canMarkRendered();
    const bytes = session.exportViewPngBytes({ part, size, view, scene: false, markRendered: !deferMark });
    await writeFile(p, bytes);
    if (deferMark) session.markRendered();
    const [w, h] = pngDimensions(bytes, size);
    const ms = performance.now() - t0;
    return [`OK rendered ${w}x${h} ${view} preview '${p}' [${ms.toFixed(2)}ms]`, bytes];
  }
  if (ext === "blend") {
    await writeBlendFromGlbBytes(session.exportBytes("glb", { part }), p);
  } else {
    const writtenBytes = session.exportBytes(ext, { part, size });
    await writeFile(p, writtenBytes);
  }
  const ms = performance.now() - t0;
  if (ext === "svg") {
    return [`OK drew engineering blueprint '${p}' [${ms.toFixed(2)}ms]`, null];
  }
  const inv = session.invariants(part);
  const volume = Number(inv.volume);
  const volumeText = volume > 0 && volume < 0.001 ? volume.toExponential(2) : volume.toFixed(3);
  return [
    `OK exported '${p}' V=${inv.verts} F=${inv.faces} WT=${inv.watertight ? "ok" : "BAD"} NM=${inv.non_manifold_edges} vol=${volumeText}`,
    null,
  ];
}

function multiPartSingleExportNote(session, part, isScene) {
  if (isScene || part) return null;
  const sync = session.syncStatus();
  const count = Number(sync.parts ?? 0);
  if (count <= 1) return null;
  const last = sync.last_part || "last";
  return `NOTE: exported last part '${last}' only (parts=${count}); pass scene=true for all parts`;
}

function consumedHelperExportNote(session, isScene) {
  if (!isScene) return null;
  const helpers = session.syncStatus().consumed_helpers;
  if (!Array.isArray(helpers) || helpers.length === 0) return null;
  return `note: scene includes ${helpers.length} consumed helper(s) [${helpers.join(", ")}]; prefix with '_' or del() to omit`;
}

// Track only successful preloads for the lifetime of their WASM session.
const loadedAssets = new WeakMap();

async function preloadLocalAssets(session, code) {
  // Skip comments and quoted text before considering literal load/import calls.
  const re = /#[^\r\n]*|"(?:\\.|[^"\\\r\n])*"|'(?:\\.|[^'\\\r\n])*'|\b(?:load|import)\s*\(\s*(?:(?:path|file)\s*=\s*)?["']([^"']+)["']/g;
  const seen = new Set();
  for (const m of code.matchAll(re)) {
    if (m[1] === undefined) continue;
    const key = m[1].trim();
    if (!key || seen.has(key)) continue;
    seen.add(key);
    assertInsideRoots(key, "load() path");
    let bytes;
    try {
      bytes = await readFile(key);
    } catch (err) {
      // Never evaluate against an older copy when refreshing a known asset failed.
      if (loadedAssets.get(session)?.has(key)) throw err;
      // A first-time match may be in a comment. Let load() diagnose it if executed.
      continue;
    }
    session.insertAsset(key, bytes);
    if (!loadedAssets.has(session)) loadedAssets.set(session, new Set());
    loadedAssets.get(session).add(key);
  }
}

const renderViews = new Set(["quad", "all", "front", "f", "back", "b", "right", "r", "left", "l", "top", "t", "iso", "hero"]);

function exportOptions(args, paths) {
  const part = optStr(args, "part") ?? "";
  const isScene = optArg(args, "scene", "boolean") ?? false;
  if (paths.length && part && isScene) throw new Error("Choose 'part' or 'scene=true' for export, not both");
  const size = optArg(args, "size", "size") ?? 512;
  const view = optArg(args, "view", "string")?.trim() ?? "quad";
  if (paths.some((path) => extname(path).toLowerCase() === ".png")) {
    if (size < 0 || size > 0xffffffff) {
      throw new Error(`'size' must be a non-negative 32-bit integer, got ${size}`);
    }
    if (!renderViews.has(view.toLowerCase())) {
      throw new Error("'view' must name a preview angle: quad, front, back, right, left, top, or iso");
    }
  }
  return { part, isScene, size, view };
}

/**
 * Refuse an argument the tool does not declare, so a typo (`stirct`) or an option the tool
 * does not have (`camera`) is an error instead of being ignored. Same text as native.
 */
function unknownArgumentError(tools, name, args) {
  const valid = tools.find((t) => t.name === name)?.inputSchema.properties;
  if (!valid) return null;
  if (typeof args !== "object" || Array.isArray(args)) return "ERR: tool arguments must be an object";
  const unknown = Object.keys(args).sort().find((k) => !Object.hasOwn(valid, k));
  if (unknown === undefined) return null;
  return `ERR: ${name}: unknown argument '${unknown}' (valid: ${Object.keys(valid).sort().join(", ")})`;
}

async function handleToolCall(engine, session, name, args) {
  try {
    if (name === "eval") {
      if (typeof args?.code !== "string") {
        return [true, "ERR: missing 'code' string", []];
      }
      const outPaths = collectEvalOutPaths(args);
      for (const p of outPaths) assertInsideRoots(p, "output path");
      const { part, isScene, size, view } = exportOptions(args, outPaths);
      const strict = optArg(args, "strict", "boolean") ?? true;
      await preloadLocalAssets(session, args.code);
      const obs = session.eval(args.code, { strict });
      const lines = [obs.text];
      const critique = session.lint().critique;
      if (typeof critique === "string" && critique.length > 0) {
        lines.push(critique);
      }
      if (outPaths.length === 0) {
        return [false, lines.join("\n"), []];
      }
      const pngs = [];
      for (const p of outPaths) {
        try {
          const [msg, pngBytes] = await exportSinglePath(session, p, { part, isScene, size, view });
          lines.push(msg);
          if (pngBytes) pngs.push(pngBytes);
        } catch (exportErr) {
          const detail = exportErr instanceof Error ? exportErr.message : String(exportErr);
          const rev = session.syncStatus().rev;
          lines.push(`ERR: export '${p}' failed after eval succeeded (scene at r${rev}): ${detail}`);
          return [true, lines.join("\n"), []];
        }
      }
      const note = multiPartSingleExportNote(session, part, isScene);
      if (note) lines.push(note);
      const helperNote = consumedHelperExportNote(session, isScene);
      if (helperNote) lines.push(helperNote);
      return [false, lines.join("\n"), pngs];
    }
    if (name === "inspect") {
      const topic = optStr(args, "topic");
      const lint = optArg(args, "lint", "boolean") ?? false;
      const partName = optStr(args, "part");
      if (topic) {
        return [false, engine.specTopic(topic), []];
      }
      if (lint) {
        return [false, session.lint().text, []];
      }
      if (partName) {
        const obsText = session.inspectPart(partName);
        const featText = session.features(partName).text;
        return [false, `${obsText}\n${featText}`, []];
      }
      const obs = session.inspect();
      return [false, obs.text, []];
    }
    if (name === "tx") {
      const action = optArg(args, "action", "string") ?? "";
      const tag = optStr(args, "tag") ?? "";
      const msg = session.tx(action, tag);
      return [false, msg, []];
    }
    if (name === "export") {
      const paths = collectExportPaths(args);
      for (const p of paths) assertInsideRoots(p, "output path");
      const { part, isScene, size, view } = exportOptions(args, paths);
      const lines = [];
      const pngs = [];
      for (const p of paths) {
        try {
          const [msg, pngBytes] = await exportSinglePath(session, p, { part, isScene, size, view });
          lines.push(msg);
          if (pngBytes) pngs.push(pngBytes);
        } catch (err) {
          const detail = err instanceof Error ? err.message : String(err);
          lines.push(`ERR: export '${p}' failed: ${detail}`);
          return [true, lines.join("\n"), []];
        }
      }
      const note = multiPartSingleExportNote(session, part, isScene);
      if (note) lines.push(note);
      const helperNote = consumedHelperExportNote(session, isScene);
      if (helperNote) lines.push(helperNote);
      return [false, lines.join("\n"), pngs];
    }
    return [true, `ERR: unknown tool '${name}' (valid: eval, inspect, tx, export)`, []];
  } catch (err) {
    return [true, `ERR: ${err instanceof Error ? err.message : String(err)}`, []];
  }
}

async function appendJournal(logPath, recSeq, tool, args, session, isError, text, pngs, ms) {
  try {
    const parent = dirname(logPath);
    if (parent && parent !== ".") {
      await mkdir(parent, { recursive: true });
    }
    let sync = { rev: 0, stale_render: false, stale_export: false };
    try {
      sync = session.syncStatus();
    } catch {
      // Ignore if session trapped
    }
    const entry = {
      rec: `r${recSeq}`,
      tool,
      rev: sync.rev,
      ms: Math.round(ms * 100) / 100,
      ok: !isError,
      stale_render: sync.stale_render,
      stale_export: sync.stale_export,
      images: isError ? 0 : pngs.length,
      args,
      summary: String(text || "").split("\n")[0] || "",
      text,
    };
    await appendFile(logPath, JSON.stringify(entry) + "\n", "utf-8");
    return null;
  } catch (err) {
    return err instanceof Error ? err : new Error(String(err));
  }
}

async function runServer() {
  let logPath = parseLogPath(process.argv.slice(2), process.env.SCULTA_MCP_LOG);
  if (ROOTS.dirs.length > 0 && !insideRoots(realPath(process.cwd()))) {
    // Keep relative logs in the launch folder. Preserve symlinks followed by "..".
    if (logPath && !isAbsolute(logPath)) logPath = process.cwd() + sep + logPath;
    try {
      process.chdir(ROOTS.dirs[0]);
    } catch (err) {
      process.stderr.write(`ERR: cannot enter --root '${ROOTS.dirs[0]}': ${err.message}\n`);
      process.exit(2);
    }
  }
  let engine = await loadSculta();
  const specPipe = engine.spec({ dialect: "pipe", gbnf: false });
  const tools = buildToolsSchema(specPipe);
  let session = engine.createSession();
  let recSeq = 0;
  let journalWarningShown = false;

  const rl = createInterface({ input: process.stdin, crlfDelay: Infinity });
  const send = (obj) => process.stdout.write(JSON.stringify(obj) + "\n");

  for await (const line of rl) {
    const trimmed = line.trim();
    if (!trimmed) continue;

    let req;
    try {
      req = JSON.parse(trimmed);
    } catch (err) {
      send({
        jsonrpc: "2.0",
        id: null,
        error: { code: -32700, message: `parse error: ${err.message}` },
      });
      continue;
    }

    if (!req || typeof req !== "object" || Array.isArray(req)) continue;
    if (req.id === undefined) continue;
    const { id, method } = req;

    if (method === "initialize") {
      send({
        jsonrpc: "2.0",
        id,
        result: {
          protocolVersion: "2024-11-05",
          capabilities: { tools: {} },
          serverInfo: { name: "sculta-mcp", version: VERSION },
        },
      });
    } else if (method === "ping") {
      send({ jsonrpc: "2.0", id, result: {} });
    } else if (method === "tools/list") {
      send({ jsonrpc: "2.0", id, result: { tools } });
    } else if (method === "tools/call") {
      const name = req.params?.name ?? "";
      const args = req.params?.arguments ?? {};
      recSeq += 1;
      const t0 = performance.now();
      const argError = unknownArgumentError(tools, name, args);
      const [isError, text, pngs] = argError
        ? [true, argError, []]
        : await handleToolCall(engine, session, name, args);
      if (engine._trapped) {
        engine = await loadSculta(undefined, { fresh: true });
        session = engine.createSession();
      }
      if (logPath) {
        const error = await appendJournal(
          logPath,
          recSeq,
          name,
          args,
          session,
          isError,
          text,
          pngs,
          performance.now() - t0
        );
        if (error && !journalWarningShown) {
          journalWarningShown = true;
          process.stderr.write(`WARN: Sculta could not write the MCP journal '${logPath}': ${error.message}\n`);
        }
      }
      const content = [{ type: "text", text }];
      if (!isError && Array.isArray(pngs)) {
        for (const pngBytes of pngs) {
          if (pngBytes instanceof Uint8Array && pngBytes.length > 0) {
            content.push({
              type: "image",
              data: Buffer.from(pngBytes).toString("base64"),
              mimeType: "image/png",
            });
          }
        }
      }
      send({
        jsonrpc: "2.0",
        id,
        result: {
          content,
          isError,
        },
      });
    } else {
      send({
        jsonrpc: "2.0",
        id,
        error: { code: -32601, message: `method not found: ${method}` },
      });
    }
  }
  session.free();
}

runServer().catch((err) => {
  process.stderr.write(`ERR: ${err instanceof Error ? err.message : String(err)}\n`);
  process.exit(1);
});
