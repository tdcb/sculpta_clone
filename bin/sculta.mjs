#!/usr/bin/env node
/**
 * sculta CLI — cross-platform pure-WASM headless 3D polyhedral modeling engine.
 */

import { readFileSync } from "node:fs";
import { readFile, writeFile } from "node:fs/promises";
import { extname } from "node:path";
import { loadSculta } from "../lib/index.mjs";
import { writeBlendFromGlbBytes } from "./blend-bridge.mjs";

const VERSION = JSON.parse(
  readFileSync(new URL("../package.json", import.meta.url), "utf-8")
).version;

const scriptOptions = "[--dialect|-d pipe|compact] [--unit|-u UNIT] [--strict|--no-strict] [--json] [--critique] [--raw-box] [--scene] [--pivot origin|center|base] [--smooth DEG]";
const previewOptions = "[--size PX] [--view quad|front|back|right|left|top|iso]";
const scriptUsage = `${scriptOptions} [--out|-o FILE] [--render PNG] [--draw SVG] ${previewOptions} [file|-]`;
const commandUsage = new Map([
  ["eval", `sculta eval ${scriptUsage}`],
  ["lint", `sculta lint ${scriptUsage}`],
  ["render", `sculta render ${scriptOptions} (--out|-o|--render) PNG [--draw SVG] ${previewOptions} [file|-]`],
  ["draw", `sculta draw ${scriptOptions} (--out|-o|--draw) SVG [--render PNG] ${previewOptions} [file|-]`],
  ["spec", "sculta spec [--dialect|-d pipe|compact] [--topic|-t TOPIC | TOPIC] [--gbnf]"],
  ["mcp", "sculta mcp [--root DIR]... [--log FILE]"],
  ["version", "sculta version | sculta --version | sculta -V"],
]);

function printHelp() {
  process.stdout.write(
    `sculta ${VERSION} (WASM) — pure-Rust headless 3D polyhedral modeling engine for AI agents\n\n` +
      `USAGE:\n  ${[...commandUsage.values()].join("\n  ")}\n` +
      `  sculta help [subcommand]\n  sculta --help\n\n` +
      `KEY OPTIONS:\n` +
      `  --scene               Export/render/draw ALL named parts together\n` +
      `                        (default without --scene exports ONLY the last-modified part)\n` +
      `  --out, -o FILE        Write a mesh or PNG. Repeat or separate paths with commas for eval and lint.\n` +
      `  --render PNG          Render studio preview PNG (combine with --scene for full assembly)\n` +
      `  --view VIEW           Preview angle: quad|front|back|right|left|top|iso (default: quad)\n` +
      `  --size PX             Preview PNG size in pixels (default: 512)\n` +
      `  --draw SVG            Emit 3-view orthographic blueprint SVG (combine with --scene for full assembly)\n` +
      `  --unit, -u UNIT       Model unit: m|cm|mm|um|in|ft (default: m)\n` +
      `  --strict/--no-strict  Enforce watertight manifold geometry and reject perturbed Boolean results (default: --strict)\n` +
      `  --critique            Run deterministic craftsmanship lint & assembly contact checks\n` +
      `  --json                Emit machine-readable JSON observation to stdout\n\n` +
      `EXAMPLES:\n` +
      `  sculta eval --scene --out scene.glb --render preview.png scene.sculta\n` +
      `  sculta spec --topic deform   # also: curves, uv, remesh, scene\n\n` +
      `EXIT CODES:\n` +
      `  0  Success\n` +
      `  1  Script, I/O, or export error\n` +
      `  2  Invalid CLI usage or flag\n` +
      `  3  Strict manifold/invariant check failed\n`
  );
}

class UsageError extends Error {}

function usageErr(msg) {
  throw new UsageError(msg);
}

function requireVal(args, i, flag, hint) {
  const value = args[i + 1];
  if (value === undefined || value.trim() === "" || /^(?:--|-[A-Za-z]$)/.test(value)) {
    usageErr(`${flag} requires ${hint}`);
  }
  return value;
}

async function readStdin() {
  const chunks = [];
  for await (const chunk of process.stdin) {
    chunks.push(typeof chunk === "string" ? Buffer.from(chunk) : chunk);
  }
  return Buffer.concat(chunks).toString("utf-8");
}

function isHelp(arg) {
  return arg === "--help" || arg === "-h";
}

function unknownCommand(cmd) {
  if (cmd === "docs") {
    usageErr("unknown subcommand 'docs'. Run `sculta spec` for the language reference or `sculta --help` for usage.");
  }
  usageErr(`unknown subcommand '${cmd}'. Run \`sculta --help\`.`);
}

async function main() {
  const args = process.argv.slice(2);
  const [cmd, topic] = args;
  if (cmd === undefined || isHelp(cmd) || (cmd === "help" && (topic === undefined || isHelp(topic) || topic === "help"))) {
    printHelp();
    return;
  }

  const end = args.indexOf("--", 1);
  const helpFlag = args.slice(1, end === -1 ? args.length : end).some(isHelp);
  if (cmd === "help" || (cmd !== "--version" && cmd !== "-V" && helpFlag)) {
    const command = cmd === "help" ? topic : cmd;
    const usage = commandUsage.get(command);
    if (usage === undefined) unknownCommand(command);
    process.stdout.write(`USAGE:\n  ${usage}\n\n  -h, --help  Print this help\n`);
    return;
  }

  if (cmd === "version" || cmd === "--version" || cmd === "-V") {
    process.stdout.write(`sculta ${VERSION}\n`);
    return;
  }

  if (!commandUsage.has(cmd)) unknownCommand(cmd);
  if (cmd === "mcp") {
    await import("./sculta-mcp.mjs");
    return;
  }

  const engine = await loadSculta();

  if (cmd === "spec") {
    let dialect = "pipe";
    let gbnf = false;
    let topic = null;
    for (let i = 1; i < args.length; i++) {
      const a = args[i];
      if (a === "--dialect" || a === "-d") {
        dialect = requireVal(args, i++, a, "value (pipe|compact)");
      } else if (a === "--topic" || a === "-t") {
        topic = requireVal(args, i++, a, "value (deform|curves|uv|remesh|scene)");
      } else if (a === "--gbnf") {
        gbnf = true;
      } else if (a.startsWith("-")) {
        usageErr(`unknown flag '${a}' for 'sculta spec'. Run 'sculta --help'.`);
      } else if (topic === null) {
        topic = a;
      } else {
        usageErr(`unexpected argument '${a}' for 'sculta spec'. Run 'sculta --help'.`);
      }
    }
    try {
      const out = topic !== null ? engine.specTopic(topic) : engine.spec({ dialect, gbnf });
      process.stdout.write(out + "\n");
      return;
    } catch (err) {
      usageErr(err instanceof Error ? err.message : String(err));
    }
  }

  const isLintCmd = cmd === "lint";
  let dialect = "pipe";
  let unit = null;
  let strict = true;
  let critique = isLintCmd;
  let includeRawBox = false;
  let asJson = false;
  let exportScene = false;
  let pivot = null;
  let smoothDeg = null;
  const outPaths = [];
  let renderPath = null;
  let drawPath = null;
  let renderSize = 512;
  let renderView = "quad";
  let inFile = null;
  let optionsEnded = false;

  for (let i = 1; i < args.length; i++) {
    const a = args[i];
    if (!optionsEnded && a === "--") {
      optionsEnded = true;
      continue;
    }
    if (optionsEnded) {
      if (inFile !== null) usageErr(`unexpected extra input file '${a}' (only one script file is accepted)`);
      inFile = a;
      continue;
    }
    if (a === "--dialect" || a === "-d") {
      dialect = requireVal(args, i++, a, "value (pipe|compact)");
    } else if (a === "--unit" || a === "-u") {
      unit = requireVal(args, i++, a, "value (m|cm|mm|um|in|ft)");
    } else if (a === "--out" || a === "-o") {
      const val = requireVal(args, i++, a, "output path");
      if (cmd === "render") renderPath = val;
      else if (cmd === "draw") drawPath = val;
      else {
        for (const part of val.split(",")) {
          const trimmed = part.trim();
          if (!trimmed) usageErr(`--out list contains an empty path ('${val}')`);
          outPaths.push(trimmed);
        }
      }
    } else if (a === "--render") {
      renderPath = requireVal(args, i++, a, "PNG path");
    } else if (a === "--draw") {
      drawPath = requireVal(args, i++, a, "SVG path");
    } else if (a === "--size") {
      const raw = requireVal(args, i++, a, "positive pixel integer");
      const parsed = Number.parseInt(raw, 10);
      if (!Number.isFinite(parsed) || parsed <= 0 || parsed > 0xffffffff || String(parsed) !== raw.trim()) {
        usageErr(`invalid --size '${raw}': expected positive integer up to 4294967295`);
      }
      renderSize = parsed;
    } else if (a === "--view") {
      renderView = requireVal(args, i++, a, "value (quad|front|back|right|left|top|iso)");
      // Reject a typo here, before an earlier --out file is replaced and the render fails.
      const views = ["quad", "all", "front", "f", "back", "b", "right", "r", "left", "l", "top", "t", "iso", "hero"];
      if (!views.includes(renderView.toLowerCase())) {
        usageErr(`unknown --view '${renderView}' (expected quad|front|back|right|left|top|iso)`);
      }
    } else if (a === "--strict") {
      strict = true;
    } else if (a === "--no-strict") {
      strict = false;
    } else if (a === "--critique") {
      critique = true;
    } else if (a === "--raw-box") {
      includeRawBox = true;
    } else if (a === "--json") {
      asJson = true;
    } else if (a === "--scene") {
      exportScene = true;
    } else if (a === "--pivot") {
      pivot = requireVal(args, i++, a, "value (origin|center|base)").trim().toLowerCase();
      if (!["origin", "world", "center", "centre", "base", "bottom"].includes(pivot)) {
        usageErr(`unknown pivot '${pivot}' (expected origin, center, base)`);
      }
    } else if (a === "--smooth") {
      const raw = requireVal(args, i++, a, "angle in degrees (e.g. 35; 0 = flat)");
      smoothDeg = Number(raw);
      if (raw.trim() === "" || !Number.isFinite(smoothDeg) || smoothDeg < 0) {
        usageErr(`--smooth requires an angle in degrees (e.g. 35; 0 = flat), got '${raw}'`);
      }
    } else if (a.startsWith("-") && a !== "-") {
      usageErr(`unknown flag '${a}'. Run 'sculta --help'.`);
    } else if (inFile !== null) {
      usageErr(`unexpected extra input file '${a}' (only one script file is accepted)`);
    } else {
      inFile = a;
    }
  }

  if (inFile === "") usageErr("empty input path (use - for stdin)");
  if (cmd === "render" && !renderPath) {
    usageErr("'sculta render' requires '--out preview.png'");
  }
  if (cmd === "draw" && !drawPath) {
    usageErr("'sculta draw' requires '--out blueprint.svg'");
  }
  // The render path always gets PNG bytes and the draw path always gets SVG, whatever the file is called.
  const requireExt = (flag, p, ext) => {
    if (extname(p).toLowerCase() !== `.${ext}`) usageErr(`${flag} expects a .${ext} path (got '${p}')`);
  };
  if (renderPath) requireExt(cmd === "render" ? "--out" : "--render", renderPath, "png");
  if (drawPath) requireExt(cmd === "draw" ? "--out" : "--draw", drawPath, "svg");

  let session;
  try {
    const src = !inFile || inFile === "-" ? await readStdin() : await readFile(inFile, "utf-8");
    session = engine.createSession();
    if (unit !== null) {
      try {
        session.setUnit(unit);
      } catch (err) {
        usageErr(err instanceof Error ? err.message : String(err));
      }
    }
    // --pivot / --smooth set scene export defaults; `pivot(...)` / `smooth(...)` in the script override them.
    const exportDefaults = [];
    if (pivot !== null) exportDefaults.push(`pivot("${pivot}")`);
    if (smoothDeg !== null) exportDefaults.push(smoothDeg > 0 ? `smooth(${Math.min(smoothDeg, 180)})` : "flat()");
    if (exportDefaults.length > 0) session.eval(exportDefaults.join("\n") + "\n", { dialect: "pipe", strict });
    const obs = session.eval(src, { dialect, strict });

    // Ask the engine for its format-specific diagnostic before opening any file.
    // This preserves JSON errors and conversion hints (e.g. FBX via GLB).
    if (outPaths.length > 1) {
      const supported = new Set(["glb", "obj", "stl", "3mf", "step", "stp", "svg", "png", "blend"]);
      for (const path of outPaths) {
        const ext = extname(path).slice(1).toLowerCase();
        if (supported.has(ext)) continue;
        try {
          if (exportScene) session.exportSceneBytes(ext);
          else session.exportBytes(ext);
        } catch (err) {
          throw new Error(`${path}: ${err.message}`);
        }
      }
    }

    const partCount = Object.keys(obs.parts ?? {}).length;
    const instMatch = /\binsts=(\d+)/.exec(obs.text ?? "");
    const totalObjs = partCount + (instMatch ? Number.parseInt(instMatch[1], 10) : 0);
    const wroteAny = outPaths.length > 0 || Boolean(renderPath || drawPath);
    if (!exportScene && wroteAny && totalObjs > 1) {
      const note = `scene has ${totalObjs} objects, but exported/rendered only the last part because --scene was not set. Pass --scene to export/render all ${totalObjs} objects together.`;
      process.stderr.write(`NOTE: ${note}\n`);
      // A caller that reads only the JSON on stdout must see it too.
      if (asJson) (obs.warnings ??= []).push(note);
    }
    if (exportScene && wroteAny) {
      const helpers = session.syncStatus().consumed_helpers;
      if (Array.isArray(helpers) && helpers.length > 0) {
        process.stderr.write(
          `NOTE: --scene includes ${helpers.length} consumed helper part(s) [${helpers.join(", ")}]; prefix helpers with '_' or call del() to omit them from multi-part exports.\n`
        );
      }
    }

    if (renderPath) outPaths.push(renderPath);
    let pngBytes;
    for (const outPath of outPaths) {
      const ext = extname(outPath).replace(/^\./, "").toLowerCase();
      if (ext === "png") {
        pngBytes ??= exportScene
          ? session.exportScenePngBytes(renderSize, renderView)
          : session.exportBytes("png", { size: renderSize, view: renderView });
        await writeFile(outPath, pngBytes);
      } else {
        const format = ext === "blend" ? "glb" : ext;
        const bytes = exportScene ? session.exportSceneBytes(format) : session.exportBytes(format);
        if (ext === "blend") await writeBlendFromGlbBytes(bytes, outPath);
        else await writeFile(outPath, bytes);
      }
    }
    if (drawPath) {
      const svgData = exportScene ? session.exportSceneSvg() : session.exportBytes("svg");
      await writeFile(drawPath, svgData);
    }

    const lintRep = critique ? session.lint({ includeRawBox }) : null;
    if (isLintCmd) {
      if (asJson) {
        process.stdout.write(JSON.stringify({ ...lintRep, warnings: obs.warnings, boolean_approximate: obs.boolean_approximate }) + "\n");
      } else {
        process.stdout.write((lintRep.text ?? "") + "\n");
        for (const warning of obs.warnings ?? []) process.stderr.write(`WARN: ${warning}\n`);
      }
    } else if (asJson) {
      const payload = lintRep ? { ...obs, lint: lintRep } : obs;
      process.stdout.write(JSON.stringify(payload) + "\n");
    } else {
      process.stdout.write(obs.text + "\n");
      if (lintRep?.critique) process.stdout.write(lintRep.critique + "\n");
    }
    if (strict && !obs.ok) {
      process.exitCode = 3;
    }
  } catch (err) {
    if (err instanceof UsageError) throw err;
    const msg = err instanceof Error ? err.message : String(err);
    if (asJson) {
      process.stdout.write(JSON.stringify({ ok: false, error: msg }) + "\n");
    } else {
      process.stderr.write(`ERR: ${msg}\n`);
    }
    process.exitCode = session && strict && msg.includes("invariant violation on '") ? 3 : 1;
  } finally {
    session?.free();
  }
}

main().catch((err) => {
  process.stderr.write(`ERR: ${err instanceof Error ? err.message : String(err)}\n`);
  // Let Node finish closing the redirected streams, including on Windows.
  process.exitCode = err instanceof UsageError ? 2 : 1;
});
