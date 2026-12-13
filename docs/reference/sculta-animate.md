# `sculta-animate` reference

`sculta-animate` is an opt-in workspace crate (excluded from `default-members`, with `0` external Cargo dependencies and `0` MCP schema tokens added to `sculta-mcp`) for rendering camera-path, turntable orbit, and hierarchical rigid-body keyframe animations using Sculta's zero-GPU software preview rasterizer.

## Building

```bash
cargo build --release -p sculta-animate
```

## Quick examples

```bash
# 1. Encode an MP4 directly via ffmpeg rgb24 pipe
sculta-animate render \
  --anim examples/anim-demo/keyframes.anim.json \
  --out walker.mp4 \
  examples/anim-demo/walker.sculta

# 2. Write a numbered PNG sequence for a frame subset (inclusive range)
sculta-animate render \
  --anim examples/anim-demo/orbit.anim.json \
  --frames-dir frames/ \
  --range 0..=23 \
  examples/anim-demo/walker.sculta

# 3. Stream tightly packed RGB24 bytes directly to stdout (e.g. into a custom ffmpeg filtergraph)
sculta-animate render \
  --anim examples/anim-demo/keyframes.anim.json \
  --raw-stdout \
  examples/anim-demo/walker.sculta \
  | ffmpeg -f rawvideo -pix_fmt rgb24 -s 1280x720 -r 24 -i pipe:0 out.mp4

# 4. Validate scene, manifest, cameras, and transforms without rendering
sculta-animate render \
  --anim examples/anim-demo/keyframes.anim.json \
  --dry-run --json \
  examples/anim-demo/walker.sculta
```

## CLI reference

```text
sculta-animate render --anim FILE [OUTPUT SINKS] [RENDER OPTIONS] [ENCODER OPTIONS] [SCENE OPTIONS] [file|-]
```

### Output sinks

Supply at least one of `--out`, `--frames-dir`, `--raw-stdout`, or `--dry-run`:

- `--out, -o <video.mp4>`: Pipe packed RGB24 frames to `ffmpeg` and write an H.264 `yuv420p` MP4. Requires even `width` and `height`. Encodes to a hidden temporary file in the destination directory and atomically renames it into place only after `ffmpeg` exits `0` with a non-empty file, so an existing MP4 is never destroyed on error.
- `--frames-dir <dir>`: Write `frame_000000.png` files using **absolute** 0-based frame indices (e.g. `--range 10..15` writes `frame_000010.png` through `frame_000014.png`).
- `--raw-stdout`: Stream tightly packed `width * height * 3` RGB24 bytes per frame to stdout and move the summary line to stderr. Cannot be combined with `--json`.
- `--dry-run`: Validate scene, manifest, cameras, and per-frame transforms without rendering (`rendered_frames: 0`, `planned_frames: N` in `--json`).

### Render & range options

- `--width <px>`, `--height <px>`: Override manifest dimensions (`1..=4096` per axis). Total internal rasterized pixels `(width * ssaa) * (height * ssaa)` must not exceed `33,177,600` (`7680 * 4320`), so `3840x2160` is supported at `ssaa=2`, while `4096x2160` requires `ssaa=1`.
- `--ssaa <1|2>`: Supersampling factor (`2` applies 2×2 box-filtered antialiasing).
- `--range <spec>`: Render a subset of frames (`START..END` half-open, `START..=END` inclusive, or single 0-based `FRAME`). Per-shot automatic depth ranges are computed over each overlapping shot's full span so ranged renders match full-render slices bit-for-bit; `shot_depth_ranges` and aggregate `depth_range` in JSON report only the shots overlapping the requested range.
- `--jobs, -j <N>`: Persistent worker thread count (`1..=64`). Defaults to `min(cpu_cores, memory_budget_workers)` targeting ~1 GiB total framebuffer, geometry working set, and in-flight frame RAM.

### Encoder options (require `--out`)

- `--codec <libx264|h264_videotoolbox>`: Video encoder (default `libx264`).
- `--crf <0..=51>`: `libx264` CRF quality (default `18`). Cannot be combined with `--bitrate` or `h264_videotoolbox`.
- `--preset <name>`: `libx264` preset (`ultrafast`, `superfast`, `veryfast`, `faster`, `fast`, `medium`, `slow`, `slower`, `veryslow`, `placebo`; default `medium`). Cannot be combined with `h264_videotoolbox`.
- `--bitrate <rate>`: Target video bitrate such as `12M` or `8000k` (normalized to canonical bits/s in `1k..=10G`; default `12M` for `h264_videotoolbox`). Cannot be combined with `--crf`.
- `--ffmpeg <path>`: Path to `ffmpeg` executable (overrides `FFMPEG_BIN` environment variable and `PATH`).

### Scene evaluation options

- `--dialect, -d <pipe|compact>`, `--unit, -u <unit>`, `--strict` / `--no-strict`, `--no-fs`, `--allow-import-dir` / `--fs-root <dir>`, `--smooth <deg>`, `--json`.
- `--pivot <origin|center|base>`: Default rest-pose pivot used for tracks that omit both an explicit `pivot` in JSON and an in-script `| pivot(...)`.
- Exit codes match `sculta`: `0` success, `1` script/manifest/I/O/encoder error, `2` invalid CLI usage or flag conflict, `3` strict manifold/invariant check failed (writes zero outputs).

## Manifest schema (`*.anim.json`)

All top-level and nested objects reject unknown fields (`deny_unknown_fields`).

| Field | Type | Default / Constraint | Description |
| --- | --- | --- | --- |
| `fps` | `f64` | Required (`> 0`, finite) | Frame rate passed to `ffmpeg` (`-r`). |
| `frames` | `u32` | Required (`1..=100000`) | Total frame count (`0..frames`). |
| `width`, `height` | `usize` | Required (`1..=4096`) | Output frame dimensions (even required for `--out *.mp4`; internal `(w*ssaa)*(h*ssaa) <= 33,177,600`). |
| `ssaa` | `usize` | `1` (`1` or `2`) | Supersampling factor. |
| `lighting` | object | `mode: "world"` | `mode`: `"world"` (fixed Z-up key/fill pointing toward lights, one-sided diffuse on both flat and smooth faces) or `"camera"`. Optional `key_dir`, `fill_dir`. |
| `background` | object | `[246,248,252]` → `[234,237,244]` | Vertical studio gradient `top` and `bottom` RGB (`0..=255`). |
| `depth_range` | `[f64; 2]` | Auto per-shot | Optional explicit eye-space `[near, far]` (`0 < near < far`). Clips geometry at **both** `near` and `far` planes. When omitted, the timeline is split at camera `hold` cuts and each shot locks a tight frustum-bounded `(near, far)` window (the global min/max across shots is reported in `depth_range` alongside per-shot `shot_depth_ranges`). |
| `camera` | object | Required | Supply either `keyframes` or `orbit` (not both), plus `projection`: `"perspective"` (default, uses `fov_y_degrees`) or `"orthographic"` (uses `ortho_height`). |
| `tracks` | map | `{}` | Map of scene part name (or virtual `empty: true` pivot node) to `NodeTrack`. |

### Camera modes

- **`keyframes`**: Strictly increasing `frame >= 0`, `eye`, `target`, optional `up` (`[0,0,1]`), optional `fov_y_degrees` / `ortho_height` (required on keyframe 0), optional `ease` (`linear`, `hold`/`step`, `smooth`/`auto`, `ease_in`, `ease_out`, `ease_in_out`).
  - `path`: `"linear"` (default; uses Fritsch-Carlson monotone cubic Hermite PCHIP for `smooth`) or `"catmull_rom"` (centripetal Catmull-Rom for `linear`/eased segments, and time-parameterized Barry-Goldman Catmull-Rom for `smooth` so interior waypoints preserve C1 temporal velocity continuity even across unequal frame intervals).
  - Hard cuts (`ease: "hold"`) break spline continuity, partition automatic shot `depth_range`, and isolate sparse lens interpolation so a later shot's lens key never interpolates backward across a cut.
- **`orbit`**: Turntable shorthand around `center` (optional `center_end`), `radius` (`radius_end`), `azimuth_start_deg` (`0°` at `-Y` looking toward `+Y`, advancing counter-clockwise toward `+X`), `azimuth_end_deg`, `elevation_deg` (`elevation_end_deg`, within `(-89.9, 89.9)`), `up`, `ease` (`hold` is rejected), and `loop_seamless` (divides frame progress by `frames` instead of `frames - 1`; pair with matching periodic start/end parameters such as `0°..360°` and `ease: "linear"` for a true seamless loop).

### Rigid-body tracks & hierarchy

- Transforms are **rest-relative** around each node's world pivot `P`: `M_i(f) = M_parent(f) * T(P) * L_i(f) * T(-P)`.
- Pivot precedence: track `pivot` in JSON → part `| pivot(...)` in `.sculta` → CLI `--pivot` (`origin` default). Virtual `empty: true` nodes must specify `pivot`.
- `parent` may reference another track or an unanimated scene part (treated as an identity parent). Cycles are rejected.
- `rotation_mode`: `"slerp"` (default, shortest-arc quaternion) or `"euler"` (component-wise XYZ degrees, allowing multi-turn spins like `0 -> 720`).
- `rotate_quat` uses **`[x, y, z, w]`** component order and is normalized automatically (overflow-safe).
- `scale` components must be finite and non-zero (`|s_i| > 1e-9`) at keyframes and across every continuous interval (sign-crossing interpolations are rejected — use `ease: "hold"` for a reflection cut; valid negative reflections flip winding to preserve outward normals). Composed transforms are checked with a scale-invariant conditioning test (`|det| / (||c0||·||c1||·||c2||) > 1e-6`).
- Channels (`translate`, `rotate_deg`/`rotate_quat`, `scale`, `visible`) are **sparse**: omitted channels interpolate independently between keyframes that specify them. `visible` uses hold semantics and inherits down the hierarchy (`parent_visible && local_visible`).
- Scene instances (`instance` / `place`) render at their authored world poses with their own per-instance smoothing and material settings; animated tracks currently target named parts and virtual pivots.
