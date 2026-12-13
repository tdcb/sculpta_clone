# `sculta-tex` — Opt-In Pure-Rust Procedural PBR & Geometry Map Baking Plugin

`sculta-tex` is an optional companion crate, CLI binary, and stdio MCP server for [Sculta](../../README.md) (following the same opt-in workspace pattern as [`sculta-print`](../sculta-print/) and [`sculta-cad`](../sculta-cad/)). It is **excluded from `workspace.default-members`**, so core `sculta`, `sculta-mcp`, and `sculta.wasm` incur **0 bytes** of binary overhead, **0 tokens** of core MCP schema overhead, and **0 new external crates**.

| Sci-Fi Crate (Panel Lines + Edge Wear) | Damascus Steel + Carbon Weave + Hex |
|---|---|
| ![Sci-Fi Crate](assets/01_scifi_crate.png) | ![Damascus Carbon Hub](assets/02_damascus_carbon.png) |

| Mossy Brick Pillar (Triplanar Bricks + Top Moss) | Oxidized Verdigris Bronze Gear (Cavity Patina) |
|---|---|
| ![Mossy Brick Pillar](assets/03_mossy_brick_pillar.png) | ![Verdigris Bronze Gear](assets/04_verdigris_bronze_gear.png) |

## Architecture

| Module | Capability |
|---|---|
| `tangent` | Pure-Rust MikkTSpace-style per-corner tangent generator (`TANGENT` `VEC4<f32>`, angle-weighted, seam-split, right-handed glTF 2.0 convention). |
| `baker` | UV-space geometry map baker rasterizing object-space `position`, smooth `normal`, `tangent`, BVH hemisphere-raytraced Ambient Occlusion (`ao`, including cross-part scene contact shadows), exact 3D feature-edge distance `edge_wear` & `cavity`, normalized `height_z`, plus multi-pass UV island margin dilation. |
| `noise` | Deterministic 3D object-space Perlin gradient, FBM, ridged multifractal, domain-warped FBM, 3D Worley/Voronoi cellular, anisotropic brushed grain, and micro-scratches (zero UV seams). |
| `materials` | 10 composable geometry-aware PBR smart material presets (`rusted_steel`, `painted_metal`, `brushed_steel`, `weathered_copper`, `anodized_aluminum`, `rally_paint`, `cast_iron`, `concrete`, `oak_wood`, `rubber_tire`) plus `generate_pbr_from_shader` synthesizing sRGB Albedo, packed glTF ORM (`R=AO, G=Roughness, B=Metallic`), and finite-difference tangent-space Normal maps. |
| `dsl` | **Tex-Pipe**: AST-compiled, zero-allocation-per-texel programmable 3D PBR material language (in Sculta-Pipe style) supporting custom liveries, stripes, carbon-fiber weaves, masonry bricks, hex knurling, panel seams, and geometry-driven masks. |
| `export_glb` | Self-contained multi-node glTF 2.0 `.glb` exporter (Y-up metres) with `POSITION`, `NORMAL`, `TEXCOORD_0`, `TANGENT`, `baseColorTexture`, shared ORM (`occlusionTexture` + `metallicRoughnessTexture`), and `normalTexture`. |
| `preview` | Zero-GPU Cook-Torrance GGX microfacet BRDF + studio hemisphere softbox IBL + tangent-space normal-mapped software preview renderer (`quad`, `iso`, `front`, `back`, `left`, `right`, `top`) with ACES filmic tonemapping. |

---

## Tex-Pipe Programmable PBR DSL

Tex-Pipe uses the same readable pipe syntax as Sculta-Pipe (`#` comments, scalar/color bindings, named material pipelines, multi-line `|` continuations, or unnamed single-pipeline scripts defaulting to `"default"`). Every operation evaluates in 3D object space and automatically feeds finite-difference tangent-space normal maps.

### Base Constructors
- `pbr(color=(r,g,b)|"#rrggbb", rough=<expr>, metal=<expr>, height=<expr>)`
- `preset("rusted_steel" | ..., color=, rust=, wear=, grime=, scratches=, scale=, seed=)`

### Pipeline Operations
- `layer(color=, rough=, metal=, height=, bump=, mask=<expr>)` (alias `coat(...)`) — blends only specified channels by `mask`; `bump` adds to micro-height.
- `bump(amount=<expr>, mask=<expr>)` — adds procedural micro-height directly to the normal map.
- `stripe(axis=x|y|z|bx|by|bz, pos=<expr>, width=<expr>, color=, rough=, metal=, bump=, soft=0.008, mask=<expr>)` — crisp 3D band (`bx`/`by`/`bz` use normalized `[0,1]` bbox coords; `x`/`y`/`z` use raw coords).
- `weave(scale=24, color_a=, color_b=, rough_a=0.22, rough_b=0.38, metal=0.12, bump=0.14, mask=1.0)` — 3D triplanar carbon-fiber twill weave.
- `checker(scale=8, color_a=, color_b=, rough=, metal=, bump=0.0, mask=1.0)` — 3D checkerboard pattern.
- `bricks(scale=6, mortar=0.08, color=, mortar_color=, rough=0.84, bump=0.18, mask=1.0)` — 3D triplanar running-bond bricks with recessed mortar joints.
- `hex(scale=12, gap=0.08, color=, gap_color=, rough=, metal=, bump=0.16, mask=1.0)` — 3D triplanar hex-panel / knurling pattern.
- `panel_lines(scale=3, width=0.02, depth=0.18, color=, mask=1.0)` — crisp recessed mechanical panel seams.

### Expressions, Variables & Noise
- **Variables**: `x`, `y`, `z`, `bx`, `by`, `bz` (`height_z`), `nx`, `ny`, `nz`, `ao`, `edge_wear` (`wear`), `cavity`, `u`, `v`.
- **Operators**: `+`, `-`, `*`, `/`, unary `-`, `<`, `<=`, `>`, `>=`, `==`, `!=`, `&&`/`and`, `||`/`or`, `!`/`not`, `(...)`.
- **Math**: `sin`, `cos`, `abs`, `sqrt`, `pow`, `min`, `max`, `clamp`, `lerp`/`mix`, `smoothstep`, `step`, `floor`, `fract`.
- **3D Noise**: `perlin(scale)`, `fbm(scale[, octaves])`, `ridged(scale[, octaves])`, `warped(scale[, warp])`, `worley(scale)`, `worley_edge(scale)`, `brushed(sx, sy, sz)`, `scratches(scale)`.

### Example Tex-Pipe Shader (`rally_livery.tex`)

```text
orange = "#c84b20"
cream  = "#f2ebdc"
black  = "#16171a"

body = pbr(color=orange, rough=0.26 + 0.06 * fbm(28, 2), metal=0.14)
  | stripe(axis=by, pos=0.62, width=0.09, color=cream, rough=0.24, mask=(nz > 0.25))
  | stripe(axis=by, pos=0.555, width=0.022, color=black, rough=0.30, mask=(nz > 0.25))
  | weave(scale=36, mask=(bx > 0.62) && (nz > 0.45) && (abs(by - 0.5) < 0.24))
  | layer(color="#aeb5be", rough=0.22, metal=0.95, bump=-0.12,
          mask=smoothstep(0.32, 0.52, edge_wear * (0.55 + 0.7 * ridged(14))))
  | layer(color="#2a241e", rough=0.90, metal=0.0, bump=0.04 * fbm(16),
          mask=smoothstep(0.28, 0.02, bz) * (0.45 + 0.55 * fbm(10)) * 0.78)
```

### Embedding Shaders Inside `.sculta` Files (`# @tex`)

Standard `.sculta` files can embed Tex-Pipe shaders as comment directives while remaining 100% valid for core `sculta`:

```text
flange = box(4, 2, 0.4) | bevel(vertical, 0.12, segs=2) | cut(cyl(0.5, 1.0))

# @tex flange = preset("brushed_steel", wear=0.45)
# @tex   | weave(scale=28, mask=step(0.55, abs(nz)))
# @tex   | hex(scale=18, bump=0.16, mask=step(abs(nz), 0.35))
```

---

## Build & Run

```bash
cargo build --release -p sculta-tex
```

### CLI Examples

```bash
# List all built-in procedural PBR presets
sculta-tex presets

# Bake a heavily rusted steel part with edge wear, GLB + individual PNG maps + GGX preview
sculta-tex bake flange.sculta --preset rusted_steel --rust 0.7 --wear 0.5 \
  --res 512 --out flange_rusted.glb --maps-dir ./flange_maps --preview flange_pbr.png

# Bake a multi-part scene with a custom Tex-Pipe livery shader file
sculta-tex bake car.glb --preset auto --shader rally_livery.tex \
  --res 512 --out car_livery.glb --preview car_livery_quad.png --view quad

# Bake with an inline Tex-Pipe shader
sculta-tex bake flange.sculta \
  --shader 'preset("brushed_steel") | hex(scale=16, bump=0.18, mask=step(0.5, nz))' \
  --res 512 --out flange_knurled.glb --preview flange_knurled.png
```

### Opt-In MCP Server (`sculta-tex --mcp`)

```json
{
  "mcpServers": {
    "sculta-tex": {
      "command": "/path/to/sculta-tex",
      "args": ["--mcp"]
    }
  }
}
```

Exposes 3 focused tools (`tex_bake` with `shader` support, `tex_presets` with `tex_pipe_syntax` discovery, and `tex_inspect`) and supports `--root DIR` / `SCULTA_MCP_ROOT` sandboxing.
