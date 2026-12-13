# sculta-rig

Opt-in headless CPU renderer for rigged glTF/GLB scenes. Not a default member: `cargo build` does not build it; use `-p sculta-rig`.

Every command is safe to call from scripts and agents: exit 0 on success, 1 on failure (one line on stderr), 2 on bad usage. A panic is reported as one `internal error` line with exit 1, a run longer than `SCULTA_RIG_TIMEOUT` seconds (default 600, `0` = off) stops with exit 1, and the heap is capped at `SCULTA_RIG_MAX_MEM_MB` (default 4096, `0` = off), so absurd sizes fail at once instead of exhausting memory. The crate holds no locks.

Reads a `.glb` in its stored rest pose (node TRS or matrix, skins via joint world matrix x inverse bind matrix, morph-target default weights), picks nodes by name, and rasterizes an orthographic view with 4x4 supersampling, a Blackman-Harris pixel filter, two sun lights plus ambient (Lambert), ACES tone map and sRGB. Honours `baseColorFactor`, `baseColorTexture` (embedded PNG), `COLOR_0`, emissive, `alphaMode` (OPAQUE/MASK/BLEND) and `doubleSided` back-face culling. Optionally writes a second PNG whose alpha is the coverage of one node where it is the nearest visible surface (all other shown nodes act as holdout). Rejects sparse accessors, Draco and meshopt.

```bash
cargo build --release -p sculta-rig
sculta-rig render model.glb --show body,head,eyes --mask hat --out view.png --mask-out hat_mask.png \
  --size 600x720 --ortho 1.9 --cam-height 0.75 --yaw -35 [--dist 6]
```

- `--show a,b,c`: node names to draw (a Blender-style `.001` suffix is ignored when matching). Everything else is hidden.
- `--mask n`: node drawn and also written to the mask PNG's alpha (`none` or omitted: no mask pass).
- `--ortho s`: span of the larger image side in world units; `--cam-height h`: camera height (glTF +Y), looking horizontally at the vertical axis; `--yaw deg`: orbit around Y, 0 looks along -Z from +Z, negative moves the camera toward -X.
- Exit 2 on bad arguments; exit 1 with `<out>: render failed: <reason>` on bad input.

## Clips and posed meshes

```bash
sculta-rig clips model.glb [--json]                       # one line per clip: name, duration, channel count
sculta-rig render model.glb --show ... --clip wave --time 1.13 --out pose.png
sculta-rig pose model.glb --clip wave --time 1.13 --mesh body,arms [--weight -1 --keys slim,chubby] [--out v.json]
```

Every animation channel is sampled at `--time` (LINEAR, STEP, CUBICSPLINE; quaternions by slerp; morph-weight channels; times outside a clip clamp to its ends), the node hierarchy is posed, then meshes are morphed and skinned (weights normalised per vertex). Against Blender's glTF importer the posed vertices agree to 2e-6 units.

## QA checks (`sculta-rig check <name> <glb> ...`)

Geometric checks of a posed rig, generic over node names and sets (all passed as flags; nothing is hard-coded). Work is done in glTF space (Y up, +Z front). One line per result, `--json` for a single JSON document, exit 0 ok / 1 failed / 2 bad arguments. `sculta-rig check` without a name prints every option.

| check | what it measures |
|---|---|
| `clash` | deepest sink of limb vertices into body/target meshes over each clip (ray-parity inside test), per part and time |
| `poke` | skin vertices seen through a garment (first hit along view rays) and limbs a sleeve wraps, per clip and time |
| `sink` | limb vertices inside a garment (axis rays) per clip and time |
| `gap` | stand-off of a garment from the body per height band in one pose |
| `item-clip` | an item's layer against body points through clips and slim/chubby weights (own-patch test) |
| `item-gap` | gap between an item's inside and the body per azimuth sector (area-weighted samples, numpy `default_rng(1)` stream) |
| `item-inside` | body vertices inside a closed item's volume through clips |
| `mesh` | welded topology: non-manifold, open, loose, degenerate, flipped edges and self-intersections per mesh; `--baseline` exits 1 when one got worse |

`--morphs <clip>|first` poses every clip with that clip's morph weights, for numbers that must equal a Blender script that only switches the armature's action (Blender's importer leaves the first action on all shape keys).

## Clip baking and diff

```bash
sculta-rig clips bake --rig rig.json --recipes recipes.json --into static.glb --out animated.glb [--only idle,wave] [--sidecar clips.json] [--meshedit meshedit.json]
sculta-rig clips solve rig.json solve.json  # frame-0 arm IK seed from {ik, hold, clip}
sculta-rig diff a.glb b.glb            # per mesh: vertex counts, POSITION, morph deltas by target name, morph normals (<= 1 degree)
sculta-rig diff a.glb b.glb --anim [--only idle]   # per clip: channel set, duration, TRS and morph weights sampled every 1/30 s
sculta-rig diff a.json b.json          # numbers within 1e-6
sculta-rig diff cand.glb gold.glb --match [--only a,b] [--skip-joints hat]   # nearest-vertex parity for writers that order vertices differently
```

`clips bake` adds one glTF animation per recipe clip to a static GLB, with the semantics of Blender's glTF exporter in NLA-tracks mode with forced sampling: a channel that never changes is two keys (first and last frame, STEP for translation/rotation/scale, LINEAR for weights), any other is sampled at every frame with LINEAR; Euler XYZ degrees are composed with the bone's rest rotation into quaternions on one hemisphere. The crate knows no character: the rig (bones in armature space, palms, spring constants) and the recipes (expression trees per bone channel and morph target, IK holds, owner meshes) are JSON; see `src/clips/mod.rs`, `expr.rs` (the expression language), `rig.rs` and `ik.rs`. `diff` exits 0 and prints `same`, or exits 1 with one line per mesh or clip outside tolerance.

Sitting and the wizard hat need no code of their own, only recipes: a seated clip is the standing clips' channels plus the sit pose's (root drop, trunk squash, seat and sleeve scales, folded legs; the host computes the model-derived numbers and the seated arm and passes them in rig.json), the baker blends the seated shoulder (`shoulders.sit_rest`/`sit_raise`: an arm turned that far from its seated rest swaps `sit_shoulder` for the raised target), `hold_outside` pins bones to frame 0 outside a window (the leaves under a hat), `sit_bounds` measures a clip's first frame through the skin for the sidecar, and the expression language grew `pow`, `clip`, `min`, `sin`, `cos`, `between`, `where` and `minjerk` (the sparks' bursts, swirls and the hat's flight are expression trees).

`--meshedit` runs the arms' shoulder fixes (`src/meshedit.rs`, recipes `mesh_edits`): Taubin-smooth the skin in the sitting pose and in the raised pose, fill the junction of a raised arm with the body (signed distance to the posed body, a soft blend with a tube fitted to the upper arm), store each correction un-skinned in its morph target (positions, and the exporter's normals with the raised arms' normals leaned to the body's). It reads what a GLB cannot carry (Blender's polygons and edges, vertex groups, the model's scale, the step constants) from the host's dump; the GLB's split vertices are matched to Blender's by position.

`mesh_edits.crumbs` (`src/crumbs.rs`) lays crumbs that fell onto a lap flat on the posed body and drops them onto its surface, on the GLB's own meshes, skins and the baked clip; it runs only when the output holds the named clip.

Held props (`src/clips/held.rs`) are clip-level `props: [{kind, ...}]` that put a prop bone from the hands, head and root each frame (`rig.json` `prop_rig` names them): `meal` (a bowl in one palm, a spoon or chopsticks in the other, its tip dropping a bite), `capsule` (held, or tossed on a parabola to the mouth), `snack` (a disc pinched at the rim, with the crumbs that fall from the bite) and `share` (a disc and its two halves). A prop that is hidden holds its last shown place. Their beats, the toss peak and the crumbs' settle time (`after_settled` seats the crumbs a beat after it) go to the sidecar. `splice {clip, at, shift}` continues a clip with another's keys, `shift` s earlier. A solve's hold may be `[t, hold, after, mirror]`: `mirror` solves the arm against the trunk flipped across the body's midline. Morph weights are clipped to 0..1 (the shape-key slider range the exporter keeps).

## Static base from numbers (`sculta-rig base`)

```bash
sculta-rig base --json base.json --out base.glb [--no-decimate] [--rig rig.json] [--mesh-data mesh.json]
```

`src/base/` builds the character's static GLB from one JSON document (the host dumps the SDF shape, the leaf and arm parameters, the weight tables' constants, the bone heads, the materials and the decimation ratios; the crate holds no character): the model frame (scale from the seated top, centred over the body, the leaves and the face front, on the floor), the armless underlay body with its crease shade and cube-projected UVs, the arms (meshed with the finger-pose and the sitting-shoulder fields, moved onto the mitten basis and the tight shoulder, shaded on the basis) with all eight morph targets and the exporter's morph normals, the leaves with their `wilt` target, the armature (bone matrices in Blender's armature space, joints depth first with children by name, nodes children first, inverse-bind matrices of the Y-up world matrices) and the skin weights (trunk table, arm tables, shoulder follow, smoothing, top four influences). `scene.rs` writes the multi-node scene the way Blender's glTF exporter does: loop splits keyed on (vertex, UV), dense morph targets with `targetNames`, default weights 0, byte-quantised crease shade as COLOR_0. Decimation is meshopt's error-driven collapse with the survivors moved to the points that best fit the surface (`simplify_with_update`), as Blender's Decimate modifier places them, lightly regularized on the body and the arms (alone, the collapse leaves slivers that poke out at the seated armpit): each moved vertex takes its normal, crease shade, UV basis and the `fingers`, `sit_shoulder` and `wilt` targets from the full mesh under it (barycentric on the nearest triangle), the arms are decimated as drawn (on the mitten basis) and weighted on their decimated mesh, the body's weights are smoothed on the plain collapse and carried over by the triangle under each vertex (on the evened-out body they would spread wider and lift her seated lap), and the run prints triangle counts and the Hausdorff distance to the full mesh; `--rig` writes the bones as a `clips` rig document.

Cloth (`src/base/sweater.rs`, document key `sweater`): a tee and two sleeves meshed from the sweater fields (body, sleeve, collar, hem and cuff fields over the body and arm shapes) by surface nets, snapped to the field, hidden faces culled, ambient-occlusion shaded into COLOR_0, with knit UVs (a wrap fix at the seam) in TEXCOORD_0 and stripe or band-column UVs in TEXCOORD_1. Each piece has two material slots (stripes plus grain, ribbed bands) and writes one glTF primitive per used slot; each slot is decimated on its own (the same placing collapse, borders free, short-diagonal triangulation; a moved vertex takes its knit UV, unwrapped across the seam, its stripe UV, shade and normal from its own piece under it). Weights come from the nearest body or arm triangle (barycentric), with the shoulder follow and the top four; the `slim` and `chubby` targets follow the body's. The grain's height field is data in the document; the rib map and stripe texture are drawn in Rust. Props (`src/base/props.rs`, key `props`) are built upright round their bones, hidden by a shrunk basis and shown by a `show` target.

`--mesh-data` writes the body and arms before glTF corner splitting. The host can use their polygons, edges, weights and morph coordinates for fitting and shoulder corrections. An item with its own bones can supply their pivots for the base document via `sculta-rig item --fit fit.json --item slot/id --layout layout.json`.

`diff --match` compares two GLBs that order and split vertices differently: each candidate vertex is matched to the golden vertex within 1 cm (distance + 1e-2 UV + 1e-5 normal + 1e-3 dominant-bone mismatch) and POSITION (2e-5), NORMAL (1e-3), TEXCOORD_0 (1e-5), TEXCOORD_1 (1e-5), COLOR_0 (one 8-bit step), weights by bone name (1e-6), morph deltas (2e-5), morph normals, materials and triangle counts are compared, plus joint names and inverse-bind matrices (1e-6).

## Face meshes

```bash
sculta-rig face --face face.json --base base.glb --out face.glb [--with-base]
sculta-rig face --face face.json --data face-data.json
```

`src/face/` builds the face's meshes, one GLB node each, on the base's skeleton: eye whites (a Blender-ordered UV-sphere dome), pupils and glints laid on the sphere they turn on, freckles, the mouth (mouth, tongue and teeth as polar patches ray-cast onto the body, with its shape-key targets), the closed-eye arcs (ribbons with given normals), blush, bags and sweat (painted sticker textures), and the tired eyelids (skin and lash, per-corner box UVs, four closure stages). The body is the signed-distance field of `sdf.rs` meshed by surface nets; the model's scale comes from the seated top and its offset from the bounds of body and face parts. Weight targets (`slim`, `chubby`) are the `face_shift` of each part by its kind (`morph.rs`), and the pupils' and glints' are lifted by the plane test that keeps a turned pupil clear of the white (`clear_turned`). Every constant (face layout, mouth shapes, lids, eyelids, colours, node names) is in `face.json`, which can also carry tripwires (expected values from the host's reference) for a host's parity tests.

`--with-base` appends the face meshes to the base scene using its existing skin. `--data` exports the face's model frame, eye and cheek frames, eye surface and mouth coordinates for the host's armature and fit inputs. It also works before a base GLB exists.

## Props

`src/base/props.rs` builds the held props (a lathed glass and its liquid, a bowl with food, a spoon, chopsticks, a bitten-off piece, a snack disc with bite cuts, crumbs, a capsule, and a two-piece disc that splits, with a bite on one half) from the `props` section of the base document, as extra scene parts with their materials. Each part is rigid-weighted to its prop bone, placed where the hand grips it (`at`, from the palm and mid points), and carries the weight targets in order `slim`, `chubby`, `show`, then any bite targets. A part that is hidden at rest is shrunk to a thousandth about its centre; `show` is its full size, `slim` and `chubby` add the palm's weight-prewarp shift, and a bite target is the bitten shape's offset from the full one.

`src/base/prim.rs` holds the generic machinery: a polygon soup with per-face flat/smooth flags and material slots, the host's primitive layouts (UV sphere, cube, cone, lathe, in the host's vertex order), Euler/translate/scale, and corner normals that keep flat faces flat and smooth across shared manifold edges by angle-weighted face normals. Outlines are slabbed into front and back caps from triangulations stored as data in the document (`props.caps`), because the host's beauty triangulation of concave outlines is not reproducible; the profiles, rings and cuts the document also carries (`props.tripwires`) are recomputed and the build refuses to run when they differ.

Known float limits: the normals of hidden (shrunk) meshes are decided by single-precision rounding of coordinates a thousand times smaller than the host's, so they match to a few degrees at worst rather than 1e-3; the exporter's float-coincidence merging of corners on the bitten half leaves a few more vertices than the host (same triangles, same positions).
