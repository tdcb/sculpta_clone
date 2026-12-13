# sculta-fem

A basic linear static FEM workbench for Sculta (feature-aligned hex mesh, incompatible-mode elements, matrix-free PCG). It is modelled on the FreeCAD FEM workbench and the SOLIDWORKS Simulation static study, and is described in [`contribute/sculta-fem.md`](../../contribute/sculta-fem.md).

A study runs in four steps:
1. Pick a material.
2. Fix faces.
3. Apply force, pressure or gravity on faces, addressed with Sculta selectors.
4. Solve.

The results are displacement, von Mises stress, factor of safety and a reaction-force balance, plus fringe-plot PNG, coloured GLB and ParaView VTK output.

## Build

The crate is opt-in, so a plain `cargo build` at the workspace root skips it:

```bash
cargo build --release -p sculta-fem          # -> target/release/sculta-fem
cargo build --release -p sculta-cli          # optional: `sculta` for modelling / previews
```

## Run

```bash
# PLA wall bracket: wall face fixed, 50 N down on the arm tip
./target/release/sculta-fem run crates/sculta-fem/examples/bracket.sculta \
  --material pla --fix min_x --force max_x:0,0,-50 --res 64 \
  --render vm.png --vtk bracket.vtk

# Factor-of-safety plot, coloured GLB, JSON summary
./target/release/sculta-fem run crates/sculta-fem/examples/bracket.sculta \
  --material pla --fix min_x --force max_x:0,0,-50 --plot fos --render fos.png --glb fos.glb --json

# Mesh input (assumed mm unless --unit), pressure + self-weight
./target/release/sculta-fem run part.stl --material aluminum --fix min_x --pressure max_z:0.2MPa --gravity

./target/release/sculta-fem materials
./target/release/sculta-fem --help
```

**Selectors.** These are Sculta's face selectors:
- Normal direction: `top`, `bottom`, `left`, `right`, `front`, `back`, `sides`.
- Extreme planes: `max_z`, `min_x`, and so on.
- Coordinates in model units: `x<0.01`, `z>40`.
- Tags: `tag:<name>`.

`top` means *every* face whose normal points up, including facets inside holes. Use `max_z` or a tag to pick one face exactly.

**Units.** A `.sculta` script takes its unit from `units("mm")`. The default is metres. Forces are in N (`kN` suffix allowed) and pressures in Pa (`kPa`, `MPa`, `bar` and `psi` allowed).

**Exit codes.**
- `0`: pass (FOS ≥ 1 and converged).
- `1`: runtime or model error, e.g. an unstable model or a selector that matched nothing.
- `2`: usage error.
- `3`: FOS < 1 or the solver did not converge.

## Check

```bash
cargo test --release -p sculta-fem           # unit tests + analytical verification suite
```

What to look for in a result:
- `balance:` the reaction force cancels the applied force (`err` around 1e-8 or below).
- `solve: ... converged`.
- `vol_ratio` close to 1.000. Axis-aligned faces are meshed exactly; a ratio below about 0.95 means thin or curved features are under-resolved, so raise `--res`.
- Mesh convergence: rerun with a higher `--res` (e.g. 48 → 64 → 96). Displacement and the bulk stress field should settle; on the example bracket, displacement changes under 1% from 64 to 96. A peak that keeps climbing is either a sharp re-entrant corner (a real singularity, so add a fillet or read the stress nearby) or a curved surface that needs more resolution.
- Open `vm.png`. Open `bracket.vtk` in ParaView: colour by `von_mises_MPa`, or apply *Warp By Vector* on `displacement_m`.
