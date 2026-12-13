# `sculta-fem`: Basic FEM Workbench (Linear Static)

- **Status:** v0.1 implemented (`crates/sculta-fem`)
- **Target:** Opt-in workspace crate, excluded from `default-members` (like `sculta-print`)
- **Core Impact:** `0 bytes` on core `sculta` / `sculta.wasm`, `0 tokens` on core `sculta-mcp`
- **Dependencies:** `sculta-core`, `sculta-lang`, `serde`, `serde_json`, `thiserror` (no new crates)

---

## 1. Reference Workflows

Both reference tools use the same linear static workflow. `sculta-fem` follows it one-to-one, swapping the GUI picks for Sculta's semantic face selectors.

| Step | FreeCAD FEM workbench | SOLIDWORKS Simulation (Static study) | `sculta-fem run` |
|---|---|---|---|
| Container | Analysis container + CalculiX solver object | New Study → Static | one `run` invocation (`StaticStudy`) |
| Material | Solid material (material card) | Apply Material (library) | `--material <id>` or `--E --nu --density --yield` |
| Supports | Fixed boundary condition, Displacement BC | Fixtures → Fixed Geometry, Roller/Slider | `--fix <sel>` / `--fix <sel>:z` (per-axis roller) |
| Loads | Force load [N] on faces, Pressure load, Gravity | External Loads → Force, Pressure, Gravity | `--force <sel>:fx,fy,fz`, `--pressure <sel>:p`, `--gravity` |
| Mesh | Gmsh / Netgen tetrahedra (C3D10) | Standard / curvature-based tets | Feature-aligned rectilinear hex8 with incompatible modes (C3D8I-equivalent), `--res` |
| Solve | CalculiX `ccx` (external binary) | FFEPlus / Direct sparse | Built-in matrix-free Jacobi-PCG (multi-threaded) |
| Results | von Mises, displacement, principal stresses; reactions in `.dat` | von Mises, Displacement, Factor of Safety plots | von Mises / displacement / FOS fringe plots, reaction balance, ParaView VTK |
| Stability check | Solver errors on singular matrix | "Model is unstable" | Per-body rigid-body check before solving |

Sources: [FreeCAD FEM Workbench](https://wiki.freecad.org/FEM_Workbench), [FEM ConstraintForce](https://wiki.freecad.org/FEM_ConstraintForce/en), [FEM ConstraintPressure](https://wiki.freecad.org/FEM_ConstraintPressure/en), [FEM CalculiX](https://wiki.freecad.org/FEM_CalculiX), [SOLIDWORKS Factor of Safety check](https://help.solidworks.com/2017/English/SolidWorks/cworks/t_Performing_Factor_of_Safety_Check.htm), [SOLIDWORKS Viewing the Results](https://help.solidworks.com/2018/English/SolidWorks/cosmosxpresshelp/c_Viewing_the_Results.htm).

---

## 2. Design

- **`voxel.rs`:** Builds a rectilinear grid per axis. Grid planes go on the bounding box and on every axis-aligned planar face of the part, and each interval between them is split into near-cubic cells of about `longest / --res`. Axis-aligned faces (plates, arm tops, steps, pockets) are therefore captured exactly. Each cell stores the fraction of its volume inside the solid (4×4×4 sub-samples, signed +X ray winding so overlapping parts union). Cells at least 10% full become elements with stiffness and mass scaled by that fraction, a light form of the finite cell method. Only curved or inclined faces fall between grid planes. The mesh is always valid, with no inverted elements and no mesher failures.
- **`element.rs`:** 8-node hex with Wilson–Taylor incompatible modes, statically condensed. There are only a few distinct brick sizes, typically 3–4, so each shape shares one 24×24 `Ke`. The bubble modes remove shear locking: the cantilever test is within 4% of Timoshenko with only 4 elements through the depth, where plain linear hexes or tets are 20–40% too stiff.
- **`solver.rs`:** Matrix-free `K·x` computed element by element, Jacobi-preconditioned CG, with fixed dofs projected out. Above 4k elements the matrix-vector product is split across threads.
- **`study.rs`:** Face selectors are resolved on the *original* surface. Boundary voxel nodes take the nearest selected face within one element size. Loads are spread by face area, then to nodes using consistent bilinear quad weights. Reactions come from `K·u − f` at fixed dofs and are reported against the applied load as an equilibrium check.
- **`post.rs`:** Node-averaged fields are trilinearly sampled onto an adaptively refined copy of the original surface. Plots use 12 bands for von Mises and displacement, and FOS bands at <1, 1.5, 2 and 3. The deformation scale is automatic (5% of the part diagonal), as in SOLIDWORKS. Results render through `sculta_core::render`, and export as a coloured `.glb` and a legacy `.vtk` hex mesh with displacement, von Mises and the stress tensor.

## 3. Verification (`crates/sculta-fem/tests/validation.rs`)

| Case | Reference | Tolerance |
|---|---|---|
| Axial bar, 10 kN | δ = FL/EA, σ = F/A mid-span | 2% / 1% |
| Cantilever 1 m × 0.1 m, 1 kN tip | Timoshenko δ, bending σ at mid-span | 4% / 3% |
| Plate in uniaxial compression (symmetry rollers) | u = pt/E, σ_vm = p | 1e-6 |
| Self-weight | ΣR = m·g | 1e-6 |
| Unrestrained body | must be rejected as unstable | — |
| Cantilever at resolutions where depth ≠ whole cells (33, 37, 45, 52) | Timoshenko | < 1% (measured 0.6–0.8%) |
| Arm on a block, offset off-grid, res 40/55/70 | smooth convergence | spread < 2% (measured 0.8%) |
| `.sculta` script in mm, PLA cantilever | PL³/3EI | 5% |

**Mesh convergence on `crates/sculta-fem/examples/bracket.sculta`** (PLA, 50 N tip load):

| `--res` | elements | max \|u\| [mm] | peak von Mises [MPa] | time |
|---|---|---|---|---|
| 32 | 1,752 | 1.828 | 6.5 | 0.1 s |
| 48 | 5,685 | 1.843 | 8.4 | 0.3 s |
| 64 | 14,614 | 1.851 | 9.7 | 1.0 s |
| 96 | 45,813 | 1.859 | 11.3 | 5.1 s |
| 128 | 112,546 | 1.866 | 12.8 | 27 s |

Displacement converges within 2%. The von Mises peak keeps rising because it sits on the sharp arm-to-plate corner, a true stress singularity: any FEA tool, FreeCAD and SOLIDWORKS included, shows the same growth there. Beam theory gives 10.4 MPa nominal root stress. Judge parts by the stress a little away from sharp corners, or add a fillet.

## 4. Limits (v0.1) and Next Steps

- **Curved and inclined faces** are stair-stepped, with stiffness corrected by volume fraction. Stress *on* those faces (hole walls, fillets) is approximate: raise `--res` and watch the trend, as you would in any mesh-convergence study.
- **Sharp re-entrant corners** are singular. Their peak never converges, as in every FEA tool.
- **Speed:** Jacobi-PCG iteration counts grow with resolution (roughly 1,800 iterations and 27 s at 110k elements). A multigrid preconditioner on the structured grid is the obvious next speed-up.
- Linear, small-strain, isotropic, one material per study. No contact, bolts, shells or beams.
- **Next:**
  1. Geometric-multigrid preconditioner, plus boundary-conforming snapping or tet10 for curved-surface stress.
  2. Principal and Tresca stress plots.
  3. Remote load / moment (FreeCAD rigid body constraint).
  4. Modal (frequency) study via Lanczos on the same `Ke`.
  5. Steady-state thermal.
  6. An opt-in `sculta-fem --mcp` with `fem_run` / `fem_materials`.
  7. A `sculta-print` bridge that derates printed-polymer yield strength by layer orientation.
