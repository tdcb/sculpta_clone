//! sculta-fem CLI: run a linear static study on a Sculta part.

use sculta_core::math::Vec3;
use sculta_core::Unit;
use sculta_fem::{
    get_material, list_materials, load_input, parse_fixture, parse_force, parse_pressure,
    plot_mesh, split_selector, vtk_string, FemError, FemMaterial, FemSummary, Load, PartChoice,
    PlotField, PlotInfo, StaticStudy, STANDARD_GRAVITY,
};
use serde::Serialize;
use std::process;

const HELP: &str = "sculta-fem — basic linear-static FEM workbench for Sculta

USAGE:
  sculta-fem run <part.sculta|.stl|.obj|.glb> [OPTIONS]
  sculta-fem materials [--json]
  sculta-fem --version | --help

STUDY (FreeCAD FEM / SOLIDWORKS Static study equivalents):
  --material <id>          Material (default steel_s235); see `sculta-fem materials`
  --E <GPa> --nu <v> --density <kg/m3> --yield <MPa>
                           Override / define custom material constants
  --fix <sel>[:axes]       Fixed geometry on faces (repeatable); `bottom:z` = roller in z
  --force <sel>:<fx,fy,fz>[N|kN]
                           Total force spread over the faces by area (repeatable)
  --pressure <sel>:<p>[Pa|kPa|MPa|bar|psi]
                           Normal pressure, positive pushes into the face (repeatable)
  --gravity                Self-weight, 9.80665 m/s^2 along -Z
  Selectors: top bottom left right front back sides max_z min_x ... tag:<name> x<0.1 z>2 (model units)

MESH / SOLVER:
  --res <n>                Elements along the longest axis (default 48)
  --unit <m|mm|cm|in|...>  Model unit (default: from units() in .sculta, else mm for mesh files)
  --part <name> | --all-parts
  --tol <f64> --max-iter <n>

RESULTS:
  --plot <vm|disp|fos>     Field for --render / --glb (default vm)
  --render <out.png>       4-view fringe plot (Front/Right/Top/Iso)
  --size <px>              Render size (default 768)
  --deform <auto|0|scale>  Deformation scale for plots (default auto)
  --glb <out.glb>          Coloured result surface
  --vtk <out.vtk>          Full hex mesh + fields for ParaView
  --json                   Machine-readable summary

EXIT: 0 pass (FOS>=1, converged), 1 runtime error, 2 usage error, 3 FOS<1 or not converged";

struct Usage(String);

fn usage<T>(msg: impl Into<String>) -> Result<T, Usage> {
    Err(Usage(msg.into()))
}

#[derive(Serialize)]
struct JsonOut<'a> {
    input: &'a str,
    #[serde(flatten)]
    summary: &'a FemSummary,
    #[serde(skip_serializing_if = "Option::is_none")]
    plot: Option<&'a PlotInfo>,
    outputs: Vec<String>,
}

fn main() {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let code = match args.first().map(String::as_str) {
        None | Some("-h" | "--help" | "help") => {
            println!("{HELP}");
            0
        }
        Some("-V" | "--version") => {
            println!("sculta-fem {}", env!("CARGO_PKG_VERSION"));
            0
        }
        Some("materials") => {
            materials(args.iter().any(|a| a == "--json"));
            0
        }
        Some("run") => match run(&args[1..]) {
            Ok(c) => c,
            Err(RunErr::Usage(m)) => {
                eprintln!("error: {m}\n(see sculta-fem --help)");
                2
            }
            Err(RunErr::Fem(e)) => {
                eprintln!("ERR {e}");
                1
            }
        },
        Some(other) => {
            eprintln!("error: unknown command '{other}'\n(see sculta-fem --help)");
            2
        }
    };
    process::exit(code);
}

fn materials(json: bool) {
    let mats = list_materials();
    if json {
        println!(
            "{}",
            serde_json::to_string_pretty(&mats).expect("materials serialize to JSON")
        );
        return;
    }
    println!(
        "{:<18} {:>8} {:>6} {:>8} {:>8}  name",
        "id", "E[GPa]", "nu", "rho", "Sy[MPa]"
    );
    for m in mats {
        println!(
            "{:<18} {:>8.1} {:>6.3} {:>8.0} {:>8.0}  {}",
            m.id,
            m.youngs_modulus_pa / 1e9,
            m.poisson_ratio,
            m.density_kg_m3,
            m.yield_strength_pa / 1e6,
            m.name
        );
    }
}

enum RunErr {
    Usage(String),
    Fem(FemError),
}

impl From<Usage> for RunErr {
    fn from(u: Usage) -> Self {
        RunErr::Usage(u.0)
    }
}

impl From<FemError> for RunErr {
    fn from(e: FemError) -> Self {
        RunErr::Fem(e)
    }
}

fn num(flag: &str, v: &str) -> Result<f64, Usage> {
    match v.parse::<f64>() {
        Ok(x) if x.is_finite() => Ok(x),
        _ => usage(format!("{flag} expects a number, got '{v}'")),
    }
}

fn run(args: &[String]) -> Result<i32, RunErr> {
    let mut input: Option<String> = None;
    let mut material_id = "steel_s235".to_string();
    let (mut e_gpa, mut nu, mut rho, mut sy_mpa) = (None, None, None, None);
    let mut fixtures = Vec::new();
    let mut loads = Vec::new();
    let mut gravity = false;
    let mut res = 48usize;
    let mut unit_override: Option<Unit> = None;
    let mut part = PartChoice::Last;
    let (mut tol, mut max_iter) = (1e-8, 20_000usize);
    let mut plot_field = PlotField::VonMises;
    let (mut render, mut glb, mut vtk) = (None, None, None);
    let mut size = 768usize;
    let mut deform: Option<f64> = None;
    let mut json = false;

    let mut it = args.iter();
    while let Some(a) = it.next() {
        let mut val = |name: &str| -> Result<String, Usage> {
            it.next()
                .cloned()
                .map_or_else(|| usage(format!("{name} needs a value")), Ok)
        };
        match a.as_str() {
            "--material" => material_id = val(a)?,
            "--E" => e_gpa = Some(num(a, &val(a)?)?),
            "--nu" => nu = Some(num(a, &val(a)?)?),
            "--density" => rho = Some(num(a, &val(a)?)?),
            "--yield" => sy_mpa = Some(num(a, &val(a)?)?),
            "--fix" => fixtures.push(parse_fixture(&val(a)?).map_err(Usage)?),
            "--force" => {
                let v = val(a)?;
                let (sel, f) = split_selector(&v, parse_force).ok_or_else(|| {
                    Usage(format!("--force expects <selector>:<fx,fy,fz>, got '{v}'"))
                })?;
                loads.push(Load::Force {
                    selector: sel,
                    force_n: f,
                });
            }
            "--pressure" => {
                let v = val(a)?;
                let (sel, p) = split_selector(&v, parse_pressure).ok_or_else(|| {
                    Usage(format!("--pressure expects <selector>:<value>, got '{v}'"))
                })?;
                loads.push(Load::Pressure {
                    selector: sel,
                    pressure_pa: p,
                });
            }
            "--gravity" => gravity = true,
            "--res" => res = num(a, &val(a)?)? as usize,
            "--unit" => unit_override = Some(Unit::parse(&val(a)?).map_err(Usage)?),
            "--part" => part = PartChoice::Named(val(a)?),
            "--all-parts" => part = PartChoice::AllParts,
            "--tol" => tol = num(a, &val(a)?)?,
            "--max-iter" => max_iter = num(a, &val(a)?)? as usize,
            "--plot" => plot_field = PlotField::parse(&val(a)?).map_err(Usage)?,
            "--render" => render = Some(val(a)?),
            "--glb" => glb = Some(val(a)?),
            "--vtk" => vtk = Some(val(a)?),
            "--size" => size = num(a, &val(a)?)? as usize,
            "--deform" => {
                let v = val(a)?;
                deform = if v == "auto" {
                    None
                } else {
                    Some(num("--deform", &v)?)
                };
            }
            "--json" => json = true,
            s if s.starts_with("--") => return Err(Usage(format!("unknown option '{s}'")).into()),
            s => {
                if input.is_some() {
                    return Err(Usage(format!("unexpected argument '{s}'")).into());
                }
                input = Some(s.to_string());
            }
        }
    }
    let input = input.ok_or_else(|| Usage("missing input file".into()))?;

    let mut material = match get_material(&material_id) {
        Some(m) => m,
        None if e_gpa.is_some() && nu.is_some() && sy_mpa.is_some() => {
            FemMaterial::new(&material_id, "custom", 0.0, 0.0, 0.0, 0.0)
        }
        None => {
            return Err(Usage(format!(
                "unknown material '{material_id}' (see `sculta-fem materials`, or give --E --nu --yield [--density])"
            ))
            .into())
        }
    };
    if let Some(v) = e_gpa {
        material.youngs_modulus_pa = v * 1e9;
    }
    if let Some(v) = nu {
        material.poisson_ratio = v;
    }
    if let Some(v) = rho {
        material.density_kg_m3 = v;
    }
    if let Some(v) = sy_mpa {
        material.yield_strength_pa = v * 1e6;
    }

    let mut src = load_input(&input, &part)?;
    if let Some(u) = unit_override {
        src.unit = u;
    }
    let mut study = StaticStudy::new(material, src.unit);
    study.fixtures = fixtures;
    study.loads = loads;
    study.gravity = gravity.then(|| Vec3::new(0.0, 0.0, -STANDARD_GRAVITY));
    study.resolution = res;
    study.tolerance = tol;
    study.max_iterations = max_iter;
    if !src.unit_from_source && unit_override.is_none() {
        eprintln!("note: mesh file has no unit; assuming millimetres (override with --unit)");
    }

    let result = study.run(&src.mesh)?;
    let s = &result.summary;
    let mut outputs = Vec::new();
    let mut plot_info = None;
    if render.is_some() || glb.is_some() {
        let (plot, info) = plot_mesh(&result, &src.mesh, plot_field, deform);
        if let Some(path) = &render {
            let png =
                sculta_core::render::render_quad_png_bytes(&plot, size).map_err(FemError::Input)?;
            std::fs::write(path, png).map_err(FemError::Io)?;
            outputs.push(path.clone());
        }
        if let Some(path) = &glb {
            let bytes = sculta_core::export::write_glb_bytes_with_unit(&plot, true, src.unit)
                .map_err(FemError::Input)?;
            std::fs::write(path, bytes).map_err(FemError::Io)?;
            outputs.push(path.clone());
        }
        plot_info = Some(info);
    }
    if let Some(path) = &vtk {
        std::fs::write(path, vtk_string(&result)).map_err(FemError::Io)?;
        outputs.push(path.clone());
    }

    if json {
        let out = JsonOut {
            input: &input,
            summary: s,
            plot: plot_info.as_ref(),
            outputs,
        };
        println!(
            "{}",
            serde_json::to_string_pretty(&out).expect("summary serializes to JSON")
        );
    } else {
        print_report(&input, s, plot_info.as_ref(), &outputs);
    }
    Ok(if s.passed { 0 } else { 3 })
}

fn v3(a: [f64; 3]) -> String {
    format!("[{:.4}, {:.4}, {:.4}]", a[0], a[1], a[2])
}

fn print_report(input: &str, s: &FemSummary, plot: Option<&PlotInfo>, outputs: &[String]) {
    let m = &s.material;
    println!(
        "{} [{:.1} ms] sculta-fem linear static: {}",
        if s.passed { "PASS" } else { "FAIL" },
        s.total_ms,
        input
    );
    println!(
        "material: {} (E={:.1} GPa, nu={:.3}, rho={:.0} kg/m3, Sy={:.1} MPa)",
        m.id,
        m.youngs_modulus_pa / 1e9,
        m.poisson_ratio,
        m.density_kg_m3,
        m.yield_strength_pa / 1e6
    );
    println!(
        "mesh: hex8-incompatible h={:.4}..{:.4} {} shapes={} grid={}x{}x{} elems={} nodes={} free_dofs={} vol_ratio={:.3} mass={:.4} kg",
        s.element_size[0], s.element_size[1], s.unit, s.element_shapes, s.grid[0], s.grid[1], s.grid[2], s.elements, s.nodes, s.dofs, s.volume_ratio, s.mass_kg
    );
    for f in &s.fixtures {
        println!(
            "fixture {} [{}]: faces={} nodes={}",
            f.selector,
            f.axes.as_deref().unwrap_or(""),
            f.faces,
            f.nodes
        );
    }
    for l in &s.loads {
        println!(
            "{} {}: faces={} nodes={} F={} N",
            l.kind,
            l.selector,
            l.faces,
            l.nodes,
            v3(l.force_n.unwrap_or_default())
        );
    }
    if let Some(g) = s.gravity_m_s2 {
        println!("gravity: {} m/s2", v3(g));
    }
    println!(
        "solve: PCG iters={} rel_res={:.2e} {} [{:.1} ms]",
        s.iterations,
        s.relative_residual,
        if s.converged {
            "converged"
        } else {
            "NOT converged"
        },
        s.solve_ms
    );
    println!(
        "balance: applied={} N reaction={} N err={:.1e}",
        v3(s.applied_force_n),
        v3(s.reaction_force_n),
        s.equilibrium_error
    );
    println!(
        "max |u| = {:.5} mm at {}",
        s.max_displacement_mm,
        v3(s.max_displacement_at)
    );
    println!(
        "max von Mises = {:.3} MPa (element peak {:.3} MPa) at {}",
        s.max_von_mises_mpa,
        s.max_von_mises_element_mpa,
        v3(s.max_von_mises_at)
    );
    println!(
        "min FOS = {:.3} (yield {:.1} MPa)",
        s.min_factor_of_safety,
        m.yield_strength_pa / 1e6
    );
    if let Some(p) = plot {
        let bands: Vec<String> = p
            .legend
            .iter()
            .map(|b| {
                if b.max.is_finite() {
                    format!("{}<{:.4}", b.color_hex, b.max)
                } else {
                    format!("{}>={:.4}", b.color_hex, b.min)
                }
            })
            .collect();
        println!(
            "plot: {} deform_scale={:.3} tris={}",
            p.field, p.deformation_scale, p.triangles
        );
        println!("legend: {}", bands.join(" "));
    }
    for w in &s.warnings {
        println!("warn: {w}");
    }
    for o in outputs {
        println!("wrote {o}");
    }
}
