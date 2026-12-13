//! Timing driver for `sculta_rig::sdf` (qa/bench_p4.sh): one op on a pose from a constants JSON, the time inside printed.
//!   sdf_bench <constants.json> <pose> body_distance|surface_nets|crease_shade
use glam::DVec3;
use sculta_rig::sdf::{body_distance, crease_shade, field, par_eval, surface_nets, Shape};
use std::time::Instant;

fn main() {
    let a: Vec<String> = std::env::args().skip(1).collect();
    if a.len() != 3 {
        eprintln!(
            "usage: sdf_bench <constants.json> <pose> body_distance|surface_nets|crease_shade"
        );
        std::process::exit(2);
    }
    let doc = serde_json::from_slice(&std::fs::read(&a[0]).expect("constants json")).expect("json");
    let s = Shape::from_json(&doc, &a[1]).expect("pose");
    let f = |p: &[DVec3]| field(&s, p);
    let bounds = s.pose.grid_bounds;
    let step = s.common.grid_step;
    match a[2].as_str() {
        "body_distance" => {
            // 100k points uniform over the grid bounds (an LCG: the same points every run)
            let mut x = 1u64;
            let mut u = move |(lo, hi): (f64, f64)| {
                x = x
                    .wrapping_mul(6364136223846793005)
                    .wrapping_add(1442695040888963407);
                lo + (x >> 11) as f64 / (1u64 << 53) as f64 * (hi - lo)
            };
            let pts: Vec<DVec3> = (0..100_000)
                .map(|_| DVec3::new(u(bounds[0]), u(bounds[1]), u(bounds[2])))
                .collect();
            let bd = |p: &[DVec3]| body_distance(&s, p, 1e-4);
            let t = Instant::now();
            let one = bd(&pts);
            let t1 = t.elapsed().as_secs_f64();
            let t = Instant::now();
            let many = par_eval(&bd, &pts);
            println!(
                "body_distance: {:.3}s inside, 1 thread {t1:.3}s ({} values, sum {:.6})",
                t.elapsed().as_secs_f64(),
                many.len(),
                one.iter().sum::<f64>()
            );
        }
        "surface_nets" => {
            let t = Instant::now();
            let (v, q) = surface_nets(&f, bounds, step);
            println!(
                "surface_nets: {:.3}s inside ({} verts {} quads)",
                t.elapsed().as_secs_f64(),
                v.len(),
                q.len()
            );
        }
        "crease_shade" => {
            let (v, q) = surface_nets(&f, bounds, step); // the mesh is the input, not part of the op
            let t = Instant::now();
            let sh = crease_shade(&s, &f, &v, &q);
            println!(
                "crease_shade: {:.3}s inside ({} values, sum {:.6})",
                t.elapsed().as_secs_f64(),
                sh.len(),
                sh.iter().sum::<f64>()
            );
        }
        op => {
            eprintln!("unknown op {op}");
            std::process::exit(2);
        }
    }
}
