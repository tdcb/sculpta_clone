//! Secondary motion baked offline: damped springs that trail a carrier bone's acceleration, and bones that trail a
//! carrier's turn by a lag. Loops are simulated `loop_warmup` times first so the springs have settled; one-shots ease to
//! rest over their last `end_settle` seconds. All in f64, with numpy's `gradient`, `unwrap` and `interp` conventions.
use super::clip::Clip;
use super::expr::smoothstep;
use super::rig::{euler_xyz, Rig};
use glam::{DMat3, DQuat, DVec3, Quat, Vec3};
use std::f64::consts::PI;

/// A bone and its added Euler rotation (degrees) per frame.
pub type BoneRot = (usize, Vec<[f64; 3]>);

/// numpy.arange(0, span + step / 2, step)
fn sim_times(span: f64, step: f64) -> Result<Vec<f64>, String> {
    let n = crate::fit::size(((span + step / 2.0) / step).ceil(), "simulation samples")?.max(1);
    Ok((0..n).map(|i| i as f64 * step).collect())
}

/// numpy.gradient, uniform spacing h, first-order edges.
fn gradient(a: &[f64], h: f64) -> Vec<f64> {
    let n = a.len();
    let mut g = vec![0.0; n];
    if n < 2 {
        return g;
    }
    g[0] = (a[1] - a[0]) / h;
    g[n - 1] = (a[n - 1] - a[n - 2]) / h;
    for i in 1..n - 1 {
        g[i] = (a[i + 1] - a[i - 1]) / (2.0 * h);
    }
    g
}

fn pymod(a: f64, m: f64) -> f64 {
    a - (a / m).floor() * m
}

/// numpy.unwrap (period 2 pi)
fn unwrap(p: &[f64]) -> Vec<f64> {
    let mut out = p.to_vec();
    let mut shift = 0.0;
    for i in 1..p.len() {
        let dd = p[i] - p[i - 1];
        let mut m = pymod(dd + PI, 2.0 * PI) - PI;
        if m == -PI && dd > 0.0 {
            m = PI;
        }
        if dd.abs() >= PI {
            shift += m - dd;
        }
        out[i] = p[i] + shift;
    }
    out
}

/// numpy.interp
fn interp(x: f64, xp: &[f64], fp: &[f64]) -> f64 {
    if x <= xp[0] {
        return fp[0];
    }
    let last = xp.len() - 1;
    if x >= xp[last] {
        return fp[last];
    }
    let j = xp.partition_point(|&k| k <= x) - 1;
    let slope = (fp[j + 1] - fp[j]) / (xp[j + 1] - xp[j]);
    slope * (x - xp[j]) + fp[j]
}

/// The bone and its ancestors, root first.
fn chain_to(rig: &Rig, bone: usize) -> Vec<usize> {
    let mut c = vec![bone];
    while let Some(p) = rig.bones[*c.last().expect("starts with the bone")].parent {
        c.push(p);
    }
    c.reverse();
    c
}

fn sim_pose(
    clip: &Clip,
    rig: &Rig,
    ts: &[f64],
    chain: &[usize],
) -> Result<super::rig::Pose, String> {
    let t = clip.seconds;
    if clip.looped && t <= 0.0 {
        return Err(format!("{}: a looped clip needs seconds > 0", clip.name));
    }
    let phase: Vec<f64> = if clip.looped {
        ts.iter().map(|x| x % t).collect()
    } else {
        ts.to_vec()
    };
    clip.evaluate(rig, &phase, chain)
}

/// Follow-through: each spring bone a damped spring driven by how its carrier carries its base (degrees per frame).
pub fn leaf_springs(clip: &Clip, rig: &Rig, frames_t: &[f64]) -> Result<Vec<BoneRot>, String> {
    let Some(sp) = &rig.spring else {
        return Ok(vec![]);
    };
    let carrier = rig.bone(&sp.carrier)?;
    let t = clip.seconds;
    let span = if clip.looped {
        t * (rig.loop_warmup + 1.0)
    } else {
        t
    };
    let ts = sim_times(span, rig.sim_step)?;
    let chain = chain_to(rig, carrier);
    let pose = sim_pose(clip, rig, &ts, &chain)?;
    let heads: Vec<_> = (0..ts.len())
        .map(|i| rig.forward(&pose, i, &chain)[&carrier])
        .collect();
    let k = (2.0 * PI * sp.hz).powi(2);
    let damp = 2.0 * sp.damping * k.sqrt();
    let h = rig.sim_step;
    let mut out = Vec::new();
    for (name, phi) in &sp.bones {
        let leaf = rig.bone(name)?;
        let rel = rig.bones[carrier].rest_inv * rig.bones[leaf].rest;
        let n = ts.len();
        let frames: Vec<_> = heads.iter().map(|m| *m * rel).collect();
        let pos: [Vec<f64>; 3] =
            std::array::from_fn(|c| frames.iter().map(|m| m.w_axis[c]).collect());
        let acc: [Vec<f64>; 3] = std::array::from_fn(|c| gradient(&gradient(&pos[c], h), h));
        let mut local = vec![[0.0; 3]; n];
        let mut up = vec![DVec3::ZERO; n];
        for i in 0..n {
            let a = DVec3::new(acc[0][i], acc[1][i], acc[2][i]);
            for j in 0..3 {
                let col = frames[i].col(j).truncate();
                local[i][j] = (col / col.length()).dot(a);
            }
            let c = frames[i].col(1).truncate();
            up[i] = c / c.length();
        }
        let roll = unwrap(&up.iter().map(|u| (-u.x).atan2(u.z)).collect::<Vec<_>>());
        let pitch = unwrap(&up.iter().map(|u| (-u.y).atan2(u.z)).collect::<Vec<_>>());
        let spin = [roll, pitch].map(|a| gradient(&gradient(&a, h), h));
        let mut angle = [0.0f64; 2];
        let mut speed = [0.0f64; 2];
        let mut trace = vec![[0.0f64; 2]; n];
        for i in 0..n {
            let drive = [
                sp.gain * (phi.sin() * local[i][0] - phi.cos() * local[i][1]) - spin[0][i],
                -sp.gain * local[i][2] - spin[1][i],
            ];
            for c in 0..2 {
                speed[c] += (drive[c] - k * angle[c] - damp * speed[c]) * h;
                angle[c] += speed[c] * h;
            }
            trace[i] = angle;
        }
        let vals = resample(
            clip,
            rig,
            &ts,
            &trace.iter().map(|r| r.to_vec()).collect::<Vec<_>>(),
            frames_t,
        )?;
        out.push((
            leaf,
            vals.iter()
                .map(|v| [v[1].to_degrees(), 0.0, v[0].to_degrees()])
                .collect(),
        ));
    }
    Ok(out)
}

/// A simulated trace onto the frames: a loop keeps the pass after its warm-ups, starting at rest; a one-shot eases out.
fn resample(
    clip: &Clip,
    rig: &Rig,
    ts: &[f64],
    trace: &[Vec<f64>],
    frames_t: &[f64],
) -> Result<Vec<Vec<f64>>, String> {
    let t = clip.seconds;
    let d = trace[0].len();
    if clip.looped {
        let start = ts.partition_point(|&x| x < t * rig.loop_warmup - 1e-9);
        if start >= ts.len() {
            return Err(format!(
                "{}: sim_step {} leaves no samples after the loop warm-up",
                clip.name, rig.sim_step
            ));
        }
        let xp: Vec<f64> = ts[start..].iter().map(|x| x - ts[start]).collect();
        Ok((0..frames_t.len())
            .map(|fi| {
                (0..d)
                    .map(|c| {
                        let fp: Vec<f64> = trace[start..]
                            .iter()
                            .map(|r| r[c] - trace[start][c])
                            .collect();
                        interp(frames_t[fi], &xp, &fp)
                    })
                    .collect()
            })
            .collect())
    } else {
        Ok((0..frames_t.len())
            .map(|fi| {
                let ease = 1.0 - smoothstep(frames_t[fi], t - rig.end_settle, t);
                (0..d)
                    .map(|c| {
                        let fp: Vec<f64> = trace.iter().map(|r| r[c]).collect();
                        interp(frames_t[fi], ts, &fp) * ease
                    })
                    .collect()
            })
            .collect())
    }
}

/// Blender's quat_to_expmap, in float32 as mathutils computes it: axis * angle with angle = 2 acos w, the axis q.xyz / sin(acos w)
/// or q.xyz itself where that sine is under 0.0005. Turns under about 0.06 degrees map to about nothing (a dead band), and w
/// is rounded to float32 first, so the band's edge is where float32 puts it. The golden has both; a plain axis-angle in f64 has neither.
fn expmap(q: Quat) -> DVec3 {
    let ha = q.w.clamp(-1.0, 1.0).acos();
    let mut si = ha.sin();
    if si.abs() < 0.0005 {
        si = 1.0;
    }
    let v = Vec3::new(q.x, q.y, q.z) / si * (ha * 2.0);
    DVec3::new(v.x as f64, v.y as f64, v.z as f64)
}

/// Blender's expmap_to_quat (float32).
fn from_expmap(v: DVec3) -> Quat {
    let v = Vec3::new(v.x as f32, v.y as f32, v.z as f32);
    let a = v.length();
    if a == 0.0 {
        return Quat::IDENTITY;
    }
    let (si, co) = (0.5 * a).sin_cos();
    let axis = v / a;
    Quat::from_xyzw(axis.x * si, axis.y * si, axis.z * si, co)
}

/// Both Euler XYZ solutions of a rotation (Blender's mat3_normalized_to_eulo2).
fn euler_solutions(q: DQuat) -> [[f64; 3]; 2] {
    let m = DMat3::from_quat(q);
    let r = |row: usize, col: usize| m.col(col)[row];
    let cy = r(0, 0).hypot(r(1, 0));
    if cy <= 16.0 * f64::from(f32::EPSILON) {
        // gimbal lock: all of the turn about x, none about z (Blender's own branch)
        let a = [(-r(1, 2)).atan2(r(1, 1)), (-r(2, 0)).atan2(cy), 0.0];
        return [a, a];
    }
    let a = [
        r(2, 1).atan2(r(2, 2)),
        (-r(2, 0)).atan2(cy),
        r(1, 0).atan2(r(0, 0)),
    ];
    let b = [
        (-r(2, 1)).atan2(-r(2, 2)),
        (-r(2, 0)).atan2(-cy),
        (-r(1, 0)).atan2(-r(0, 0)),
    ];
    [a, b]
}

/// quaternion.to_euler('XYZ', previous): the solution nearest the previous one, angles within pi of it.
pub fn to_euler_compat(q: DQuat, previous: Option<[f64; 3]>) -> [f64; 3] {
    let [mut a, mut b] = euler_solutions(q);
    let Some(old) = previous else {
        let sum = |e: &[f64; 3]| e.iter().map(|x| x.abs()).sum::<f64>();
        return if sum(&a) > sum(&b) { b } else { a };
    };
    for e in [&mut a, &mut b] {
        for i in 0..3 {
            let d = e[i] - old[i];
            if d.abs() > PI {
                e[i] -= (d / (2.0 * PI) + 0.5).floor() * 2.0 * PI;
            }
        }
    }
    let dist = |e: &[f64; 3]| (0..3).map(|i| (e[i] - old[i]).abs()).sum::<f64>();
    if dist(&a) > dist(&b) {
        b
    } else {
        a
    }
}

/// Followers: a bone that turns in its carrier's frame so it trails how the carrier turns by `lag` seconds (degrees).
pub fn lag_followers(clip: &Clip, rig: &Rig, frames_t: &[f64]) -> Result<Vec<BoneRot>, String> {
    let mut out = Vec::new();
    for fo in &rig.followers {
        let bone = rig.bone(&fo.bone)?;
        let carrier = rig.bone(&fo.carrier)?;
        let t = clip.seconds;
        let span = if clip.looped {
            t * (rig.loop_warmup + 1.0)
        } else {
            t
        };
        let ts = sim_times(span, rig.sim_step)?;
        let chain = chain_to(rig, carrier);
        let pose = sim_pose(clip, rig, &ts, &chain)?;
        let rest = rig.bones[carrier].rest_inv;
        let heads: Vec<Quat> = (0..ts.len())
            .map(|i| {
                let m = rig.forward(&pose, i, &chain)[&carrier] * rest;
                let cols = [0, 1, 2].map(|j| {
                    let c = m.col(j).truncate();
                    c / c.length()
                });
                let q = DQuat::from_mat3(&DMat3::from_cols(cols[0], cols[1], cols[2])).normalize();
                let q = if q.w < 0.0 { -q } else { q };
                Quat::from_xyzw(q.x as f32, q.y as f32, q.z as f32, q.w as f32)
            })
            .collect();
        let target: Vec<DVec3> = heads.iter().map(|q| expmap(*q)).collect();
        let omega = 2.0 * fo.damping / fo.lag;
        let (k, c) = (omega * omega, 2.0 * fo.damping * omega);
        let h = rig.sim_step;
        let mut angle = target[0];
        let mut speed = DVec3::ZERO;
        let mut previous: Option<[f64; 3]> = None;
        let most = fo.most_deg.to_radians();
        let mut local = Vec::with_capacity(ts.len());
        for i in 0..ts.len() {
            speed += (k * (target[i] - angle) - c * speed) * h;
            angle += speed * h;
            let mut turn = expmap(heads[i].inverse() * from_expmap(angle));
            let size = turn.length();
            if size > 1e-9 {
                turn *= most * (size / most).tanh() / size;
            }
            let d = from_expmap(turn);
            let e = to_euler_compat(
                DQuat::from_xyzw(d.x as f64, d.y as f64, d.z as f64, d.w as f64),
                previous,
            );
            previous = Some(e);
            local.push(e.to_vec());
        }
        let vals = resample(clip, rig, &ts, &local, frames_t)?;
        out.push((
            bone,
            vals.iter()
                .map(|v| [v[0].to_degrees(), v[1].to_degrees(), v[2].to_degrees()])
                .collect(),
        ));
    }
    Ok(out)
}

/// Rotation degrees of a euler triple as a quaternion (re-exported for the exporter).
pub fn quat_of(deg: [f64; 3]) -> DQuat {
    euler_xyz(deg)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn numpy_helpers() {
        assert_eq!(
            gradient(&[0.0, 1.0, 4.0, 9.0], 1.0),
            vec![1.0, 2.0, 4.0, 5.0]
        );
        let u = unwrap(&[0.0, 3.0, -3.0, 0.1]);
        assert!((u[2] - (2.0 * PI - 3.0)).abs() < 1e-12 && (u[3] - (2.0 * PI + 0.1)).abs() < 1e-12);
        assert_eq!(interp(0.5, &[0.0, 1.0], &[0.0, 2.0]), 1.0);
        assert_eq!(interp(2.0, &[0.0, 1.0], &[0.0, 2.0]), 2.0);
        assert_eq!(sim_times(1.0, 0.25).unwrap().len(), 5); // arange(0, 1.125, 0.25) = 0 .. 1
    }

    #[test]
    fn euler_and_expmap_round_trip() {
        let q = euler_xyz([10.0, -20.0, 30.0]);
        let e = to_euler_compat(q, None);
        let qf = Quat::from_xyzw(q.x as f32, q.y as f32, q.z as f32, q.w as f32);
        assert!((e[0].to_degrees() - 10.0).abs() < 1e-9 && (e[1].to_degrees() + 20.0).abs() < 1e-9);
        let v = expmap(qf);
        assert!((from_expmap(v).dot(qf).abs() - 1.0).abs() < 1e-6);
        // inside the dead band (under 0.06 degrees) a turn maps to about nothing
        let tiny = Quat::from_axis_angle(Vec3::X, 0.0008);
        assert!(expmap(tiny).length() < 1e-6);
    }

    #[test]
    fn euler_in_gimbal_lock_puts_the_turn_on_x_like_blender() {
        // pitch of exactly 90 degrees: x and z are one angle; Blender keeps it on x and zeroes z
        let q = euler_xyz([30.0, 90.0, 0.0]);
        let e = to_euler_compat(q, None);
        assert!(e[2].abs() < 1e-12, "z = {}", e[2]);
        assert!(euler_xyz(e.map(f64::to_degrees)).dot(q).abs() > 1.0 - 1e-9);
    }
}
