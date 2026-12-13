use crate::pipeline::{warn_if_clamped, whole_count, Val};
use sculta_core::curves::{eval_bezier_3d, eval_nurbs_3d};
use sculta_core::math::Vec3;
use sculta_core::Scene;
use std::collections::HashMap;

fn points_arg<'a>(pos: &'a [Val], kw: &'a HashMap<String, Val>) -> Option<&'a Val> {
    kw.get("points")
        .or_else(|| kw.get("pts"))
        .or_else(|| pos.first())
}

fn has_point_dimension(value: &Val, dimension: usize) -> bool {
    matches!(value, Val::List(items) if items.iter().any(|item|
        matches!(item, Val::List(coords) if coords.len() == dimension)))
}

pub(crate) fn eval_curve(
    scene: &mut Scene,
    name: &str,
    pos: &[Val],
    kw: &HashMap<String, Val>,
    get_num: impl Fn(usize, &[&str], Option<f64>) -> Result<f64, String>,
    ctx: &str,
) -> Result<Val, String> {
    let points = points_arg(pos, kw).ok_or_else(|| format!("{ctx}: missing control points"))?;
    let is_2d = has_point_dimension(points, 2);
    if is_2d && has_point_dimension(points, 3) {
        return Err(format!("{ctx}: cannot mix 2D and 3D control points"));
    }
    let expected = || format!("{ctx}: expected list of 2D (x, y) or 3D (x, y, z) control points");
    let control = if is_2d {
        points
            .as_vec2_list(ctx)
            .map_err(|_| expected())?
            .into_iter()
            .map(|(a, b)| Vec3::new(a, 0.0, b))
            .collect()
    } else {
        points.as_vec3_list(ctx).map_err(|_| expected())?
    };

    let sampled = if name == "bezier" {
        let segs = whole_count(get_num(1, &["segs", "segments"], Some(24.0))?, ctx)?;
        warn_if_clamped(scene, "bezier", "segs", segs, 4, 128);
        eval_bezier_3d(&control, segs)
    } else {
        let degree = whole_count(get_num(1, &["degree", "deg"], Some(3.0))?, ctx)?;
        let segs = whole_count(get_num(2, &["segs", "segments"], Some(32.0))?, ctx)?;
        warn_if_clamped(scene, "nurbs", "segs", segs, 4, 128);
        let weights = kw
            .get("weights")
            .map(|value| match value {
                Val::List(items) => items
                    .iter()
                    .map(|item| item.as_num(ctx))
                    .collect::<Result<Vec<_>, _>>(),
                _ => Err(format!("{ctx}: weights must be list of numbers")),
            })
            .transpose()?;
        eval_nurbs_3d(&control, weights.as_deref(), degree, segs)
    }
    .map_err(|e| format!("{ctx}: {e}"))?;

    Ok(Val::List(
        sampled
            .into_iter()
            .map(|p| {
                if is_2d {
                    Val::List(vec![Val::Num(p.x), Val::Num(p.z)])
                } else {
                    Val::List(vec![Val::Num(p.x), Val::Num(p.y), Val::Num(p.z)])
                }
            })
            .collect(),
    ))
}

pub(crate) fn revolve_profile(points: &Val, ctx: &str) -> Result<Vec<(f64, f64)>, String> {
    const PLANE_TOLERANCE: f64 = 1e-9;
    let expected =
        || format!("{ctx}: expected 2D (r, z) pairs or a planar (r, z, 0) / (r, 0, z) profile");
    if !has_point_dimension(points, 3) {
        return points.as_vec2_list(ctx).map_err(|_| expected());
    }

    let points = points.as_vec3_list(ctx).map_err(|_| expected())?;
    if points.iter().all(|p| p.z.abs() <= PLANE_TOLERANCE) {
        Ok(points.into_iter().map(|p| (p.x, p.y)).collect())
    } else if points.iter().all(|p| p.y.abs() <= PLANE_TOLERANCE) {
        Ok(points.into_iter().map(|p| (p.x, p.z)).collect())
    } else {
        Err(expected())
    }
}
