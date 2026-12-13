//! The open mouth: mouth, tongue and teeth as flat designs (`mouth_design`) laid on the face, one mesh whose shape keys are
//! the same designs re-laid (each shape keeps its parts on the skin).
use super::patch::{lay, polar_patch, Faces, Surface, P2};
use super::spec::{nums, MouthSpec, Spec};
use crate::fit::R;
use glam::DVec3;

pub struct Part {
    pub kind: &'static str, // mouth | tongue | tooth
    pub flat: Vec<P2>,
    pub faces: Faces,
    pub gaps: f64,
}

pub fn kind_slot(kind: &str) -> usize {
    match kind {
        "mouth" => 0,
        "tongue" => 1,
        _ => 2,
    }
}

/// One part's patch recipe: rings, segments, gaps off the face (in sticker gaps).
struct Recipe {
    rings: usize,
    segments: usize,
    gaps: f64,
}

fn recipe(spec: &Spec, path: &str) -> R<Recipe> {
    let v = super::spec::get(&spec.doc, path)?;
    let n = |k: &str| {
        v[k].as_f64()
            .ok_or_else(|| format!("face.json: '{path}.{k}' is not a number"))
    };
    let rings = crate::fit::size(n("rings")?, &format!("{path}.rings"))?;
    let segments = crate::fit::size(n("segments")?, &format!("{path}.segments"))?;
    // a patch has about rings x segments vertices, as the stickers check
    crate::fit::size(
        (rings * segments) as f64,
        &format!("{path} rings x segments"),
    )?;
    Ok(Recipe {
        rings,
        segments,
        gaps: n("gaps")?,
    })
}

/// The mouth's parts as flat designs in mouth units from its anchor: per-part scales about the top edge, and the
/// frown that arches them and moves them down.
pub fn mouth_design(spec: &Spec, shape: Option<&MouthSpec>) -> R<Vec<Part>> {
    let m = &spec.mouth_outline;
    let base = "recipe.mouth";
    let (mouth_r, tongue_r, tooth_r) = (
        recipe(spec, base)?,
        recipe(spec, &format!("{base}.tongue"))?,
        recipe(spec, &format!("{base}.tooth"))?,
    );
    let centre = |k: &str| -> R<P2> {
        let c = crate::fit::need(nums(&spec.doc, &format!("{base}.{k}"))?, 2, "c")?;
        Ok([c[0], c[1]])
    };
    let tooth_centre = super::spec::num(&spec.doc, &format!("{base}.tooth_centre"))?;
    type Job<'a> = (
        &'static str,
        Box<dyn Fn(f64, f64) -> bool + 'a>,
        P2,
        &'a Recipe,
    );
    let mut jobs: Vec<Job> = vec![
        (
            "mouth",
            Box::new(|x, y| m.in_mouth(x, y)),
            centre("mouth_centre")?,
            &mouth_r,
        ),
        (
            "tongue",
            Box::new(|x, y| m.in_tongue(x, y)),
            centre("tongue_centre")?,
            &tongue_r,
        ),
    ];
    for &[cx, half, height] in &spec.teeth {
        jobs.push((
            "tooth",
            Box::new(move |x, y| m.in_tooth(cx, half, height, x, y)),
            [cx, m.mouth_top(cx) - height * tooth_centre],
            &tooth_r,
        ));
    }
    Ok(jobs
        .into_iter()
        .map(|(kind, inside, c, r)| {
            let (mut flat, faces) = polar_patch(&*inside, c, r.rings, r.segments, true);
            let s = shape
                .and_then(|s| s.scales.get(kind))
                .copied()
                .unwrap_or([1.0, 1.0]);
            for p in &mut flat {
                *p = [p[0] * s[0], p[1] * s[1]];
            }
            if let Some(f) = shape.and_then(|s| s.frown) {
                let lower = shape.map_or(0.0, |s| s.lower);
                for p in &mut flat {
                    p[1] += f * (1.0 - p[0].clamp(-1.0, 1.0).powi(2)) - lower;
                }
            }
            Part {
                kind,
                flat,
                faces,
                gaps: r.gaps,
            }
        })
        .collect())
}

/// Where a mouth shape's vertices are on the face: parts laid one after the other, the vertex order of the mesh.
#[expect(
    clippy::too_many_arguments,
    reason = "mirrors the reference function it ports"
)]
pub fn mouth_verts(
    parts: &[Part],
    at: DVec3,
    n: DVec3,
    axes: (DVec3, DVec3),
    scale: P2,
    surf: &Surface,
    gap: f64,
    reach: (f64, f64),
) -> Vec<DVec3> {
    parts
        .iter()
        .flat_map(|p| lay(&p.flat, at, n, axes, scale, surf, &|_| p.gaps * gap, reach))
        .collect()
}
