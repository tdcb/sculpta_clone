use sculta_core::render::{render_camera_png_bytes, Camera};
use sculta_core::{PolyMesh, Scene, SceneError};
use std::fs;
use std::io::Write;
use std::path::Path;

pub const MAX_CAMERA_PATH_FRAMES: usize = 1000;

fn is_numbered_frame_name(name: &str) -> bool {
    name.strip_prefix("frame_")
        .and_then(|rest| rest.strip_suffix(".png"))
        .is_some_and(|digits| !digits.is_empty() && digits.bytes().all(|b| b.is_ascii_digit()))
}

fn scene_mesh(scene: &Scene, all: bool) -> Result<PolyMesh, SceneError> {
    if all {
        scene.merged_scene_mesh()
    } else {
        scene.merged_mesh(None)
    }
}

pub fn render(scene: &Scene, all: bool, path: &Path, png: &Path) -> Result<(), SceneError> {
    let camera: Camera = serde_json::from_slice(
        &fs::read(path)
            .map_err(|e| SceneError::OpFailed(format!("read {}: {e}", path.display())))?,
    )
    .map_err(|e| SceneError::OpFailed(format!("camera {}: {e}", path.display())))?;
    let mesh = scene_mesh(scene, all)?;
    let image = render_camera_png_bytes(&mesh, &camera).map_err(SceneError::OpFailed)?;
    fs::write(png, image).map_err(|e| SceneError::OpFailed(format!("write {}: {e}", png.display())))
}

pub fn render_path(
    scene: &Scene,
    all: bool,
    path: &Path,
    out_dir: &Path,
) -> Result<usize, SceneError> {
    let raw = fs::read(path)
        .map_err(|e| SceneError::OpFailed(format!("read {}: {e}", path.display())))?;
    let frames: Vec<Camera> = serde_json::from_slice(&raw)
        .map_err(|e| SceneError::OpFailed(format!("camera path {}: {e}", path.display())))?;
    if frames.is_empty() {
        return Err(SceneError::OpFailed(format!(
            "camera path {} contains no frames",
            path.display()
        )));
    }
    if frames.len() > MAX_CAMERA_PATH_FRAMES {
        return Err(SceneError::OpFailed(format!(
            "camera path {} has {} frames (max {MAX_CAMERA_PATH_FRAMES})",
            path.display(),
            frames.len()
        )));
    }
    // Validate every frame and build the mesh before creating out_dir or writing PNGs.
    for (i, cam) in frames.iter().enumerate() {
        cam.validate().map_err(|e| {
            SceneError::OpFailed(format!("camera path {} frame {i}: {e}", path.display()))
        })?;
    }
    let mesh = scene_mesh(scene, all)?;
    if out_dir.exists() {
        for entry in fs::read_dir(out_dir)
            .map_err(|e| SceneError::OpFailed(format!("read {}: {e}", out_dir.display())))?
        {
            let entry = entry.map_err(|e| {
                SceneError::OpFailed(format!("read {}: {e}", out_dir.display()))
            })?;
            let name = entry.file_name();
            if name.to_str().is_some_and(is_numbered_frame_name) {
                return Err(SceneError::OpFailed(format!(
                    "output directory {} already contains numbered frames (e.g. {}); use a clean directory",
                    out_dir.display(),
                    name.to_string_lossy()
                )));
            }
        }
    } else {
        fs::create_dir_all(out_dir)
            .map_err(|e| SceneError::OpFailed(format!("create {}: {e}", out_dir.display())))?;
    }
    for (i, cam) in frames.iter().enumerate() {
        let image = render_camera_png_bytes(&mesh, cam).map_err(SceneError::OpFailed)?;
        let png = out_dir.join(format!("frame_{i:04}.png"));
        fs::File::create_new(&png)
            .and_then(|mut file| file.write_all(&image))
            .map_err(|e| SceneError::OpFailed(format!("write {}: {e}", png.display())))?;
    }
    Ok(frames.len())
}
