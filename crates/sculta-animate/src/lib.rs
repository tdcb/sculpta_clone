//! Opt-in camera-path, orbit, and hierarchical rigid-body animation renderer for Sculta.
//!
//! Built directly on top of `sculta-core`'s zero-GPU software preview rasterizer with zero
//! additional external Cargo dependencies.

pub mod engine;
pub mod runner;

pub use engine::{
    AnimationSpec, BackgroundSpec, CameraKeyframe, CameraPath, CameraSpec, Easing, LightMode,
    LightingSpec, NodeKeyframe, NodeTrack, OrbitCameraSpec, PreparedScene, ProjectionMode,
    RotationMode, MAX_ANIMATION_FRAMES,
};
pub use runner::{
    normalize_bitrate, parse_frame_range, run, validate_bitrate, validate_preset, AnimateError,
    AnimateOptions, AnimateSummary, VideoCodec, MAX_WORKERS,
};
