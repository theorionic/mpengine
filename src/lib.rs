//! mpengine: on-device inference for the memory-pool language model.
//!
//! The backbone runs on the CPU (AVX2 / NEON kernels, bf16 weights); the
//! pool's value rows are read from RAM or straight from disk, a few dozen
//! per token (see `pool`). The model directory is written by `format::convert`.

pub mod format;
pub mod kernels;
pub mod mmap;
pub mod model;
pub mod msgpack;
pub mod pool;
pub mod q8;
pub mod sample;
pub mod slab;
pub mod threads;
#[cfg(feature = "vulkan")]
pub mod vk;

pub use model::{LoadOptions, Model, Session};
