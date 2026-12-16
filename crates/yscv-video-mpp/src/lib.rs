//! Rockchip MPP hardware H.264 encoder for NV12 DMA-BUF frames.
//!
//! Enable the `mpp` feature to use the encoder. On Linux, [`mpp_available`]
//! checks whether the runtime can load `librockchip_mpp.so`.

#![allow(unsafe_code)]

mod error;

#[cfg(feature = "mpp")]
mod encoder;
#[cfg(feature = "mpp")]
mod ffi;

pub use error::{MppError, MppResult};

#[cfg(feature = "mpp")]
pub use encoder::{MppEncoderConfig, MppH264Encoder};

/// Check whether `librockchip_mpp.so` is loadable on this host.
///
/// On non-Linux platforms or non-feature-enabled builds, returns `false`.
pub fn mpp_available() -> bool {
    #[cfg(all(feature = "mpp", target_os = "linux"))]
    {
        ffi::probe_library()
    }
    #[cfg(not(all(feature = "mpp", target_os = "linux")))]
    {
        false
    }
}
