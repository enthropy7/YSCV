# yscv-video-mpp

<!-- Updated for YSCV 0.3.0 by @enthropy7, 2026-12-16. -->

Hardware H.264 encoding for Rockchip boards running 64-bit Linux. The
encoder accepts NV12 frames backed by DMA-BUF file descriptors and returns
encoded bytes. The crate is independent of `yscv` and `yscv-video`.

```toml
[dependencies]
yscv-video-mpp = { version = "0.3", features = ["mpp"] }
```

The `mpp` feature enables `MppEncoderConfig` and `MppH264Encoder`.
The encoder loads `librockchip_mpp.so` at runtime. If the library is
missing, `MppH264Encoder::new` returns `MppError::LibraryNotFound`.

`mpp_available()` checks whether the library can be loaded. It returns
`false` when the feature is disabled, which is the default.
