# embeddinggemma2 (vendored)

A Rust implementation of Google's EmbeddingGemma 2, vendored from
<https://github.com/Dalailalama/embeddinggemma2-rust> at commit
`ece9edc6ccbfd2593c40c179a32d3167ee94f04f` (version 0.3.2, Apache-2.0; see `LICENSE` and `NOTICE`).
It is vendored because it is not published on crates.io.

Changes made for Wolfe:

- `cudarc` is built against the CUDA 13.0 API instead of 13.2, so one binary runs with either the
  CUDA 12 or the CUDA 13 runtime libraries (`libcublas.so.12`/`.13`, `libnvrtc.so.12`/`.13`).
- The GPU kernels are compiled with an explicit `--std=c++17`, so they also build if the
  unversioned `libnvrtc.so` resolves to CUDA 11.8 on a machine with several toolkits.
- Error messages name the Linux libraries and the versions that were loaded.
- The parity test data (92 MB), Python client and examples are left out.

Checked on an RTX 3090 Ti (driver 580) with upstream's parity suite, 91 of 91 checks passing in both
fp32 and bf16 with only the CUDA 12.9 libraries available, and again with only CUDA 13.0. Every
driver, cuBLAS and NVRTC function the crate calls exists in CUDA 12.0.
- Kernels are compiled to a binary for the GPU at hand instead of PTX, so that drivers older than the
  installed CUDA minor version accept them. PTX remains the fallback.
