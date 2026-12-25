# embeddinggemma2 (vendored)

A Rust implementation of Google's EmbeddingGemma 2, vendored from
<https://github.com/Dalailalama/embeddinggemma2-rust> at commit
`ece9edc6ccbfd2593c40c179a32d3167ee94f04f` (version 0.3.2, Apache-2.0; see `LICENSE` and `NOTICE`).
It is vendored because it is not published on crates.io.

Changes made for Wolfe:

- `cudarc` is built against the CUDA 13.0 API instead of 13.2, so one binary runs with either the
  CUDA 12 or the CUDA 13 runtime libraries (`libcublas.so.12`/`.13`, `libnvrtc.so.12`/`.13`).
- The parity test data (92 MB), Python client and examples are left out.
