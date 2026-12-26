# Wolfe's copy of lance-linalg

Source is [lance-linalg 4.0.0](https://crates.io/crates/lance-linalg/4.0.0)
from crates.io, licensed under Apache-2.0. Upstream commit
`ed7e83c0d20eb611147e8dd327c037c92d125b2d`, directory `rust/lance-linalg`.

Wolfe changes `src/simd/f32.rs` to check for FMA at runtime before using
256-bit fused multiply-add. AVX processors without FMA, including Ivy
Bridge, otherwise crash with SIGILL during cosine search. Separate multiply
and add instructions can round slightly differently.

When upgrading Lance, verify that Cargo still selects the patch with
`cargo tree --locked -i lance-linalg`. Remove the patch once upstream
handles this case. Run `cargo test --locked --release -p wolfe --lib store::tests::round_trip`
on an AVX host without FMA to check the search path.
