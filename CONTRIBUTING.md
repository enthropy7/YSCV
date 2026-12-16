# yscv — Agent and Contributor Guide

This document describes what the yscv project is, how it works, and the rules for making changes. It is written for both human contributors and AI coding agents.

## What is yscv?

YSCV runs ONNX models in Rust. The project focuses on CPU inference,
image processing, video decoding and object detection.

## Project shape

The workspace has ten library crates, two benchmark apps (`apps/bench`
and `apps/llm-bench`) and 16 examples. Run `cargo test --workspace` for
the default suite. CI also checks feature combinations and benchmarks.

See [the crate map](README.md#choose-a-crate) for responsibilities and
[the architecture guide](docs/architecture.md) for dispatch boundaries.

## Performance philosophy

Use runtime CPU feature detection. SIMD changes need NEON, AVX/SSE and
scalar coverage. Measure the shapes affected by the change and validate
outputs against the reference implementation. The release profile uses
thin LTO with one code generation unit.

## Project priorities (read this first)

CPU inference on ARM boards and low-power x86 devices is the priority.
Measure changes on a representative target. The
[benchmark guide](docs/onnx-cpu-kernels.md#reproduction-commands)
describes the public harness. Accelerators remain opt-in.

Within that target, three things matter, in order:

1. **Blazing fast.** Anything that lands on a hot path needs SIMD
   coverage (NEON + AVX/SSE + scalar fallback), runtime feature
   detection, and a measured win over the previous code on the
   shape range it targets. "It compiles and the test passes" is
   not enough for an inference loop.
2. **Minimal code.** Smallest correct change. Iterators over hand
   loops where the compiler vectorises them; no unwrap, no dead
   code, no `#[allow(dead_code)]` shortcuts. New abstractions only
   if they earn their keep — three similar lines beat a premature
   trait family.
3. **New functionality is welcome** — but only with the full kit:
   correctness tests (unit + integration where shapes vary),
   criterion microbench against a known baseline, and at least one
   end-to-end use case (a public model or a runnable example). Fancy code without a
   workload that exercises it accumulates dead weight.

## Rules for making changes

For the full local checks and commit format, see [AGENTS.md](AGENTS.md).

Every change should follow this workflow:

1. **Confirm scope** — understand what you are changing and why.
2. **Implement minimally** — make the smallest correct change. Do not over-engineer.
3. **Test** — add or update tests. New logic needs tests. Performance code needs benchmarks.
4. **Document** — if behavior or public APIs changed, update docs in the same commit.
5. **Update capability matrix** — if a new capability was added, update `docs/ecosystem-capability-matrix.md`.
6. **Check freshness** — verify that `AGENTS.md` and `context.md` still reflect reality.

### Technical constraints

- No Python bindings or Python runtime in the main path.
- `unsafe` is allowed only on measured hot paths, must include `SAFETY` comments, and must pass `cargo +nightly miri test`.
- Use `thiserror` for error enums. Do not hand-write `Display`/`Error` impls.
- Public APIs must be documented.
- Prefer Rust-native implementations over C/C++ wrappers.

### Quality gate

- New logic must have tests (unit, integration, or golden-file where relevant).
- Performance-sensitive code should have benchmarks.
- Core numerical operators need reference-parity tests against documented formulas.
- Public API changes require documentation updates.

## Capability tracking

See [the capability matrix](docs/ecosystem-capability-matrix.md) for current coverage and gaps.
