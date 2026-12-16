# API Stability and Release Policy

<!-- YSCV Community licensing update by @enthropy7, 2026-12-16. -->

This document explains how yscv handles versioning, what stability guarantees each crate provides, and the process for publishing releases.

## Versioning

All workspace crates follow [Semantic Versioning 2.0](https://semver.org/). During pre-1.0 development (the current stage), minor version bumps may include breaking changes. Once a crate reaches 1.0, breaking changes will require a major version bump.

Packages inherit their version from the root `Cargo.toml`. Between tags
the manifest may still show the last release while `main` contains
breaking changes. Pin a commit for reproducible builds.

## License boundary

Use the Git revision and the notices in the specific artifact. The last
Apache baseline is `9b41e240744a332411b27c13c2067bc6c8606503`. The
[Community terms](../LICENSE) cover new authorized material after it.
A version bump or repackaging cannot revoke earlier grants. Check
`LICENSE`, `LICENSE-APACHE` and `NOTICE` in every package before publication.

## Migrating from 0.2.0

| Previous import or task | On `main` |
|---|---|
| `yscv::prelude` | CPU, tensor and ONNX types including `OnnxRunner` |
| `yscv::imgproc`, `imread`, `imwrite` | Depend on `yscv-imgproc` and import from `yscv_imgproc` |
| `yscv::video` | Use `yscv_video` directly |
| `yscv::detect`, `BoundingBox` | Use `yscv_detect` and opt into `onnx` for model execution |
| Load and run a model | `OnnxLoader::load(path).build()?`, then `OnnxRunner::new(&executable)?` |
| Inspect or export a graph | Use `decode()?` and build the executable after any edits |
| CLI detection | [YOLO example](../examples/src/yolo_detect.rs) |

For a complete removal list, see the [changelog](../CHANGELOG.md#unreleased).
If your application needs the removed training, tracking or evaluation APIs,
keep its existing dependency versions until you have a replacement.
Use the same Git revision for all related YSCV crates to avoid mixing types
from incompatible dependency sources.

## Stability tiers

Not all crates are equally mature. The stability tier tells you how likely the API is to change:

| Tier | What it means | Crates |
|---|---|---|
| **Stable** | API is unlikely to change before 1.0 | `yscv-tensor` (core types) |
| **Maturing** | API is solidifying, minor changes possible | `yscv-kernels`, `yscv-imgproc` |
| **Evolving** | Active development, API changes expected | `yscv`, `yscv-cpu`, `yscv-threadpool`, `yscv-onnx`, `yscv-video`, `yscv-detect` |
| **Experimental** | New capabilities, expect breakage | `yscv-video-mpp`, GPU multi-device, HEVC decoder |

## What counts as public API

The following are considered public API and subject to semver rules: all `pub` items in crate root modules, all trait definitions and their required methods, all error enum variants, and public struct field types and names.

Things that are not covered by semver: benchmark performance numbers, internal module structure, CI workflow details, and documentation wording.

For `yscv-onnx`, the loading and execution boundary is part of the public API: `OnnxLoader::decode()` returns a canonical source `OnnxModel`, while `OnnxLoader::build()` returns the `OnnxExecutable` accepted by CPU, GPU, and Metal execution APIs. Optimization happens only during executable construction and never mutates the source model; source-model mutation does not alter an already-built executable.

## Release checklist

1. Review public API changes, migration instructions, the [capability matrix](ecosystem-capability-matrix.md), [project context](../context.md) and [agent instructions](../AGENTS.md). Record the release in [CHANGELOG.md](../CHANGELOG.md).
2. From a clean checkout with Python 3 and Cargo, run `bash scripts/bump-version.sh <version>`. The script aligns the shared version, YSCV path dependency requirements and `EXPECTED_VERSION` in `scripts/check-doc-counts.sh`.
3. Review the manifest and lockfile changes. The script runs full `cargo metadata` to resolve dependencies and refresh `Cargo.lock`. Check for unexpected upgrades.
4. Run the checks below from the repository root.
5. Check the packaged files and verify the tag, changelog and manifests agree before publishing.

```sh
cargo fmt --check
cargo metadata --locked --format-version 1 > /dev/null
cargo clippy --locked --workspace --all-targets --all-features -- -D warnings
cargo test --locked --workspace
cargo doc --locked --workspace --no-deps
bash scripts/check-doc-counts.sh
cargo package --locked --workspace --exclude yscv-bench --exclude yscv-llm-bench --exclude yscv-examples
```

The packaging command verifies the ten libraries together in a local
registry. It does not publish them. The three excluded packages are
workspace tools. For actual publication, [scripts/publish.sh](../scripts/publish.sh)
lists libraries in dependency order. The script allows a dirty tree and
skips versions already uploaded. Check `git status --short` and the target
version before using it.

## Changelog discipline

Every merged PR that changes public API or observable behavior must include a CHANGELOG.md entry under one of: Added, Changed, Deprecated, Removed, Fixed, or Security.
