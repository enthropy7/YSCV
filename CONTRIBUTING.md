# Contributing to YSCV

<!-- YSCV Community licensing update by @enthropy7, 2026-12-16. -->

YSCV focuses on CPU inference on ARM and x86. Contributions should
address a reproducible defect, a measured performance limitation or a
specific inference workload.

## Submission terms

Every contribution is subject to the [Contributor License Agreement](CLA.md).
Contributors retain copyright and grant @enthropy7 the right to use and
sublicense their work for any purpose, including proprietary products.
The grant takes effect upon submission, irrespective of the review outcome.
Contributors must obtain any necessary permissions in advance.

Submit complete patches by pull request. Section 5 of the [Community
License](LICENSE) requires submission of modifications, including local
changes, within 30 calendar days and before distribution. Issues are for
reports and discussion. Proposed patches in issues or reviews remain
subject to the agreement.

## Confirmation on GitHub

Each contributor must confirm the agreement once per version. After
reading it, post the following line as a separate comment on the first
pull request.

```text
I agree to the YSCV CLA 1.0
```

The check uses the GitHub account ID and the original, unedited comment.
It covers the submitter and linked commit authors. Keep the comment in
place. If a commit lacks an associated account, link its email to the
correct account and comment `recheck` on the pull request.

Identify all co-authors and third-party material in the pull request.
Reviewers verify any additional authors and applicable permissions before
[approval](GOVERNANCE.md). Do not include identity documents or private
contact information.

For security-sensitive fixes, use GitHub private reporting when available.
Record acceptance in the confidential submission. If private reporting is
unavailable, file a notice without sensitive details under Section 5.

## Preparing a change

- Add a regression test for a fix. For numerical code, compare against
  a reference across the affected shapes. Include a runnable example or
  a real model for new features.
- Measure hot paths before and after the change on the same hardware.
  Report the workload, min and median over at least three runs. See the
  [benchmark guide](docs/onnx-cpu-kernels.md#reproduction-commands).
- Use runtime detection for SIMD. Provide NEON, AVX/SSE and scalar paths.
  Keep accelerators optional and the main path free of Python or C++
  runtimes. Limit unsafe code to measured hot paths, document the safety
  invariants and run Miri. Use `thiserror` for error enums.
- Document public APIs and behavior in the same commit. Update the
  [capability matrix](docs/ecosystem-capability-matrix.md) and
  [counts](context.md) as needed. Preserve notices and mark modified
  files with the author, date and nature of the change.

## Local checks

```sh
cargo fmt
cargo clippy --workspace --all-targets --all-features -- -D warnings
cargo test --workspace
bash scripts/check-doc-counts.sh
```

See [AGENTS.md](AGENTS.md) for additional platform checks, performance
evidence, commit format and disclosure of substantial agent assistance.
