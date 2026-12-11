<!--
    SPDX-FileCopyrightText: Copyright 2024-2026 Arm Limited and/or its affiliates <open-source-office@arm.com>

    SPDX-License-Identifier: Apache-2.0
-->

# Contribution Guidelines

These guidelines explain how to contribute to Arm® KleidiAI™, what contributors
should include, and how maintainers review contributions. The guidelines will
evolve as new situations arise.

# Before starting work

Before starting non-trivial work, please read:

- [README.md](README.md) for project scope, supported instructions, build
  requirements, and support expectations.
- [docs/README.md](docs/README.md) for the documentation hub, examples, and
  repository layout.

## Contribution types

A contribution fits in one of the following types

- `feat`  : Feature addition. Typically a new micro-kernel.
- `fix`   : Fixing something that is incorrect. Typically bug-fixes.
- `chore` : follow-ups, improvements, administrative changes.
- `docs`  : Documentation updates
- `major` : Non-backward compatible changes to public API.

This is specified in the Merge Request's(MR) title.

## Guidance by contribution type

Contributors should use Table 1 to assess planned changes before starting work.

**Table 1. Guidance by contribution type**

| Type of MR | What to include | Rationale |
|---|---|---|
| `feat`       | Open an [issue](https://gitlab.arm.com/kleidi/kleidiai/-/work_items) in GitLab explaining the motivation. Name the model and framework if they can be shared. | Identify duplicate work and give feedback before implementation starts. |
| `fix`        | Open an issue with a reproducer. If applicable, state whether the failure occurred during a model run. | Triage according to severity. For e.g, an out-of-bounds write or a failure observed in a framework has a higher priority than a theoretical corner case. |
| `chore`      | Explain why the change matters for a specific model, framework and hardware platform in the MR comment section. | The context helps maintainers triage the MR. |
| `docs`       | | Maintainers reject trivial fixes. |
| `major`      | Open an issue explaining why the breaking API change is needed. | Provide feedback before starting work. |

The common thread is to focus on real-world models and frameworks where the MR
adds value.

## Rejected contributions

The following directories are not open to external contributions and
contributions will be rejected without prior maintainer agreement:

- `experimental`

KleidiAI does not accept contributions that add support for:

- Non-Arm CPU architectures.
- AArch32 execution state.
- Unsupported operating systems, compiler families, or build systems unless
  maintainers have agreed to expand the support policy.

# General contribution requirements

All contributions must:

- Be licensed under the Apache-2.0 license.
- Include a Developer Certificate of Origin sign-off.
- Preserve or add correct copyright and license metadata.
- Follow the [Coding standard and convention](docs/coding_conventions.md).
- Build with all relevant supported build systems.
- Include appropriate tests cases.
- Update relevant documentation.
- Include appropriate updates to `CHANGELOG.md`.

## Developer Certificate of Origin (DCO)

For contributions, a DCO is required to certify origin. The process is managed by
[DCO v1.1](https://developercertificate.org/).

The agreement to the DCO is indicated by a `Signed-off-by` line in the commit
message using a human submitter's real name and an email address where they can
be reached:

```text
Signed-off-by: Name <name@example.com>
```

## Copyright

Contributors are responsible for ensuring their copyright notices are correct.
Third party contributors should add their own copyright notice applicable to
their own modifications in existing files. For new files, if they include any
code copied from existing files, preserve the existing copyright as is (do
not modify it in any way - for example changing the year) and amend as required
with third party copyright notice. If the file is entirely new and does not
contain Arm copyrightable content, there is typically no need to include Arm
copyright.

Do not contribute code with unclear provenance and do not include code copied
from licenses that are incompatible with KleidiAI distribution. Disclose
third-party sources in the merge request.

# Getting access and submitting a merge request

Contributions are submitted as GitLab merge requests (MR). The process to submit a MR is:

1. Create an account on the [Arm hosted GitLab instance](https://gitlab.arm.com/).
1. Request project fork permission. See
   [Arm GitLab contribution documentation](https://gitlab.arm.com/documentation/contributions).
1. Fork the KleidiAI repository.
1. Make the smallest coherent change that solves the problem.
1. Run the relevant tests locally and fix any issues.
1. Push the patch-set to the forked repository.
1. Submit a MR on the official KleidiAI GitLab repository with a clear description.

The MR title and description must comply with:

- MR title has the format `type`: `description`.
  `type` describes the type of contribution and must be one of: major, feat, fix, docs or chore.
  `description` is brief one-line summary of the change. For example:
  `feat: Add an F16 matmul micro-kernel`.
- MR description contains a summary of the change and must include a Signed-off-by line, as per DCO.

Edit the MR title and description directly in GitLab when correcting these
fields.

Please keep the MR description short and concise as the MR title and description become
the Git commit message once the MR is merged. Any additional information such as:

- An in-depth explanation of why the change is needed.
- How it was tested.
- Any remaining limitations or follow-up work.
- Performance figures.

shall be provided as comments in the MR or in a separate GitLab issue.

Contributions coming from forked repositories should wait for a maintainer to
trigger the CI pipeline. Only project maintainers have permission to trigger
pipelines on external contributions.

## First-time contributors

First time contributors can have only one open MR. This helps a contributor learn
the merge process while keeping the open MRs manageable for the maintainers.

## Beyond the first merge

Once the first MR is merged, there is currently no limit on the number of open MRs.
Continue to follow the [guidance by contribution type](#guidance-by-contribution-type)
and the [review and acceptance process](#review-and-acceptance-process).

# Micro-kernel contributions

Discuss new micro-kernels with maintainers in a GitLab issue before
implementation. See [Table 1](#guidance-by-contribution-type). The discussion
should cover:

- The operation and data formats.
- The target architecture feature or microarchitecture.
- Expected integration use case.
- Expected performance benefit.
- Whether the micro-kernel needs to expand the public API.
- Required packing micro-kernels.
- Test, benchmark, and documentation requirements.

New micro-kernels must:

- Follow the established naming convention or explicitly justify an extension to
  it. See [micro-kernel naming grammar](docs/microkernel_names.md) for details.
  For matmul-specific naming and layout rules, see the
  [matmul micro-kernel guide](kai/ukernels/matmul/README.md).
- Use the [current micro-kernel API](kai/ukernels/matmul/kai_matmul.h) style
  unless maintainers explicitly agree to a different interface.
- Provide matching interface headers where required.
- Preserve public symbol naming consistency.
- Use ACLE feature test macros for CPU-feature-dependent code where applicable.
- Maintain the advertised behavior, including clamp behavior and partial-output
  behavior.
- Be tested using the NextGen test framework. See
  [Testing requirements](#testing-requirements). New micro-kernels
  do not need duplicate coverage in the legacy test framework.
- Include benchmark test.
- Be added to the micro-kernel tables in [docs/microkernel_tables.md](docs/microkernel_tables.md).
  Note that this only applies to micro-kernels that are made available through the public API.

# Testing requirements

Never skip tests unless there is a clear unavoidable reason.

For normal validation, run one of:

```sh
cmake -S . -B build
cmake --build build
build/kleidiai_test
```

```sh
bazelisk test //test:kleidiai_test
```

See the [NextGen testing guide](docs/microkernel_testing.md) for how to add a
micro-kernel to the test suite. The framework uses deterministic seeds by
default. For new micro-kernels, run with several explicit seeds to cover more
generated shapes and values.

# Benchmarking and performance evidence

Performance-sensitive contributions must include benchmark evidence. Build and
run the benchmark tool as described in
[benchmark/README.md](benchmark/README.md).

Performance evidence should include:

- The exact hardware platform.
- Operating system and toolchain version.
- Build system and build flags.
- Benchmark command lines.
- Shape set used for testing.
- Baseline commit or baseline micro-kernel.
- Results for the changed implementation and the baseline.

Use shapes that represent the intended integration use case. When possible,
choose shapes from existing model workloads rather than synthetic shapes only.

# Examples and documentation

Add a new, or update one of the existing, standalone C++ example application(s)
in the [examples](examples/) sub-directory when a change introduces a new
concept users of the micro-kernel must understand in order to use the
micro-kernel. Examples of when this is needed is when the contribution adds:

- A new integration pattern.
- A new operator flow not covered by existing examples.
- A new public API that is not self-explanatory from existing documentation.

Before adding new explanatory text, contributors should check for existing
material to reference.

# Pre-commit checks

Install and run the configured pre-commit hooks before submitting a merge
request:

```sh
pre-commit install
pre-commit run --all-files
```

The hook configuration is in `.pre-commit-config.yaml`.

If a hook fails, fix the underlying issue rather than bypassing the hook. If a
hook is not applicable to a specific change, explain that in the merge request.

# Supported environments

KleidiAI support is intentionally bounded. Contributions must preserve support
for the environments targeted by the project.

Library C sources must remain C99-compatible, with ACLE and assembly extensions
where required for Arm architecture features. C++ code in tests and tooling must
remain C++17-compatible unless maintainers agree otherwise.

The project supports CMake 3.22 and Bazel 9 or later. Contributions that add
files or change build behavior must keep both build systems up to date.

| OS / environment | Supported versions | Compiler / toolchain | Supported versions / policy |
|---|---|---|---|
| Ubuntu | Current LTS versions | GCC | Default GCC installation versions and all more recent supported releases on gcc.gnu.org |
| Ubuntu | Current LTS versions | Clang | Default Clang installation versions and latest upstream Clang release |
| Ubuntu | Supported Ubuntu versions where available | Arm Compiler for Linux | All ACfL releases from the previous 13 months |
| Windows® | Windows releases marked (E) or (W) in Active Support: Windows 11 26H1 E/W, 25H2 E/W, 24H2 E/W, 23H2 E | MSVC / Visual Studio® | Visual Studio Stable Channel |
| macOS® operating system software | macOS 26, 15, 14 | Xcode® developer software | Most recent minor release of the most recent major Xcode release |
| Android™ |  | Android NDK | Current Android NDK LTS |

> macOS and Xcode are trademarks of Apple Inc., registered in the U.S. and other countries and regions.<br>
> Android is a trademark of Google LLC.<br>
> Visual Studio and Windows are trademarks of the Microsoft group of companies.

# Review and acceptance process

## How maintainers triage and review

Maintainers use [Table 1](#guidance-by-contribution-type) to triage MRs.
Maintainers may reject an MR or apply the `future` label to indicate lower
review priority. After 60 days of inactivity for any MR, it can be
automatically closed. Contributors should leave a comment requesting a review
if their MR is inactive.

Once an MR is in review, maintainers trigger the CI pipeline and review the MR
for the following:

- Follows the agreed scope, where applicable.
- Code maintainability.
- Correctness and API behavior.
- Test coverage.
- Benchmark and performance evidence where relevant.
- Build-system coverage.
- Coding convention compliance.
- Documentation quality.
- Licensing and provenance.

Maintainers may ask for additional explanation or rewriting when the code
is hard to review, inconsistent with project conventions, or has unclear
origin.

Review comments must be addressed before merge. Keep updates focused and avoid
unrelated refactoring while responding to review.

Acceptance of a contribution does not imply acceptance of follow-up work, new
support scope, or future micro-kernels in the same area. Discuss major follow-up
work with the maintainers.
