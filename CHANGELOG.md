# Changelog

Notable changes to this worker. The format follows [Keep a Changelog](https://keepachangelog.com/en/1.1.0/), and
versions follow [Semantic Versioning](https://semver.org/). A version is "deployed" once a GitHub release has been
built by the Runpod endpoint and verified with a live job.

## [Unreleased]

Changes after v0.2.1 that don't touch the worker image.

### Added
- Findings report, `docs/findings-report.pdf`: a one-page synopsis followed by the details, built from the evidence
  in `docs/results/`.
- The local browser-UI recording, `docs/demo/ui-demo-local.mp4` (tiny test model, no GPU).

### Changed
- CI sets git's default branch for `actions/checkout`, so its log carries no `git init` hint.
- `docs/demo/flux-live-demo.mp4` is now the original 1440×960 recording instead of a compressed copy, so the
  on-screen text is readable.

## [0.2.1] - 2026-12-03

No warnings in the documented commands or CI. Built by the Runpod endpoint from the GitHub release and verified live
(see *Verified*).

### Added
- Every successful response includes `worker_version` (from `src/version.py`), so a single job shows which release
  an endpoint is serving. A test keeps it equal to the latest release in this changelog.

### Changed
- Outside Runpod (local runs, CI) a missing Runpod model cache is logged at INFO instead of WARNING. On a deployed
  worker it is still a WARNING with the cache diagnostics. The check is the Runpod SDK's own:
  `RUNPOD_WEBHOOK_GET_JOB` is set only on deployed workers.
- Local development installs `torchvision==0.24.1`, the version the base image ships, so `transformers` no longer
  warns that it is missing.
- `make setup` can be rerun on an existing `.venv`.
- CI uses the Node 24 releases of its actions (checkout v7.0.1, setup-python v7.1.0, cache v6.1.0), so runs carry no
  Node 20 deprecation warning.

### Security
- CI pins GitHub Actions to commit SHAs and no longer leaves the job token in the checkout (`persist-credentials:
  false`), after a zizmor audit. A Trivy config scan of both Dockerfiles found only the accepted root-user and
  `HEALTHCHECK` items; see [SECURITY.md](SECURITY.md).

### Verified
- Live on the endpoint about 10 minutes after the release. One job: the seed-42 cabin reports `worker_version`
  0.2.1 and is byte-identical to v0.1.0 and v0.2.0; `runpod-cache`, CUDA, bf16; execution 17.9 s. Evidence:
  `docs/results/2026-12-03-v0.2.1-verification.json`.

## [0.2.0] - 2026-12-03

Tested locally (103 tests, `make check`, CI), built by the Runpod endpoint from the GitHub release, and verified
live (see *Verified*).

### Added
- Browser UI (`scripts/ui.py`, `make ui` / `make ui-local`): a local, standard-library proxy on `127.0.0.1` that keeps
  `RUNPOD_API_KEY` out of the page. It shows live job status, images with SHA-256, a session log (seeds, timings,
  worker IDs), the request JSON and an equivalent `curl` command, and cancels queued jobs. Requests are checked with
  the worker's schema before submission. An option sends raw JSON to the worker unchecked, still subject to a cost
  guard on the pixel budget.
- Client: `--job-id` resumes polling an existing job; `--quality`; status polling retries rate limits (`429`),
  5xx and network errors. Submission retries only `429`, so a job is never created twice.
- `make` reads `RUNPOD_API_KEY` and `ENDPOINT_ID` from a gitignored `.env` (`.env.example`).
- Lint: ruff (`ruff.toml`, including the bandit-derived `S` rules) in `make lint`, `make check` and CI.
- Tests, 27 → 103: input bounds and the pixel budget; SDK contract tests that run the handler through the Runpod
  SDK's own `run_job` (an `error` return becomes FAILED, `refresh_worker` becomes `stopPod`, an exception keeps
  its type and message); OOM and seed wrap-around; client and UI against a fake Runpod API.
- Live UI demo on v0.1.0, with evidence: `docs/results/2026-12-03-ui-demo.json`, `docs/demo/flux-live-demo.mp4`.

### Changed
- Requests are limited to `width × height × num_images ≤ 4,194,304` pixels (four 1024×1024 images or one
  2048×2048). Before, four 2048×2048 images were accepted, a request that would likely exceed the 600 s
  execution timeout.
- The worker image no longer includes the developer-only client and UI scripts, and the build context leaves out
  local caches and the submission bundle (`.dockerignore`).

### Fixed
- Non-finite numbers (NaN, ±Infinity) are rejected. The SDK already refuses them in JSON input; this also covers
  direct handler calls.
- An unsupported `TORCH_DTYPE` fails at startup with a clear message instead of an `AttributeError`.
- Images are paired with seeds using `zip(strict=True)`, so a count mismatch fails loudly instead of mislabeling seeds.

### Security
- The client's and UI's `--local` option accepts only http(s) URLs (bandit B310), so `urlopen` never reads
  `file://` or other schemes.
- Pre-share scan (gitleaks, bandit, pip-audit) and an assessment of the base image's torch 2.9.1 advisories:
  see [SECURITY.md](SECURITY.md).

### Verified
- Live on the endpoint about 10 minutes after the release. 4 jobs: two validation probes return the new pixel-budget
  error; the seed-42 PNG and the two-image seed-7 batch are byte-identical to v0.1.0; all report `runpod-cache`,
  CUDA, bf16. Execution 53.4 s in total. Evidence: `docs/results/2026-12-03-v0.2.0-verification.json`.

## [0.1.0] - 2026-12-03

First deployed and verified release (commit `c4d33ce`, Runpod build `a0eeaea1-8373-48bd-aa4e-d92293738fd7`).

### Added
- Queue-based handler for FLUX.1-dev: input validation that reports every error at once, CPU-seeded generators,
  PNG/JPEG/WebP output, and OOM handling with `refresh_worker`.
- Weight lookup order: `MODEL_PATH`, then the Runpod model cache (exact revision match), then the Hugging Face Hub;
  `ALLOW_DOWNLOAD=0` fails fast. Cache-miss diagnostics never log the token.
- Slim `Dockerfile` for Runpod's GitHub integration; optional `Dockerfile.baked` with a BuildKit secret.
- Local loop on a tiny test model; CI on GitHub Actions; sequential benchmark mode in the client.

### Fixed
- Worker dependencies install into a venv that inherits the base image's CUDA torch, avoiding a pip uninstall
  failure on Debian-owned `cryptography` (the first managed build failed on this).

### Verified
- PRO 6000 Blackwell MIG 48 GB, CUDA, bf16, `runpod-cache`: 8 jobs; warm execution 17.6–17.9 s per 1024×1024
  image; reproducibility, validation recovery, four-image batch and WebP checks passed.

[Unreleased]: https://github.com/seacloud9/runpod-flux-serverless/compare/v0.2.1...main
[0.2.1]: https://github.com/seacloud9/runpod-flux-serverless/compare/v0.2.0...v0.2.1
[0.2.0]: https://github.com/seacloud9/runpod-flux-serverless/compare/v0.1.0...v0.2.0
[0.1.0]: https://github.com/seacloud9/runpod-flux-serverless/releases/tag/v0.1.0
