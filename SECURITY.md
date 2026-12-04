# Security notes

How this worker handles credentials and untrusted input, what was scanned before sharing, and known follow-ups.

## Secrets

- `HF_TOKEN` reaches the worker as a Runpod secret reference (`{{ RUNPOD_SECRET_hf_token }}`). It is never in the image,
  the repo or the logs. Cache-miss diagnostics log only `HF_TOKEN=set|unset`, and a test asserts the value never appears.
- `RUNPOD_API_KEY` is read from the environment or a gitignored `.env`. `.env` is also excluded from the Docker build
  context. The browser UI keeps the key in its local Python process; no response carries it, and a test checks this.
- `Dockerfile.baked` passes the Hugging Face token as a BuildKit secret mount, so it never lands in an image layer.

## Attack surface

| Component | Exposure | Controls |
|---|---|---|
| Worker (`src/handler.py`) | Job JSON from the Runpod queue | Strict schema: unknown fields rejected; bounded sizes, steps, image count and prompt length; at most 4,194,304 pixels per request; non-finite numbers rejected. No file paths, URLs or code accepted from input. Weights load as safetensors from the official repo's cached snapshot with `local_files_only` |
| Browser UI (`scripts/ui.py`) | `127.0.0.1` only | Host and Origin checks (DNS rebinding, cross-site requests); JSON-only POSTs; 64 KB body cap; job IDs allowlisted by regex; only `/run`, `/status/{id}` and `/cancel/{id}` forwarded; CSP `default-src 'none'`; cost guard on the pixel budget even when the schema check is skipped |
| Client (`scripts/client.py`) | Operator's machine | `--local` accepts only http(s) URLs; the Runpod base URL is fixed |
| CI (`.github/workflows/ci.yml`) | GitHub Actions | `permissions: contents: read`; uses no secrets; actions pinned to commit SHAs; checkout doesn't leave the job token in `.git/config` |

## Scan results (2026-12-03, before sharing)

| Check | Scope | Result |
|---|---|---|
| gitleaks (Docker `zricethezav/gitleaks`) | Full git history, and every file in the shared tree | No leaks |
| Exact-match search for the live API key | All repo files including `.git` objects, outputs and local logs (except `.env`) | Not found |
| bandit | `src/`, `scripts/` | No issues. Two lines carry reasoned `# nosec` markers: seeds use `random`, and `urlopen` only sees http(s) URLs |
| ruff `S` rules (bandit-derived) | Whole repo, in `make check` and CI | Clean (`assert` in tests and seed `random` ignored by config) |
| Trivy config (Docker `aquasec/trivy:0.69.3`) | `Dockerfile`, `Dockerfile.baked` and the repo's other config files | Two findings per Dockerfile, both accepted: DS-0002, the container runs as root (see limitations); DS-0026, no `HEALTHCHECK`. Runpod Serverless doesn't document using Docker health checks; the Runpod SDK reports worker liveness itself. Nothing else flagged |
| zizmor (GitHub Actions audit) | `.github/workflows/ci.yml` | One finding, fixed: `actions/checkout` persisted the job token (`persist-credentials: false` now). With actions pinned to SHAs, `--persona=pedantic` reports no findings |
| pip-audit (PyPI/OSV advisories) | 129 packages in the dev environment: the worker's direct pins from `requirements.txt` plus resolved dependencies (the image resolves its own transitive versions at build time) | 128 clean. `torch 2.9.1`: see below |

**torch 2.9.1 advisories** (CVE-2026-24747, CVE-2025-3000, CVE-2025-3001, CVE-2026-4538). Each requires local code
execution or loading an attacker-crafted checkpoint (`torch.load` of `.pth`, `.pt2`, `torch.jit.script`,
`lstm_cell`). The worker loads only safetensors from the official FLUX.1-dev repo through Runpod's model cache, and
requests can't supply files or model paths, so none is reachable through the endpoint. torch comes from the
`runpod/pytorch` base image. The fix is a base image with torch ≥ 2.10, followed by a rebuild and a live check.

## Known limitations and follow-ups

- Upgrade the base image to torch ≥ 2.10 (see above). `requirements-dev.txt` and the Dockerfile constraint change with it.
- The container runs as root, which is the usual setup for Runpod workers; Runpod isolates the container.
- The base image is pinned by tag, not digest. (GitHub Actions are pinned to commit SHAs.)
- The base image's OS packages were not scanned: it is Runpod's `runpod/pytorch` image, 10.8 GB compressed for
  linux/amd64, and Runpod-built images can't be pulled outside Runpod. Add a Trivy image scan in CI if this moves
  beyond a demo.

## Reporting

Please report security issues privately to the repository owner rather than in a public issue.
