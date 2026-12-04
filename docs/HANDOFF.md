# Handoff: next steps for the coding agent

This is the work plan for an agent (Codex) taking over this repo. Read [`AGENTS.md`](../AGENTS.md) first: it has
the decisions already made, the commands, and the rules on secrets and cost. This file says **what to do next, in
order**, how to know each task is done, and when to stop and ask the user.

**Goal:** a working FLUX.1-dev endpoint on Runpod Serverless, shown working with real generated images, plus clear
documentation, submitted for the Runpod take-home. Work started 2026-12-03 and the assignment allows 3 days.

**Where things stand (2026-12-03):** the deployed endpoint works with real FLUX.1-dev.
Endpoint `pxrm4gh7hb49kc` (`runpod-flux-serverless`) now runs release v0.2.1 (`f3ae969`), built and verified live
the same day (progress log); responses report `worker_version`. Release v0.1.0 was image commit `c4d33ce`, Runpod build
`a0eeaea1-8373-48bd-aa4e-d92293738fd7` COMPLETED. The initial build failed on
Debian cryptography metadata; the Dockerfile venv fix passed 27 tests, both Dockerfile checks,
GitHub CI, and the real managed build.

**Live results:** 8 jobs submitted, 7 completed and 1 expected validation failure, producing 10 images.
All successful jobs ran on worker `8lpzv0hg3l1lab`, PRO 6000 Blackwell MIG 48 GB in US-WA-1,
with CUDA/bf16, no CPU offload, and `source=runpod-cache`. First job
`c7401839-d3e3-4c62-b46b-437f5724ad1d-u1`: execution 18.080 s, inference 17.483 s;
its 1827.012 s queue delay includes the earlier configuration failures and is not a clean cold start.
Three repeats executed in 17.849/17.878/17.615 s. Same-seed PNG bytes matched across four calls;
invalid width failed and the next job succeeded on the same worker; four 1024×1024 PNGs returned
seeds 100–103; non-square WebP decoded correctly. Three prompt-matching demos were visually inspected.
Evidence and every job ID: `docs/results/2026-12-03-live-verification.json`, adjacent metadata JSON,
and `docs/images/`; originals/raw payloads are gitignored under `outputs/runpod/`.

**Configuration and cost:** user configured Model = black-forest-labs/FLUX.1-dev in the console.
The console edit dropped ALLOW_DOWNLOAD=0; restored and verified it with the HF_TOKEN secret reference
preserved (endpoint version 7). Max 1, active/min 0, disk 20 GB, CUDA floor 12.8, FlashBoot enabled.
GPU pool remains the user's ADA_48_PRO with L40/L40S/RTX 6000 Ada excluded.
No jobs remain queued/in progress. Health reports 0 unhealthy; the worker list retains two older
unhealthy entries whose system logs show stopped/removed containers. Verify again before claiming all
worker records healthy or no workers running. No pods, templates, or volumes were created by this session.
The live catalog rate is $1.89/hour; warm execution-only estimate $0.009335/image, excluding startup/idle.
Billing returned no posted records, so total actual spend is not yet established. Keep the initial
$10 ceiling and 30-job limit; 11 job submissions remain (19 used: 8 verification + 6 UI demo + 4 v0.2.0 check + 1 v0.2.1 check). Peak VRAM and clean cold start are unmeasured.

**Next steps:** the submission bundle (section 6) is in gitignored `submission/` (zip + `NOTES.md`); the user is
inviting the reviewer on GitHub.
Do not repeat live tests without a new reason. Keep the endpoint for now; deletion requires user approval.
A gitignored `.env` holds a Runpod API key scoped to endpoint calls and `/health` (it can't read builds or account
settings); the Runpod MCP may need signing in again. User-only submission and repo
visibility decisions remain outstanding. The integration also queued builds on main pushes, so avoid
pushing during live measurements. T5 remains optional.

---

## 0. Authorization (the user edits this section)

Defaults are conservative. Do not go beyond them unless the user changes this section or tells you directly.

| Action | Default |
|---|---|
| Edit code and docs, run local commands | ✅ allowed |
| `git commit` + `git push` to `main` | ✅ allowed, only after `make test` and `make check` pass |
| `gh release create` (each release triggers a Runpod rebuild) | ✅ allowed, at most one per finished change, after tests pass |
| Send jobs to the **existing** endpoint | ✅ allowed, up to **30 jobs total** at ≤1024×1024 and ≤4 images per job |
| Create, delete or re-configure endpoints, templates, volumes or Pods; change GPU or worker counts | ❌ ask first |
| Anything that spends money beyond the jobs above | ❌ ask first |
| Make the repo public, add collaborators, submit on Ashby | ❌ user only |

Budget context (user, 2026-12-03): **$100 available credit; conserve it and avoid using the full balance.**
Agent working ceiling for the first deployment and live tests: **$10**; pause before raising it. This is a
conservative limit selected by the agent, not a user request to spend $10. Resource-creation/change approvals
above still apply. Existing endpoint ID: `pxrm4gh7hb49kc`.

## 1. Session setup (every session)

1. `make setup` if `.venv/` is missing (needs network for PyPI and the 1.3 MB test model from Hugging Face), then `make test && make check`.
   Docker is only needed for `make check`'s Dockerfile lint. If Docker is unavailable, run `.venv/bin/python -m py_compile src/*.py scripts/*.py tests/*.py` and say the lint was skipped.
2. Secrets come from the environment only: `RUNPOD_API_KEY`, `HF_TOKEN`, `ENDPOINT_ID`. **Never echo, log or write them.**
   To check one exists: `[ -n "$RUNPOD_API_KEY" ] && echo set || echo missing`.
3. Runpod tooling for Codex (optional, recommended). These are from Runpod's agent guide; the sign-in step is a human action:
   ```bash
   codex plugin marketplace add https://github.com/runpod/runpod-plugins-official.git
   codex plugin add runpod@runpod
   # fallback if plugins are unavailable: codex mcp add runpod --url https://mcp.runpod.io/   (opens OAuth)
   ```
   `runpodctl` must be **v2.4.0 or newer** (for `--model-reference`). Install it from the [GitHub releases](https://github.com/runpod/runpodctl/releases)
   (the Homebrew tap can lag), then run `runpodctl version`. Check `--help` before relying on any subcommand's syntax.
4. If you run in **Codex cloud** rather than on the user's Mac: there's no Docker and no console access, and secrets must be set up in the
   Codex environment settings. Do the code tasks in section 3 and leave section 4 to a local session.

---

## 2. Human-only prerequisites (deployment can't start without these)

Check each one with the command shown, report what's missing, and do the code tasks in section 3 while waiting.

| # | Owner | Task | How the agent checks it (without printing the secret) |
|---|---|---|---|
| H1 | User | Get the credit coupon from the recruiter. Runpod console → Billing → **Credit coupons** → redeem. | Ask the user. The balance shows in the console. |
| H2 | User | On Hugging Face, **accept the FLUX.1-dev license** at https://huggingface.co/black-forest-labs/FLUX.1-dev and create a **read** token. | `curl -s -o /dev/null -w "%{http_code}\n" -H "Authorization: Bearer $HF_TOKEN" https://huggingface.co/black-forest-labs/FLUX.1-dev/resolve/main/model_index.json` → `200` means OK; `401`/`403` means the license isn't accepted or the token is wrong |
| H3 | User | Create a Runpod API key (console → Settings → API Keys) and `export RUNPOD_API_KEY=...` in the shell the agent uses. | A read-only call such as listing endpoints with `runpodctl` or the MCP succeeds |
| H4 | User | Console → Settings → **Secrets**: add `hf_token` with the HF token value. | Not checkable by the agent. Ask. |
| H5 | User | Console → Settings → Connections: **connect GitHub** and grant access to `seacloud9/runpod-flux-serverless`. | Not checkable. Ask. |
| H6 | User | Sign in to the Runpod MCP in the agent (`/mcp` → runpod → Sign in), if you're using it. | MCP tools respond |

---

## 3. Code tasks to do now (no Runpod access needed)

Do these in order. One commit per task, with `make test` and `make check` green before each push.

### T1. CI on GitHub Actions
- Add `.github/workflows/ci.yml`: on push and pull request, Ubuntu, Python 3.12. Install with
  `pip install --extra-index-url https://download.pytorch.org/whl/cpu -r requirements-dev.txt` (the CPU torch wheel
  keeps the install small), then run the same env vars and pytest command as `make test`, plus `py_compile`.
  Lint the Dockerfile with `docker build --check --platform linux/amd64 .` (Docker is available on GitHub runners).
- Cache pip and `~/.cache/huggingface`.
- **Done when:** the workflow passes on GitHub (`gh run list --limit 1` shows success), and the README shows a CI badge.

### T2. Clearer startup logs when the cache misses
- In `src/model.py`, when `resolve_model_source()` falls through to `"hub"`, log at WARNING: whether
  `RUNPOD_HF_CACHE_ROOT` exists, the `models--*` folder names directly under it (names only, at most 20), and whether
  `HF_TOKEN` is set (**set or unset only**). This answers "why did it not use the cache?" from the worker logs.
- Add a test with `caplog` for the "cache root exists but the model is missing" case.
- **Done when:** the test passes, and no log line can contain a token value.

### T3. Benchmark mode in the client
- Extend `scripts/client.py` with `--repeat N` (run sequentially; the first run is labeled cold/first, the rest warm),
  printing a summary table of `delayTime`, `executionTime`, the handler's `timings.inference_s`, wall-clock time and
  `model.source`. Write the summary to `outputs/<target>/bench-<timestamp>.json`.
- Keep it standard-library only, and make it work against the local server (`make smoke` style) as well.
- **Done when:** `make serve` plus `client.py --local --repeat 3 ...` produces the table and JSON. Add a `make bench`
  target that takes `ENDPOINT_ID`.

### T4. Troubleshooting section in the README
- Add a short **Troubleshooting** table to `README.md`. Cover: build failure (where to see build logs: the endpoint's
  Builds tab); a job stuck `IN_QUEUE` (cache miss downloading about 58 GB, or no GPU of the chosen type available); worker crash loop
  (read the worker logs); HF `401`/`403`; out-of-memory errors; `524` from `/runsync`; `model.source` showing `hub`
  instead of `runpod-cache`.
- **Done when:** every row names the symptom, the likely cause and the fix. No made-up console paths: if you're
  unsure what a console label is called, say so.

### T5 (stretch, only after T1–T4). Optional S3 output
- If `BUCKET_ENDPOINT_URL` is set, upload the images with `runpod.serverless.utils.rp_upload` and return URLs instead of
  base64. Default behavior stays unchanged. Add tests with the upload mocked. Document it in the configuration table.

---

## 4. First deployment (needs H1–H5)

The endpoint is created **by the user in the console** (the GitHub integration is set up there). The agent then
verifies and measures it.

### D1. Create the endpoint (user, with the agent guiding)
Use the README's "Deploy on Runpod" table. In short: Import Git Repository → this repo, branch `main`,
`Dockerfile`; Queue; **48 GB GPU** (L40S / RTX 6000 Ada / A6000), and add one 80 GB type as a fallback for availability;
**Model** = `black-forest-labs/FLUX.1-dev`; env `HF_TOKEN={{ RUNPOD_SECRET_hf_token }}`; **allowed CUDA versions
12.8 and newer** (the base image needs CUDA 12.8); container disk 20 GB; **Max workers 1**, Active 0; FlashBoot on;
execution timeout 600 s.
- Suggested for the first deploy: also set `ALLOW_DOWNLOAD=0`. If the cache isn't used, the worker then fails fast
  with a clear message, instead of trying a 34 GB download onto a 20 GB disk.
- Record the endpoint ID in section 0, and in `AGENTS.md` if the user agrees (it's not a secret, but ask).

### D2. Watch the build
- The first build runs when the endpoint is created. Later builds need a **new GitHub release** (`gh release create vX.Y.Z --generate-notes`).
- If the build fails: get the log text from the user (console → endpoint → Builds), fix it, push, and create a release.
  Likely causes: `python3` or pip conflicts with the torch constraint.

### D3. First (cold) job
- `make invoke ENDPOINT_ID=$ENDPOINT_ID` (it uses `/run` and polls; **don't use `/runsync` for a cold call**).
  The first job can sit `IN_QUEUE` for many minutes while Runpod caches the ~58 GB repo onto the host. That's expected,
  and the download isn't billed. The client's timeout is 900 s. If it times out, keep polling the job ID rather than
  submitting again.
- **Done when:** the status is `COMPLETED`, an image is saved in `outputs/runpod/`, and the metadata shows
  `"source": "runpod-cache"` and `"device": "cuda"`. **Look at the image yourself:** it must clearly match the prompt.

### D4. Correctness checks on the live endpoint (counts toward the 30-job budget)
1. 3 warm jobs with the same settings: record timings (use T3's `--repeat`).
2. Same seed twice → identical image bytes (on the same GPU type; if the two jobs ran on different GPU types, note that and don't count it as a failure).
3. Invalid input (`{"width": 100}`) → job `FAILED` with the validation message, and the next valid job still succeeds.
4. `num_images: 4` at 1024×1024 → 4 images with consecutive seeds, and the response arrives fine.
5. One non-square size (e.g. 1024×768) and `output_format: "webp"`.
- **Done when:** every check has a recorded result (pass/fail plus the job ID).

### D5. If something fails
- Read the worker logs (MCP `stream-worker-logs`, or `runpodctl serverless logs <endpoint-id>`, after checking `--help`).
- `source` is `hub`, or "not found in … Runpod model cache": the Model field is missing or wrong, or the HF token/license is the problem (check H2/H4).
- Out of memory while loading: the GPU is too small. Ask the user before switching to an 80 GB GPU or setting `ENABLE_CPU_OFFLOAD=1`.
- The worker never starts: check the allowed CUDA versions (12.8+) and GPU availability. Ask before adding GPU types.

---

## 5. Results and documentation (after D3–D4)

### R1. Results section in the README
- Add `## Results` to `README.md`: 2–3 demo images (convert to **webp or jpeg under 300 KB each**, saved in `docs/images/`), each with
  its prompt, seed, size and steps; a timing table (cold `delayTime` and `executionTime`, warm `executionTime`, `inference_s`),
  plus the GPU type and date. Cost per image comes from the GPU's per-second price × execution time. Get the price
  from the Runpod pricing read (MCP or console), **not from memory**, and show the arithmetic.
- **Done when:** every number in the README comes from a recorded job (keep the JSON in `docs/results/`, with no secrets in it).

### R2. Update the verification table in AGENTS.md
- Mark "Image built", "Real FLUX.1-dev on a GPU" and "End-to-end on Runpod" with the date, GPU, job IDs and timings.

### R3. Remove anything provisional
- Replace "provisional" GPU and disk notes in the README with measured values (peak VRAM if you can get it from the logs; otherwise say it wasn't measured).

---

## 6. Submission preparation (the agent prepares, the user submits)

### S1. Secret scan
- `git log -p | grep -nE "hf_[A-Za-z0-9]{20,}|rpa_[A-Za-z0-9]{20,}"` must return nothing. If `gitleaks` is available, run
  `gitleaks detect` as well. Any hit: stop and tell the user. Don't rewrite history without asking.

### S2. Submission bundle (gitignored folder `submission/`)
- `git archive --format=zip -o submission/runpod-flux-serverless.zip HEAD`
- Copy the demo images and results JSON.
- `submission/NOTES.md`: about 150 words of paste-ready text for Ashby's **Notes** field: what was built, how to
  call it, where the results are, and the main design choice (model cache vs. baked image).
- **The user decides** how reviewers get access: make the repo public, add them as collaborators, or upload only the zip.

### S3. Cost wrap-up
- Confirm the endpoint has **Active workers = 0** (it costs nothing while idle). Report every Runpod resource this project
  created and its state. Ask the user whether to keep the endpoint for a live demo or delete it. **Don't delete it on your own.**

---

## 6a. After submission: cleanup plan

Agreed with the user on 2026-12-03: keep everything until the reviewers are finished (they may want a live demo),
then clean up. Until then the endpoint sits at **Active 0 / Max 1**, so it costs nothing while idle. Don't start
cleanup until the user says the review is done. Every deletion below needs the user's go-ahead at that time.

| # | Owner | Step | How | Done when |
|---|---|---|---|---|
| C1 | Agent | Confirm nothing is running | `GET /v2/pxrm4gh7hb49kc/health` | 0 in queue, 0 in progress, 0 running |
| C2 | User | Record the final spend | Runpod console → Billing (the agent can read it if the Runpod MCP is signed in) | Total added to the progress log |
| C3 | User, or agent with approval | Delete endpoint `pxrm4gh7hb49kc` | Console → Serverless → the endpoint → Manage → Delete (or the Runpod MCP / `runpodctl`) | Endpoint gone from the list; `/health` no longer answers. This also stops builds from GitHub pushes and releases |
| C4 | User | Delete the endpoint's template if one remains | Console → My Templates: look for one named after the endpoint | No template left from this project |
| C5 | User | Revoke the `flux-demo` Runpod API key | Console → Settings → API Keys | A `/health` call with the old key returns `401` |
| C6 | User | Remove the Hugging Face token | Delete the `hf_token` secret (Console → Settings → Secrets), then revoke the read token at huggingface.co → Settings → Access Tokens | Neither exists |
| C7 | User | Remove Runpod's GitHub access if it's no longer needed | Console → Settings → Connections, and on GitHub the Runpod app under Settings → Applications | Runpod no longer lists the repo |
| C8 | User | Close reviewer access after the decision | GitHub repo → Settings → Collaborators → remove; optionally Settings → Archive to keep the repo read-only. Don't delete it: it's the record of the work | Only the owner has access |
| C9 | Agent | Mark the endpoint as retired in the docs | README and AGENTS.md: "The endpoint ran v0.2.1 until <date>"; results stay in `docs/results/`. Commit and push (no release) | No doc claims a live endpoint |
| C10 | Agent | Local cleanup | Delete `.env` (after C5), `make clean`, remove `submission/` once submitted, and remove the scan images: `docker image rm zricethezav/gitleaks:latest aquasec/trivy:0.69.3 busybox:1.36` | `git status` clean, nothing secret on disk |

No Pods, network volumes or other templates were created for this project, so nothing else should need removing.
If C1–C10 turn up anything else, list it for the user instead of deleting it.

## 7. Stop and ask the user when

- Anything in section 0 is marked ❌, or the approved budget would be exceeded.
- A human-only prerequisite (H1–H6) is missing. Report exactly which one, and keep working on section 3 tasks.
- You would have to change a decision recorded in `AGENTS.md` (model, weight delivery, build route, endpoint type).
- Output quality looks wrong (images don't match the prompt), even though the job reports `COMPLETED`.
- A secret appears anywhere in output, logs or git history.

## 8. Progress log (append as you go)

| Date | Task | Result | Notes / job IDs |
|---|---|---|---|
| 2026-12-03 | Scaffold, local tests, push | ✅ | commit `15095c5` |
| 2026-12-03 | T1: GitHub CI + badge | ✅ | `c78ceea`; CI run 47169123989 passed |
| 2026-12-03 | T2: cache-miss diagnostics | ✅ | `2c60e95`; 27 tests; token values excluded from logs |
| 2026-12-03 | T3: sequential benchmark client | ✅ | `3affc7f`; SDK server on :8017, three completed local jobs; `outputs/local/bench-20261203-100252-129749000.json` |
| 2026-12-03 | T4: troubleshooting + handoff review | ✅ | Seven symptom/cause/fix rows; aligned Max workers 1 and first-deploy `ALLOW_DOWNLOAD=0`; non-square test stays within authorization |
| 2026-12-03 | Deployment prerequisites | Waiting | Credits confirmed by user; `hf_token` secret not yet configured; API access and endpoint unverified; 0 live jobs submitted |
| 2026-12-03 | Budget guidance | Recorded | User reports $100 available and requests conservative use; agent working ceiling $10 for initial deployment/tests |
| 2026-12-03 | Hugging Face secret | Confirmed by user | Read token created and Runpod `hf_token` saved; actual model access remains untested |
| 2026-12-03 | Runpod MCP OAuth | ✅ authenticated | Added hosted `runpod` connection; CLI reports successful login and enabled OAuth; tools not yet exposed to current conversation |
| 2026-12-03 | Session verification | ✅ MCP access and local checks | MCP lists 0 endpoints; 27 tests and both Dockerfile checks passed; latest CI run 47170965611 passed; 0 live jobs submitted; D1 console creation remains next |
| 2026-12-03 | D1/D2: initial deployment | Build in progress | User created `pxrm4gh7hb49kc`; approved CUDA 12.8+, disk 20 GB, max 1, FlashBoot on; verified by read-back; min 0; first build `7cfcb82e-0585-4c40-82a2-084d5e378b1c` BUILDING; local 27 tests and Dockerfile checks passed again |
| 2026-12-03 | D2: build failure | Waiting for build log excerpt | Build FAILED at 18:31:12 UTC; generic Docker exit 1 only; user asked for failing step from Builds tab; health shows 0 jobs and 0 workers; no live test results yet |
| 2026-12-03 | D2: Debian package conflict fix | Locally verified | User log identifies cryptography 41.0.7 missing RECORD; worker dependencies moved into a system-site-packages venv; 27 tests and both Dockerfile checks pass; disposable Ubuntu container reproduces failure and proves venv fix preserves system package |
| 2026-12-03 | D2: rebuild | BUILDING | Fix `c4d33ce`; published v0.1.0; build `a0eeaea1-8373-48bd-aa4e-d92293738fd7`; docs push `611a584` also queued a build (subsequently CANCELLED); hold further pushes during live tests |
| 2026-12-03 | D2/D3: built image, startup blocker | Image built; no generated image | Rebuild COMPLETED 18:43:05 UTC; first job `c7401839-d3e3-4c62-b46b-437f5724ad1d-u1` queued; PRO 6000 Blackwell MIG 48GB in US-WA-1 passes hardware checks, then HF 401; logs show no cache and HF_TOKEN unset; awaiting approval for cancel/env changes and user console Model configuration |
| 2026-12-03 | Endpoint HF_TOKEN wiring | Saved and read-back verified | User approved; HF_TOKEN references existing hf_token secret; version 4; workers picked up version 4; first job still IN_QUEUE; fresh worker-log API calls time out; model loading and full live tests remain unverified |
| 2026-12-03 | Live verification after token wiring | Token reaches worker; disk blocker | Worker `o6lby37polrmdg` logs HF_TOKEN=set, cache root absent, Hub download starts, then no space left at 18:57:32 UTC; job still queued; no images; requested approval to cancel/disable fallback and user console Model configuration |
| 2026-12-03 | Disable fallback downloads | Saved and read-back verified | User requested no downloads; set ALLOW_DOWNLOAD=0 with HF_TOKEN reference preserved; endpoint version 5; managed cache still needs console Model configuration; CLI absent and API key missing |

| 2026-12-03 | D3–D4, R1–R3: live verification | Passed | 8 jobs, 7 completed and 1 expected validation failure; 10 images; cached CUDA/bf16 generation, three repeats, identical seeds, recovery, four-image batch and WebP passed; README results and 3 previews added; min workers 0; see docs/results/2026-12-03-live-verification.json |
| 2026-12-03 | Review: API usage, tests, lint, UI | Local only, uncommitted | Checked handler/SDK usage against Runpod docs and SDK 2.4.1 source; added pixel budget (≤4,194,304 px per request), finite-number check, `TORCH_DTYPE` validation, `zip(strict=True)`; client retries + `--job-id` resume + `--quality`; browser UI (`make ui` / `make ui-local`); ruff in `make check` and CI; 87 tests pass; local UI video recorded. Worker changes not yet built on Runpod; 0 live jobs sent |
| 2026-12-03 | Live UI demo (user approved, user-provided key in gitignored `.env`) | Passed | 6 jobs on image `c4d33ce`: 5 completed, 1 intended worker-validation FAILED (`fc82c751-7699-4e0a-994c-ff818024850b-u2`), plus 1 pixel-budget request refused locally; seed-42 SHA-256 identical to the first session across workers; execution 105.0 s ≈ $0.055; health after: 0 queued/in progress/running; evidence `docs/results/2026-12-03-ui-demo.json`; video `outputs/video/flux-live-demo.mp4` (gitignored); 14 of 30 jobs used |
| 2026-12-03 | Pre-share polish + security scan | Passed | Reviewer guide in README, CHANGELOG (Keep a Changelog/SemVer), SECURITY.md; compressed demo video in `docs/demo/`; gitleaks history+tree clean, bandit clean after http(s)-only `--local`, pip-audit: torch 2.9.1 advisories (base image) assessed as not reachable, upgrade is a follow-up; 103 tests; semantic commits |
| 2026-12-03 | Release v0.2.0 + live check | Passed | `c637bf4` released 00:23:43Z (UTC 12-04); new workers from ~00:34Z; 4 jobs: two probes return the pixel-budget error, seed-42 PNG and 2-image seed-7 batch byte-identical to v0.1.0; execution 53.4 s ≈ $0.028; 18 of 30 jobs used; health after: 0 queued/running; `docs/results/2026-12-03-v0.2.0-verification.json` |
| 2026-12-03 | Extra scans, CI hardening, submission bundle | Done | Trivy config: root user and no HEALTHCHECK (accepted, documented); zizmor: checkout `persist-credentials: false`, actions pinned to SHAs, pedantic clean; `submission/` zip + `NOTES.md` rebuilt from the final commit |
| 2026-12-03 | No-warnings pass + release v0.2.1 | Passed | Fresh-clone run of every documented command: fixed transformers' torchvision warning (dev pin `torchvision==0.24.1`, as in the base image), the off-Runpod cache-miss WARNING (now INFO unless deployed), `make setup` rerun error, CI Node 20 deprecation (actions on Node 24 releases) and checkout's git hint; added `worker_version`; 106 tests; `f3ae969` released 02:07:16Z, job `ed022fa3-a0b1-4f7c-94d2-202ec6a7bf95-u1` reports 0.2.1, seed-42 bytes unchanged; 19 of 30 jobs used; cleanup plan agreed (section 6a) |
| 2026-12-04 | Findings report + recordings in the repo | Done | `docs/findings-report.pdf` (17 pages: synopsis, then details and a job index; numbers read from `docs/results/`); `docs/demo/flux-live-demo.mp4` replaced by the original 1440×960 recording and `docs/demo/ui-demo-local.mp4` added, both checked frame by frame for secrets; health before: 0 queued/in progress/running; no jobs sent |
