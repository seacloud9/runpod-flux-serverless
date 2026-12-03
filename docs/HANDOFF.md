# Handoff: next steps for the coding agent

This is the work plan for an agent (Codex) taking over this repo. Read [`AGENTS.md`](../AGENTS.md) first: it has
the decisions already made, the commands, and the rules on secrets and cost. This file says **what to do next, in
order**, how to know each task is done, and when to stop and ask the user.

**Goal:** a working FLUX.1-dev endpoint on Runpod Serverless, shown working with real generated images, plus clear
documentation, submitted for the Runpod take-home. Work started 2026-12-03 and the assignment allows 3 days.

**Where things stand (2026-12-03):** T1–T4 are implemented and pushed to the private repo
`seacloud9/runpod-flux-serverless`. Local verification: 27 tests, both Dockerfile checks, and three sequential
benchmark jobs through the SDK local server. GitHub CI passed for T1–T4
([run 47169533683](https://github.com/seacloud9/runpod-flux-serverless/actions/runs/47169533683), commit
`7006aea`); check the latest workflow before deploying. **Not yet done:** image build, real FLUX.1-dev on a GPU, or any Runpod job.

**Current prerequisites:** the user confirms the Hugging Face token was created and saved in Runpod as
`hf_token` (H4 complete by user report). Model download access has not yet been tested. This agent shell
still has no `RUNPOD_API_KEY`, `HF_TOKEN` or `ENDPOINT_ID`. Runpod MCP is authenticated and its tools work.
GitHub import is verified by the endpoint's build record. Model cache and runtime environment configuration
are not exposed by the current endpoint read and remain unverified. No live jobs have been submitted.

**Session verification (2026-12-03):** Runpod MCP is now available and authenticated: `list-endpoints`
returned no endpoints (complete list, no next page). All 27 local tests and both Dockerfile checks passed again.
Latest GitHub CI passed for commit `e53198f`
([run 47170965611](https://github.com/seacloud9/runpod-flux-serverless/actions/runs/47170965611)).
The shell still has no `RUNPOD_API_KEY`, `HF_TOKEN` or `ENDPOINT_ID`; MCP provides authenticated infrastructure access.

**Live deployment rebuild (2026-12-03):** user created endpoint `pxrm4gh7hb49kc`
(`runpod-flux-serverless`) through GitHub import. Initial build
`7cfcb82e-0585-4c40-82a2-084d5e378b1c` for commit `77d287e` FAILED at 18:31:12 UTC.
User supplied the build log: pip could not uninstall Debian-owned `cryptography 41.0.7` (missing RECORD).
Dockerfile now installs into `/opt/venv` with `--system-site-packages`, preserving base CUDA torch and
its version constraint. A build-time import check covers torch, cryptography, Runpod and FluxPipeline.
All 27 tests and both Dockerfile checks passed. A disposable Ubuntu 24.04 container reproduced the exact
failure, then installed cryptography 51.0.0 in the venv while system cryptography stayed 41.0.7.
Do not submit jobs before a successful rebuild.
User explicitly approved updating CUDA minimum to 12.8, disk to 20 GB, max workers to 1,
and FlashBoot on; fresh endpoint read confirms all four, with active/min workers still 0.
GPU selection remains the user's `ADA_48_PRO` pool with L40, L40S and RTX 6000 Ada excluded
(the catalog's remaining type is PRO 6000 Blackwell MIG 48GB). Catalog serverless rate: $1.89/worker-hour.
The user requested the full live tests within the existing 30-job/$10 limits. No jobs submitted yet.

**Next steps:** push the verified fix and create one GitHub release to trigger a rebuild.
After a successful build, continue D3–D4 on
the existing endpoint. The initial working ceiling is $10 out of $100 available credit; section 0 still
requires approval for additional resource changes. Never paste tokens or authorization callback URLs into chat.
No release has been created. T5 remains optional.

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
