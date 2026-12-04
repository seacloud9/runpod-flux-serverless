# FLUX.1-dev on Runpod Serverless

[![CI](https://github.com/seacloud9/runpod-flux-serverless/actions/workflows/ci.yml/badge.svg)](https://github.com/seacloud9/runpod-flux-serverless/actions/workflows/ci.yml)

A queue-based Runpod Serverless worker that turns a text prompt into an image using
[black-forest-labs/FLUX.1-dev](https://huggingface.co/black-forest-labs/FLUX.1-dev) through 🤗 diffusers.

- **`src/handler.py`**: the Serverless handler. It validates the request, runs `FluxPipeline`, and returns base64 images.
- **`Dockerfile`**: a worker image containing the handler and dependencies. Runpod's model cache provides the weights; the built image size was not measured.
- **`Dockerfile.baked`**: an optional variant with the 34 GB of weights inside the image.
- **`scripts/ui.py`**: a browser UI for trying the endpoint without curl (see [Browser UI](#browser-ui)).
- **Local dev loop**: runs on a Mac with no GPU, using a 1.3 MB test checkpoint.

```
client ──POST /run──▶ Runpod queue ──▶ worker (this image)
                                         │  src/handler.py
                                         │  FluxPipeline  ◀── /runpod-volume/huggingface-cache  (endpoint "Model" setting)
client ◀─GET /status── {"images":[{"image":"<base64 PNG>","seed":42}], ...}
```

## For reviewers

| Assignment item | Where to look |
|---|---|
| `handler.py` serving the model | [src/handler.py](src/handler.py): validation in [src/schema.py](src/schema.py), weight lookup and loading in [src/model.py](src/model.py) |
| Docker image | [Dockerfile](Dockerfile) (slim; weights from Runpod's model cache) and [Dockerfile.baked](Dockerfile.baked) (weights inside) |
| Deployed endpoint, text in → image out | [Results](#results): GPU, timings, cost, job IDs in [docs/results/](docs/results/) |
| Findings report (PDF) | [docs/findings-report.pdf](docs/findings-report.pdf): a one-page synopsis, then the details: architecture, deployment timeline, live results, edge cases, releases, tests, security, platform observations, cost, and an index of every live job |
| Demonstration | Two screen recordings. [docs/demo/flux-live-demo.mp4](docs/demo/flux-live-demo.mp4) (2:08): the live endpoint through the browser UI, covering edge cases; written up in [Live UI demo](#live-ui-demo-edge-cases-2026-12-03). [docs/demo/ui-demo-local.mp4](docs/demo/ui-demo-local.mp4) (0:50): the same UI against the local server and tiny test model, no GPU needed |
| Code and configuration used | [Deploy on Runpod](#deploy-on-runpod) (endpoint settings), [Configuration](#configuration) (environment variables) |
| Design choices and trade-offs | [Design notes](#design-notes), [Troubleshooting](#troubleshooting), [CHANGELOG.md](CHANGELOG.md), [SECURITY.md](SECURITY.md) |

To check the code without a GPU or an account: `make setup && make test` runs 106 tests in about 6 seconds,
including the real handler on a 1.3 MB test model. `make check` adds ruff and both Dockerfile lints. Calling the
deployed endpoint needs an API key from the account that owns it; to run your own, follow
[Deploy on Runpod](#deploy-on-runpod).

The endpoint runs release `v0.2.1` (commit `f3ae969`), checked live after its Runpod build: every response reports
`worker_version`. The earlier results below came from `v0.1.0` (`c4d33ce`); v0.2.0 and v0.2.1 reproduce those images
byte for byte ([release checks](#release-checks-2026-12-03)). Changes by version: [CHANGELOG.md](CHANGELOG.md).
Later commits on `main` change only docs and CI; the files that make up the worker image are unchanged since `f3ae969`.
The endpoint scales to zero (0 active workers), so it costs nothing while idle. It stays up until the review is
finished and is then removed with its API key and secrets ([cleanup plan](docs/HANDOFF.md#6a-after-submission-cleanup-plan)).

## API

**Request** (`input` fields; only `prompt` is required):

| Field | Type | Default | Range / notes |
|---|---|---|---|
| `prompt` | string | required | up to 4000 characters |
| `width`, `height` | int | 1024 | 256–2048, multiple of 16 |
| `num_inference_steps` | int | 28 | 1–100 |
| `guidance_scale` | float | 3.5 | 0–20 |
| `seed` | int \| null | random | 0–2³²−1; the seed used is always returned |
| `num_images` | int | 1 | 1–4 (seeds `seed`, `seed+1`, …) |
| `max_sequence_length` | int | 512 | 1–512 (T5 prompt tokens) |
| `output_format` | string | `png` | `png`, `jpeg`, `webp` |
| `quality` | int | 90 | 1–100 (jpeg/webp) |

One more limit: `width × height × num_images` must be at most 4,194,304 pixels, which allows four 1024×1024 images
or one 2048×2048 image. Four 1024×1024 images took 70 s on the verified GPU, and attention cost grows faster than
pixel count, so larger batches risk the 600 s execution timeout and very large base64 responses.

**Response** (`output`):

```json
{
  "images": [{"image": "<base64>", "seed": 42}],
  "mime_type": "image/png",
  "parameters": {"prompt": "...", "width": 1024, "height": 1024, "num_inference_steps": 28, "...": "..."},
  "model": {"id": "black-forest-labs/FLUX.1-dev", "revision": "main", "source": "runpod-cache",
            "device": "cuda", "dtype": "bfloat16", "cpu_offload": false},
  "timings": {"inference_s": 16.9},
  "worker_version": "0.2.1"
}
```

**Errors.** Unknown fields and invalid values fail the job with one message that lists every problem:

```json
{"id": "<job-id>", "status": "FAILED", "error": "Invalid input: unknown input field(s): steps; width must be a multiple of 16"}
```

The worker keeps serving after a validation failure. Any other exception also ends the job as `FAILED`; the Runpod
SDK then puts a JSON string with `error_type`, `error_message` and the traceback in `error`. A GPU out-of-memory
error returns a readable message and asks Runpod to replace the worker (`refresh_worker`).

## Deploy on Runpod

**Before you start**

- A Runpod account with credit.
- A Hugging Face account that has **accepted the FLUX.1-dev license** on the [model page](https://huggingface.co/black-forest-labs/FLUX.1-dev), and a **read** [access token](https://huggingface.co/settings/tokens). The model is gated.

**Steps** (Runpod console, using the GitHub integration):

1. **Settings → Secrets:** add a secret named `hf_token` holding your Hugging Face token.
2. **Serverless → New Endpoint → Import Git Repository:** connect GitHub, then pick this repo, branch `main` and Dockerfile `Dockerfile`.
3. **Configure the endpoint:**

   | Setting | Value |
   |---|---|
   | Endpoint type | Queue |
   | GPU | Verified on PRO 6000 Blackwell MIG 48 GB, bf16, no CPU offload, including four images at 1024×1024. Peak VRAM was not measured. |
   | Model (cached model) | `black-forest-labs/FLUX.1-dev` |
   | Environment variables | `HF_TOKEN` = `{{ RUNPOD_SECRET_hf_token }}`; `ALLOW_DOWNLOAD=0` to require the managed cache |
   | Allowed CUDA versions | 12.8 and newer (the base image is built on CUDA 12.8.1) |
   | Container disk | 20 GB, verified with managed model cache; insufficient for downloading FLUX weights locally |
   | Workers | Max 1, Active 0. Turn on FlashBoot. |
   | Execution timeout | 600 s |

4. **Deploy.** The first build and first worker start take a while. Runpod caches the model before the worker starts, and you aren't billed for that download time. Wait until **Workers** shows one ready, or just send a job, which waits in the queue.
5. **Redeploy after code changes** by bumping `src/version.py`, adding a CHANGELOG entry and publishing a new **GitHub release**. Check the endpoint's Builds tab, or send one job: `worker_version` in the response shows the release that served it. This project's integration also queued a build after a push to `main` on 2026-12-03; avoid pushing during live measurements.

For an existing endpoint, use **Manage → Edit Endpoint → Model** to attach the cached model.
After saving in the console, verify that both environment variables above are still present: a console
save during this deployment dropped `ALLOW_DOWNLOAD=0`, which was restored before the successful tests.

> CPU offload (`ENABLE_CPU_OFFLOAD=1`) is an option for 24 GB GPUs (RTX 4090, L4),
> but its memory use and speed have not been measured in this project. Start with a 48 GB GPU.

## Call the endpoint

Use the async route. A cold start (pulling the image and loading 34 GB into the GPU) can take longer than
the ~100 s limit on `/runsync`.

```bash
export RUNPOD_API_KEY=...   ENDPOINT_ID=...

# Submit
curl -s -X POST "https://api.runpod.ai/v2/$ENDPOINT_ID/run" \
  -H "Authorization: Bearer $RUNPOD_API_KEY" -H "Content-Type: application/json" \
  -d '{"input": {"prompt": "A cozy cabin in a snowy pine forest at dusk", "seed": 42}}'
# -> {"id": "<job-id>", "status": "IN_QUEUE"}

# Poll, then decode the image
curl -s "https://api.runpod.ai/v2/$ENDPOINT_ID/status/<job-id>" -H "Authorization: Bearer $RUNPOD_API_KEY" \
  | jq -r '.output.images[0].image' | base64 --decode > cabin.png
```

Runpod keeps a `/run` job's result available from `/status` for 30 minutes after it completes.

Or use the bundled client, which submits, polls, and saves images and metadata to `outputs/runpod/`:

```bash
make invoke ENDPOINT_ID=$ENDPOINT_ID PROMPT="A cozy cabin in a snowy pine forest at dusk"
# or: .venv/bin/python scripts/client.py --endpoint-id $ENDPOINT_ID "your prompt" --seed 42 --steps 28

# If the client gives up waiting, the job keeps running. Resume it instead of submitting again:
.venv/bin/python scripts/client.py --endpoint-id $ENDPOINT_ID --job-id <job-id>
```

While polling, the client retries rate limits (`429`), server errors and network errors. It retries a submission
only on `429`: after a `5xx` the job may already exist, and a retry could run it twice. The `make` targets also read
`RUNPOD_API_KEY` and `ENDPOINT_ID` from a gitignored `.env` file (see `.env.example`).

### Browser UI

```bash
make ui ENDPOINT_ID=$ENDPOINT_ID    # then open http://127.0.0.1:7860
```

One page with the prompt, size presets, steps, guidance, seed, image count and output format. While a job waits it
shows the status (`IN_QUEUE`, `IN_PROGRESS`, …) and elapsed time; when the job finishes it shows the images with
their seeds, the queue delay, execution and inference times, the model source, and where the files were saved
(`outputs/ui/`). It also shows the exact request body and an equivalent `curl` command, and can cancel a queued job.

For checking behavior, not just trying prompts:
- Each image shows its **SHA-256**, and the **session log** lists every request with status, seeds, hashes, queue
  delay, execution and inference time, and worker ID. A repeated hash is marked (`= #1`), which makes same-seed
  reproducibility visible.
- The request JSON is **editable**. Tick *Skip the local schema check* to send invalid input straight to the worker
  and see its own validation. A cost guard still refuses anything above the pixel budget, because an older deployed
  worker might not enforce it.

`scripts/ui.py` is a small standard-library server bound to `127.0.0.1`. It forwards `/run`, `/status` and `/cancel`
to the endpoint, and `RUNPOD_API_KEY` stays in that process: the page never receives it. Each request is checked
with the worker's own schema first, so an invalid request doesn't spend a job. It also refuses requests from other
sites and other host names. To try it without a GPU, run `make serve` in one terminal and `make ui-local` in another;
the tiny test model returns noise images.

Benchmark sequential calls (first labeled `cold/first`, then `warm`; the labels do not prove worker temperature):

```bash
make bench ENDPOINT_ID=$ENDPOINT_ID REPEAT=4
# Local server:
.venv/bin/python scripts/client.py --local http://localhost:8000 "a red fox" --width 64 --height 64 --steps 2 --seed 42 --repeat 3 --out-dir outputs/local
```

The table reports queue delay, execution, inference and client wall time in seconds, plus the model source.
`bench-<timestamp>.json` records each job ID and metadata path; API `delayTime` and `executionTime` remain
in milliseconds in JSON. Missing simulator timings appear as `n/a`.

## Results

Verified on **2026-12-03** using endpoint `pxrm4gh7hb49kc`, image commit `c4d33ce`, and a
**NVIDIA RTX PRO 6000 Blackwell Server Edition MIG 2g.48gb** in **US-WA-1**.
Every successful response reports `source=runpod-cache`, `device=cuda`, `dtype=bfloat16`, and
`cpu_offload=false`. The resolved model revision is `45d95c497444bbaebe766e1528792fc9158c0c3a`.
The handler loaded the cached model in 9.3 seconds according to its startup log; peak VRAM was not measured.

![Cabin in snowy pines](docs/images/cabin.webp)

Prompt: “A cozy cabin in a snowy pine forest at dusk, warm light in the windows, photorealistic”.
Seed **42**, **1024×1024**, **28 steps**. Original response: PNG; preview compressed to WebP.

![Fox sitting in snow](docs/images/fox.webp)

Prompt: “A red fox sitting in fresh snow beneath a pine tree, soft winter morning light, wildlife photography”.
Seed **7**, **1024×1024**, **28 steps**. Original response: PNG; preview compressed to WebP.

![Fox on a snowy ridge at sunrise](docs/images/fox-landscape.webp)

Prompt: “A red fox standing on a snowy ridge overlooking a pine forest at sunrise, cinematic wildlife photograph”.
Seed **21**, **1024×768**, **28 steps**, WebP response. All three previews were visually inspected
and are under 300 KB. Full-resolution originals remain in gitignored `outputs/runpod/`.

| Request | Queue delay (s) | Execution (s) | Inference (s) |
|---|---:|---:|---:|
| First successful job | 1827.012 | 18.080 | 17.483 |
| Repeat 1 | 0.743 | 17.849 | 17.023 |
| Repeat 2 | 0.022 | 17.878 | 16.926 |
| Repeat 3 | 0.019 | 17.615 | 16.939 |
| Four-image batch, 1024×1024 each | 2.344 | 70.205 | 67.683 |
| Non-square WebP, 1024×768 | 2.256 | 12.899 | 12.707 |

The first job remained queued through the earlier token/cache configuration failures; its delay is
**not a clean cold-start measurement**. The three repeat calls used the same worker. Their mean
execution time is **17.781 seconds**. A clean cold-start benchmark remains unmeasured.

Live correctness checks passed: identical PNG bytes for seed 42 across four calls on the same worker;
invalid width 100 returned `FAILED` with the validation message; the next valid job completed on that
worker; a four-image request returned four decoded 1024×1024 PNGs with seeds 100–103; and the non-square
response decoded as a 1024×768 WebP. In total: **8 jobs, 7 completed, 1 expected validation failure,
10 images**. Job IDs, response metadata, and checks are recorded in
[the verification summary](docs/results/2026-12-03-live-verification.json) and adjacent JSON files.

The live Runpod GPU catalog returned **$1.89/hour** for this GPU class. Execution-only estimate per
warm 1024×1024 image: **$1.89 ÷ 3600 × 17.780667 = $0.009335**. Startup and idle charges are excluded;
this is not an invoice total. The endpoint billing read had no posted records at verification time.
See [pricing evidence](docs/results/2026-12-03-pricing.json). Active/min workers remains **0**, max **1**;
no test jobs remain queued or in progress. The health read reports zero unhealthy workers, while the
worker-list read retains two older unhealthy entries whose system logs show container stops/removals.

### Live UI demo: edge cases, 2026-12-03

A second session drove the [browser UI](#browser-ui) against the same endpoint and image (`c4d33ce`), recorded with
Playwright. Six jobs were sent: five completed and one failed as intended; a seventh request was refused before
submission. Every completed job reports `runpod-cache`, `cuda`, `bfloat16`, revision `45d95c497444`.

![Browser UI showing a 1024×768 WebP result with timings and model metadata](docs/images/ui-result.webp)

![Session log: seven requests with status, seeds, SHA-256, timings and worker IDs](docs/images/ui-session-log.webp)

| # | Edge case | Result |
|---|---|---|
| 1–2 | Same request and seed twice | Byte-identical PNGs, SHA-256 `cce6c843c099…`. It is also identical to the seed-42 PNG from the first verification session, which ran on a different worker (`8lpzv0hg3l1lab`, today `aezvt8bcp71fdk`). |
| 3 | `num_images: 2` from seed 7 | Two distinct 1024×1024 images, seeds 7 and 8; execution 36.4 s |
| 4 | 1024×768, `output_format: "webp"` | Decodes as a 1024×768 WebP |
| 5 | Four 2048×2048 images | Refused by the UI with the worker's schema (pixel budget); no job created |
| 6 | Raw JSON `{"width": 1000, "steps": 20}`, local check skipped | Worker returned `FAILED` in 0.55 s listing both problems (unknown field, width not a multiple of 16) |
| 7 | Valid job right after #6 | Completed on the same worker as #6 |

Warm execution times were 14.6–18.2 s per image, matching the first session. Queue delays ranged from 0.7 s to
21.1 s. The 17–21 s delays (job #1, and job #3, which ran on a second worker `ardx5myma962iz`) are consistent
with a worker starting or resuming after the idle timeout; max workers is 1, so jobs never ran in parallel. Total
execution was 105.0 s, about **$0.055** at the $1.89/hour catalog rate (execution only). Job IDs, timings, workers and
full hashes: [docs/results/2026-12-03-ui-demo.json](docs/results/2026-12-03-ui-demo.json).

### Release checks, 2026-12-03

#### v0.2.0

Release `v0.2.0` added the pixel budget and the worker fixes listed in the [changelog](CHANGELOG.md). After the GitHub
release, Runpod built it and rolled out new workers about 10 minutes later. Four jobs checked the new image:

| Check | Job | Result |
|---|---|---|
| New code is live | `f9400ee2…-u2`, `24801f77…-u1` | A request with 0 steps and 2048×2048×2 fails in 0.07 s with both errors, including the pixel budget that v0.1.0 doesn't have |
| Same seed, same bytes across releases | `85c46abc…-u2` | Seed-42 cabin PNG SHA-256 `cce6c843c099…`, identical to every v0.1.0 run; execution 17.9 s |
| Two-image batch (seed pairing now uses `zip(strict=True)`) | `8d41fd5e…-u1` | Seeds 7 and 8, both PNGs byte-identical to the v0.1.0 batch; execution 35.3 s |

Every completed job reports `runpod-cache`, `cuda`, `bfloat16` and revision `45d95c497444`. The two probes ran on the
first new worker; the generating worker started after the old workers were gone, so it also runs the new image (inferred
from health reads, not probed). Total execution 53.4 s, about **$0.028** at the catalog rate. Details:
[docs/results/2026-12-03-v0.2.0-verification.json](docs/results/2026-12-03-v0.2.0-verification.json).

#### v0.2.1

Release `v0.2.1` added `worker_version` to every response and removed the warnings from local runs and CI. One job
checked it: `ed022fa3…-u1`, the seed-42 cabin, reported `worker_version: "0.2.1"` (a field older builds don't have)
and the same SHA-256 `cce6c843c099…` as v0.1.0 and v0.2.0. Execution 17.9 s; the 34.7 s queue delay was the new
worker starting. Details: [docs/results/2026-12-03-v0.2.1-verification.json](docs/results/2026-12-03-v0.2.1-verification.json).

## Run locally

You need [uv](https://docs.astral.sh/uv/) and `make`. No GPU, Docker or Hugging Face token required.

```bash
make setup    # Python 3.12 venv with the same pinned dependencies as the image
make test     # unit tests, plus the real handler against the tiny model
make serve    # Runpod's local API server on :8000 (/run, /runsync, /status, docs at /docs)
make smoke    # in a second terminal: send a job to it, image lands in outputs/local/
make ui-local # or open the browser UI against it on http://127.0.0.1:7860
make check    # py_compile, ruff (rules in ruff.toml) and a lint of both Dockerfiles; CI runs the same
```

The tests cover input validation (bounds, types, the pixel budget), weight lookup in the cache layout, the handler
on the tiny model, and the handler run through the Runpod SDK's own job runner. That last group checks how the SDK
turns an `error` return into a `FAILED` job and `refresh_worker` into a worker restart. The client and UI are tested
against a fake Runpod API on localhost: retries, resuming a job, saving files, and keeping the API key out of the page.

Locally the worker loads [`hf-internal-testing/tiny-flux-pipe`](https://huggingface.co/hf-internal-testing/tiny-flux-pipe),
which runs the same `FluxPipeline` code with tiny random weights. Locally you test the handler, the request and
response format, seeding and encoding. Its images are noise, not real FLUX output.

## Configuration

| Variable | Default | Purpose |
|---|---|---|
| `MODEL_ID` | `black-forest-labs/FLUX.1-dev` | Hugging Face repo to load. Must match the endpoint's Model setting. |
| `MODEL_REVISION` | `main` | Branch, tag or commit to load |
| `MODEL_PATH` | *(unset)* | Load from this local directory instead (set by `Dockerfile.baked`) |
| `HF_TOKEN` | *(unset)* | Needed for gated repos, both for the cache and for the download fallback |
| `ALLOW_DOWNLOAD` | `1` | `0` = fail fast if the weights aren't cached or baked in |
| `ENABLE_CPU_OFFLOAD` | `0` | `1` = fit on 24 GB GPUs (slower) |
| `DEVICE`, `TORCH_DTYPE` | auto | Override `cuda`/`mps`/`cpu`, and `bfloat16`/`float16`/`float32` (other values fail at startup) |
| `RUNPOD_HF_CACHE_ROOT` | `/runpod-volume/huggingface-cache/hub` | Where Runpod's model cache appears |
| `MIN_IMAGE_SIDE` | 256 | Lower bound on width/height (the local tiny model uses 32) |

The worker looks for weights in this order: `MODEL_PATH` → Runpod model cache (it matches `refs/<revision>` and
never guesses between snapshots) → download from Hugging Face into `HF_HOME`.

## Design notes

- **Runpod's model cache instead of a baked image.** FLUX.1-dev needs about 34 GB of weights. Baking them
  adds that weight payload to the image, increasing build and pull time. With the endpoint's
  **Model** setting, Runpod puts the weights on the host before the worker starts, without billing the download,
  and the image stays small enough to build with Runpod's GitHub integration. `Dockerfile.baked` is the
  self-contained alternative. It uses a BuildKit secret so the Hugging Face token never lands in a layer.
- **The cache downloads the whole repo.** The FLUX.1-dev repo is about 58 GB because it also ships single-file
  checkpoints that diffusers doesn't use. Runpod's cache downloads the whole repo; `Dockerfile.baked` downloads only
  the diffusers parts.
- **Queue endpoint, not load-balanced.** Image generation takes seconds to minutes per request, which suits
  `/run` + `/status` with autoscaling on queue depth.
- **Same seed, same image.** Seeds go through CPU generators, so a seed reproduces the same image on
  the same GPU type and versions. The response always reports the seed used.
- **Failures.** Bad input fails the job with a clear message, and the worker keeps serving. A GPU out-of-memory
  error fails the job and recycles the worker (`refresh_worker`).
- **Model loaded before the worker takes jobs.** `get_model()` runs before `runpod.serverless.start`, as Runpod's
  handler docs recommend, so every job finds FLUX already in GPU memory. The trade-off: if loading fails (for example
  a cache miss with `ALLOW_DOWNLOAD=0`), the process exits before it takes a job. Runpod restarts the worker and the
  job stays `IN_QUEUE`; the reason is in the worker logs, not in the job.

## Troubleshooting

| Symptom | Likely cause | What to do |
|---|---|---|
| Image build fails | Dependency installation or Dockerfile error | Read the endpoint's Builds tab, fix the reported error, run checks, then push and publish a new GitHub release. The worker installs dependencies into `/opt/venv`, inheriting the base image's CUDA torch; this avoids pip uninstall errors for Debian-owned packages such as `cryptography`. |
| Job stays `IN_QUEUE` | Cache miss downloading the whole model repo (about 58 GB), or no eligible GPU available | Keep polling the existing job ID (`scripts/client.py --job-id <id>`). Check cache progress and GPU availability before requesting a configuration change. |
| Worker repeatedly crashes | Model loading, dependency or configuration failure | Read worker logs and fix the first startup exception; confirm the model setting, token, GPU memory and CUDA compatibility. |
| Hugging Face `401` / `403` | Missing/invalid token, missing gated-repo permission or unaccepted license | Accept the FLUX.1-dev license, grant the token read access to this gated repo, and check that the Runpod `hf_token` secret is referenced by `HF_TOKEN`. Never print its value. |
| CUDA out of memory | Too little VRAM for weights or the request | Use the planned 48 GB GPU and reduce size or image count; obtain approval before switching GPUs or enabling CPU offload. OOM responses request worker recycling. |
| `/runsync` returns `524` | Cold start exceeds the edge timeout | Use `/run` and poll `/status/<id>`; avoid resubmitting the same job. |
| `model.source` is `hub` rather than `runpod-cache` | Missing Model setting, inaccessible cache or unmatched revision | Set Model to `black-forest-labs/FLUX.1-dev`, verify token/license and `MODEL_REVISION`, and read cache-miss logs for root existence and up to 20 cached folder names. `ALLOW_DOWNLOAD=0` prevents a large fallback download. |

## Project layout

```
src/handler.py           Runpod entrypoint: validate → generate → encode
src/model.py             find weights (path / Runpod cache / Hub), load FluxPipeline once
src/schema.py            input validation (no torch import, fast to test)
src/version.py           worker release version, returned as worker_version
scripts/client.py        submit + poll + save images (local server or Runpod endpoint), resume, benchmark
scripts/ui.py, ui.html   browser UI: local proxy that keeps the API key server-side
scripts/download_model.py  used by Dockerfile.baked
tests/                   schema, weight lookup, tiny-model handler, SDK contract, client and UI tests
ruff.toml                lint rules (make lint / make check / CI)
docs/findings-report.pdf  findings report: synopsis first, then the details
docs/results/             live job evidence (job IDs, timings, hashes); docs/demo/ the two screen recordings
CHANGELOG.md, SECURITY.md  changes by version; secrets handling and the pre-share security scan
.env.example             RUNPOD_API_KEY and ENDPOINT_ID for the make targets (copy to .env, gitignored)
Dockerfile               slim worker image (default)
Dockerfile.baked         optional: weights baked in
test_input.json          sample request (the Runpod SDK uses it for local runs)
```
