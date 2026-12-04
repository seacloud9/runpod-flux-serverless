# Local dev loop for the FLUX Runpod worker. Run `make help` for targets.
#
# Locally the worker uses hf-internal-testing/tiny-flux-pipe: the same FluxPipeline
# code path with tiny random weights (1.3 MB). It proves the handler, request
# contract and API wiring, NOT image quality. Real FLUX.1-dev runs on Runpod.

PY        := .venv/bin/python
PORT      ?= 8000
UI_PORT   ?= 7860
REPEAT    ?= 4
PROMPT    ?= A cozy cabin in a snowy pine forest at dusk, warm light in the windows, photorealistic
LOCAL_ENV := MODEL_ID=hf-internal-testing/tiny-flux-pipe MIN_IMAGE_SIDE=32 DEVICE=cpu \
             HF_HOME=$(CURDIR)/.cache/huggingface

# Optional: RUNPOD_API_KEY and ENDPOINT_ID from a gitignored .env (see .env.example).
-include .env
export RUNPOD_API_KEY

.PHONY: help setup test lint run-once serve smoke ui ui-local invoke bench check clean

help: ## List targets
	@grep -E '^[a-z-]+:.*## ' $(MAKEFILE_LIST) | awk -F':.*## ' '{printf "  %-10s %s\n", $$1, $$2}'

setup: ## Create .venv (Python 3.12) and install pinned dependencies
	uv venv --allow-existing --python 3.12 .venv
	uv pip install --python $(PY) -r requirements-dev.txt

test: ## Unit tests + handler tests against the tiny model
	$(LOCAL_ENV) $(PY) -m pytest -q

lint: ## Ruff lint (rules in ruff.toml; CI runs the same)
	$(PY) -m ruff check .

run-once: ## Run one job through the real SDK entrypoint and exit
	$(LOCAL_ENV) $(PY) -u src/handler.py --test_input \
	  '{"input": {"prompt": "a red fox in the snow", "width": 64, "height": 64, "num_inference_steps": 2, "seed": 42}}'

serve: ## Start the local Runpod API server (/run, /runsync, /status) on PORT
	$(LOCAL_ENV) $(PY) -u src/handler.py --rp_serve_api --rp_api_port $(PORT)

smoke: ## Send a job to the local server started by `make serve`, save the image to outputs/local
	$(PY) scripts/client.py --local http://localhost:$(PORT) "$(PROMPT)" \
	  --width 64 --height 64 --steps 2 --seed 42 --out-dir outputs/local

ui: ## Browser UI for the deployed endpoint: make ui ENDPOINT_ID=... (needs RUNPOD_API_KEY)
	@test -n "$(ENDPOINT_ID)" || (echo "set ENDPOINT_ID=<your endpoint id>"; exit 1)
	$(PY) scripts/ui.py --endpoint-id $(ENDPOINT_ID) --port $(UI_PORT)

ui-local: ## Browser UI for the local server started by `make serve`
	MIN_IMAGE_SIDE=32 $(PY) scripts/ui.py --local http://localhost:$(PORT) --port $(UI_PORT)

invoke: ## Call the deployed endpoint: make invoke ENDPOINT_ID=... (needs RUNPOD_API_KEY)
	@test -n "$(ENDPOINT_ID)" || (echo "set ENDPOINT_ID=<your endpoint id>"; exit 1)
	$(PY) scripts/client.py --endpoint-id $(ENDPOINT_ID) "$(PROMPT)" --seed 42 --out-dir outputs/runpod

bench: ## Benchmark first/warm calls: make bench ENDPOINT_ID=... REPEAT=4
	@test -n "$(ENDPOINT_ID)" || (echo "set ENDPOINT_ID=<your endpoint id>"; exit 1)
	$(PY) scripts/client.py --endpoint-id $(ENDPOINT_ID) "$(PROMPT)" --seed 42 --repeat $(REPEAT) --out-dir outputs/runpod

# The base image is amd64-only (like Runpod hosts); on an arm64 Mac the linter
# flags that, so the check skips that rule. This build-arg replaces any
# `# check=` line in a Dockerfile, so it also repeats Dockerfile.baked's skip.
DOCKER_CHECK := docker build --check --platform linux/amd64 \
                --build-arg BUILDKIT_DOCKERFILE_CHECK=skip=InvalidBaseImagePlatform,InvalidDefaultArgInFrom

check: ## Static checks: compile all Python, ruff, lint the Dockerfiles
	$(PY) -m py_compile src/*.py scripts/*.py tests/*.py
	$(PY) -m ruff check .
	$(DOCKER_CHECK) -f Dockerfile .
	$(DOCKER_CHECK) -f Dockerfile.baked --build-arg WORKER_IMAGE=scratch .

clean: ## Remove local caches and generated images
	rm -rf .cache outputs .pytest_cache
