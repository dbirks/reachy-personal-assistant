# Local-first Reachy Mini voice assistant — developer workflow.
# Run `make help` for a description of each target.

.PHONY: help test sync run-mock run-fast run-euphon run-smart-turn \
        run-whisker run-robot probe-reachy probe-endpoints

help: ## Show this help
	@echo "Targets:"
	@grep -E '^[a-zA-Z_-]+:.*?## ' $(MAKEFILE_LIST) | \
		awk 'BEGIN {FS = ":.*?## "}; {printf "  make %-16s %s\n", $$1, $$2}'

test: ## Run unit tests (bot/tests/test_*.py)
	PYTHONPATH=bot bot/.venv/bin/python -m unittest discover -s bot/tests -p 'test_*.py' -v

sync: ## Install bot dependencies with uv
	cd bot && uv sync

run-mock: ## Browser UI, mock STT/TTS/LLM — no keys, no robot
	cd bot && uv run python main.py --profile mock -t webrtc --host 127.0.0.1 --port 7860

run-fast: ## Local/OpenAI-compatible stack, Euphon turn-taking
	cd bot && uv run --env-file ../.env python main.py --profile local_fast -t webrtc --host 127.0.0.1 --port 7860

run-euphon: ## Explicit Euphon VAD-R turn detector (same stack as local_fast)
	cd bot && uv run --env-file ../.env python main.py --profile euphon -t webrtc --host 127.0.0.1 --port 7860

run-smart-turn: ## Smart Turn turn detector (A/B counterpart of euphon)
	cd bot && uv run --env-file ../.env python main.py --profile smart_turn -t webrtc --host 127.0.0.1 --port 7860

run-whisker: ## Run with Whisker pipeline debugger on ws://127.0.0.1:9090
	cd bot && ENABLE_WHISKER=1 uv run --env-file ../.env python main.py --profile euphon -t webrtc --host 127.0.0.1 --port 7860

run-robot: ## Full Reachy Mini hardware: real robot audio + bounded motion
	cd bot && uv run --env-file ../.env python main.py --profile robot --reachy-audio

probe-reachy: ## Read-only Reachy hardware/audio diagnostic probe
	python3 bot/scripts/probe_reachy.py

probe-endpoints: ## Probe OpenAI-compatible STT/TTS/LLM endpoint (no secrets printed)
	python3 bot/scripts/probe_endpoints.py
