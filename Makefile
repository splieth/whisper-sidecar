.PHONY: help install run test smoke lint format typecheck check service-install service-uninstall service-status

# launchd settings. Override on the command line to run the sidecar under
# another application's label, log directory or config file, e.g.
#   make service-install LABEL=com.example.transcription CONFIG=/path/to/app/config.yaml
LABEL    ?= com.whisper-sidecar
LOG_DIR  ?= $(HOME)/Library/Logs/whisper-sidecar
LOG_NAME ?= whisper-sidecar
CONFIG   ?= $(CURDIR)/config.yaml
# launchd scheduling class: Interactive (no throttling, like an app),
# Standard, Adaptive or Background (CPU and I/O throttled).
PROCESS_TYPE ?= Interactive

LAUNCH_AGENTS_DIR := $(HOME)/Library/LaunchAgents
PLIST_SOURCE      := launchd/whisper-sidecar.plist
PLIST_TARGET      := $(LAUNCH_AGENTS_DIR)/$(LABEL).plist
UV_BIN            := $(shell command -v uv)

help:
	@echo "Available targets:"
	@echo "  install           - Install dependencies into .venv (uv sync)"
	@echo "  run               - Run the sidecar in the foreground (default 127.0.0.1:7702)"
	@echo "  test              - Run the test suite"
	@echo "  smoke             - Transcribe real audio with the tiny models (downloads them once)"
	@echo "  lint              - ruff check + format check"
	@echo "  format            - Apply ruff fixes and formatting"
	@echo "  typecheck         - mypy"
	@echo "  check             - lint + typecheck + test"
	@echo "  service-install   - Install and start the launchd job (macOS)"
	@echo "  service-uninstall - Stop and remove the launchd job"
	@echo "  service-status    - Show the launchd job's state"
	@echo ""
	@echo "launchd variables (current values):"
	@echo "  LABEL=$(LABEL)"
	@echo "  LOG_DIR=$(LOG_DIR)"
	@echo "  LOG_NAME=$(LOG_NAME)"
	@echo "  CONFIG=$(CONFIG)"
	@echo "  PROCESS_TYPE=$(PROCESS_TYPE)"

install:
	uv sync

run:
	WHISPER_SIDECAR_CONFIG="$(CONFIG)" uv run python -m whisper_sidecar

test:
	uv run pytest

smoke:
	uv run pytest -m smoke -v

lint:
	uv run ruff check .
	uv run ruff format --check .

format:
	uv run ruff check --fix .
	uv run ruff format .

typecheck:
	uv run mypy whisper_sidecar

check: lint typecheck test

service-install:
	@if [ -z "$(UV_BIN)" ]; then echo "ERROR: 'uv' not on PATH"; exit 1; fi
	@if [ ! -f "$(CONFIG)" ]; then \
		echo "ERROR: config file $(CONFIG) not found."; \
		echo "  Copy config.example.yaml to config.yaml, or pass CONFIG=/path/to/config.yaml"; \
		exit 1; \
	fi
	@mkdir -p "$(LAUNCH_AGENTS_DIR)" "$(LOG_DIR)"
	@echo "Installing $(PLIST_TARGET)"
	@sed \
		-e "s|__LABEL__|$(LABEL)|g" \
		-e "s|__REPO__|$(CURDIR)|g" \
		-e "s|__HOME__|$(HOME)|g" \
		-e "s|__UV__|$(UV_BIN)|g" \
		-e "s|__PATH__|$(PATH)|g" \
		-e "s|__CONFIG__|$(abspath $(CONFIG))|g" \
		-e "s|__LOG_DIR__|$(abspath $(LOG_DIR))|g" \
		-e "s|__LOG_NAME__|$(LOG_NAME)|g" \
		-e "s|__PROCESS_TYPE__|$(PROCESS_TYPE)|g" \
		"$(PLIST_SOURCE)" > "$(PLIST_TARGET)"
	@launchctl bootout gui/$$(id -u)/$(LABEL) 2>/dev/null || true
	@launchctl bootstrap gui/$$(id -u) "$(PLIST_TARGET)"
	@launchctl enable gui/$$(id -u)/$(LABEL) || true
	@launchctl kickstart gui/$$(id -u)/$(LABEL) || true
	@echo "Done. Tail logs with: tail -f $(LOG_DIR)/$(LOG_NAME).*.log"

service-uninstall:
	@echo "Removing $(PLIST_TARGET)"
	@launchctl bootout gui/$$(id -u)/$(LABEL) 2>/dev/null || true
	@rm -f "$(PLIST_TARGET)"

service-status:
	@launchctl print gui/$$(id -u)/$(LABEL) 2>&1 | grep -E '^\s*(state|pid|last exit code|path)' || true
