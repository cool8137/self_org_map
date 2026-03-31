.PHONY: help install-mac setup test run mlflow install-act test-ci

help:
	@echo "Available commands:"
	@echo "  make install-mac  - Install Homebrew and uv (macOS only)"
	@echo "  make setup        - Setup uv environment and sync dependencies"
	@echo "  make test         - Run all unit tests"
	@echo "  make mlflow       - Run MLflow server in the background"
	@echo "  make run          - Run the SOM pipeline with default arguments"
	@echo "  make install-act  - Install act for local GitHub Actions testing"
	@echo "  make test-ci      - Run GitHub Actions workflows locally using act"

install-mac:
	@echo "Checking for Homebrew..."
	@command -v brew >/dev/null 2>&1 || { \
		echo "Homebrew not found. Installing..."; \
		/bin/bash -c "$$(curl -fsSL https://raw.githubusercontent.com/Homebrew/install/HEAD/install.sh)"; \
	}
	@echo "Checking for uv..."
	@command -v uv >/dev/null 2>&1 || { \
		echo "uv not found. Installing via brew..."; \
		brew install uv; \
	}
	@echo "macOS prerequisites (brew, uv) are installed."

setup:
	@echo "Setting up uv environment and syncing dependencies..."
	uv sync

test:
	@echo "Running unit tests..."
	uv run pytest

mlflow:
	@echo "Starting MLflow server..."
	uv run mlflow server --backend-store-uri sqlite:///mlflow.db

run:
	@echo "Running SOM pipeline..."
	uv run python src/self_org_map/pipeline.py

install-act:
	@echo "Checking for act..."
	@command -v act >/dev/null 2>&1 || { \
		echo "act not found. Installing via brew..."; \
		brew install act; \
	}
	@echo "act is installed."

test-ci:
	@echo "Running GitHub Actions locally with act..."
	act
