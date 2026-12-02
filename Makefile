SHELL := /bin/sh
PYTHON := $(CURDIR)/.venv/bin/python
UV ?= $(or $(shell command -v uv),$(CURDIR)/.venv/bin/uv)
TOOLS := $(CURDIR)/.cache/go-tools
COMPOSE := docker compose
DEV := $(COMPOSE) -f compose.yaml -f compose.dev.yaml

.PHONY: doctor install proto openapi generate ml-test go-test frontend-test integration-test e2e-test test model-release dev build up down logs smoke load-test backup restore-test

doctor:
	@docker version --format '{{.Server.Version}}'
	@docker compose version
	@go version
	@node -v
	@npm -v
	@$(UV) --version

install:
	$(UV) sync --locked
	cd frontend && npm ci
	cd backend && go mod download
	mkdir -p $(TOOLS)
	cd backend && GOBIN=$(TOOLS) go install google.golang.org/protobuf/cmd/protoc-gen-go@v1.36.10
	cd backend && GOBIN=$(TOOLS) go install google.golang.org/grpc/cmd/protoc-gen-go-grpc@v1.5.1
	cd backend && GOBIN=$(TOOLS) go install github.com/sqlc-dev/sqlc/cmd/sqlc@v1.30.0

proto:
	$(PYTHON) scripts/generate_python_contract.py
	PATH="$(TOOLS):$$PATH" $(MAKE) -C backend proto PROTOC="$(PYTHON) -m grpc_tools.protoc"

openapi:
	cd frontend && npm run openapi

generate: proto openapi
	PATH="$(TOOLS):$$PATH" $(MAKE) -C backend sql

ml-test:
	$(CURDIR)/.venv/bin/ruff check --select E9,F63,F7,F82 src scripts tests
	$(PYTHON) -m pytest -q

go-test:
	cd backend && go vet ./... && go test -race ./...

frontend-test:
	cd frontend && npm run lint && npm run typecheck && npm test && npm run build

integration-test:
	@test -n "$$TEST_DATABASE_URL" && test -n "$$TEST_ML_GRPC_ADDR" || { echo "Set TEST_DATABASE_URL and TEST_ML_GRPC_ADDR for integration tests"; exit 1; }
	cd backend && go test -count=1 -race ./...
	$(PYTHON) -m pytest -q tests/serving

e2e-test:
	@test -n "$$E2E_EMAIL" && test -n "$$E2E_PASSWORD" || { echo "Set credentials for a test researcher"; exit 1; }
	cd frontend && npm run e2e

test: ml-test go-test frontend-test integration-test e2e-test

model-release:
	PYTHONPATH=src $(PYTHON) -m src.build_model_release

dev:
	$(DEV) up --build -d --wait

build:
	$(COMPOSE) build

up:
	$(COMPOSE) up -d --wait

down:
	$(COMPOSE) down

logs:
	$(COMPOSE) logs --tail=100 -f

smoke:
	$(PYTHON) scripts/smoke.py

load-test:
	$(PYTHON) scripts/run_load.py

backup:
	PYTHONPATH=src $(PYTHON) scripts/backup.py backup

restore-test:
	PYTHONPATH=src $(PYTHON) scripts/backup.py restore-test --archive "$(ARCHIVE)"

.PHONY: recovery-test
recovery-test:
	$(PYTHON) scripts/test_recovery.py
