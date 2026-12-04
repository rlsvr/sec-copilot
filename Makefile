#!/bin/bash

.PHONY: db up down index index-reset dev test test-integration lint

db:
	docker compose up -d db

up:
	docker compose up --build -d api

down:
	docker compose down

index:
	docker compose exec api sec-rag-index

index-reset:
	docker compose exec api sec-rag-index --reset

dev:
	uv run uvicorn app.api:app --reload

test:
	uv run pytest

test-integration:
	RUN_INTEGRATION_TESTS=1 uv run pytest -m integration

lint:
	uv run ruff check .
