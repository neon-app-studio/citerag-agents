.PHONY: setup test lint eval demo

setup:
	python -m venv .venv
	.venv/bin/pip install -e ".[dev]"

test:
	python -m pytest

lint:
	python -m ruff check src tests

eval:
	python -m citerag_agents.evaluate

demo:
	python -m citerag_agents.demo "What did God create in the beginning?"
