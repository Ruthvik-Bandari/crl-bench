.PHONY: setup lint types test schemas verify

setup:  ## install locked env + git hooks
	uv sync --locked
	uv run pre-commit install

lint:
	uv run ruff check .
	uv run ruff format --check .

types:
	uv run mypy

test:
	uv run pytest --cov --cov-report=term-missing

schemas:
	uv run crl-bench schemas check

verify: lint types schemas test  ## what CI runs; Anish runs this on every PR
