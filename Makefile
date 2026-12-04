.PHONY: sync format lint typecheck dead-code duplicates test crap docs mutate check hero

sync:
	uv sync

format:
	uv run ruff format
	uv run ruff check --fix

lint: dead-code duplicates
	uv run ruff format --check
	uv run ruff check

typecheck:
	uv run ty check

dead-code:
	uv run vulture

duplicates:
	uv run pylint --disable=all --enable=duplicate-code src tests tools

test:
	uv run coverage run -m pytest
	uv run coverage report
	uv run coverage json -o coverage.json

crap: test
	uv run python -m tools.crap coverage.json 6

docs:
	uv run mkdocs build --strict

mutate:
	uv run mutmut run

check: lint typecheck crap docs

hero:
	cd tools/hero && npm ci && npm test && npm run build
