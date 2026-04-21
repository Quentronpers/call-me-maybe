export UV_CACHE_DIR=.uv_cache

SRC = src

FUNCTIONS_DEF = data/input/functions_definition.json
INPUT_FILE = data/input/function_calling_tests.json
OUTPUT_FILE = data/output/function_calling_results.json

.PHONY: install run debug clean fclean re lint lint-strict

install:
	uv sync --link-mode=copy

run:
	uv run python -m $(SRC) --functions_definition $(FUNCTIONS_DEF) --input $(INPUT_FILE) --output $(OUTPUT_FILE)

debug:
	uv run python -m pdb -m $(SRC) --functions_definition $(FUNCTIONS_DEF) --input $(INPUT_FILE) --output $(OUTPUT_FILE)

clean:
	find . -type d -name "__pycache__" -exec rm -rf {} +
	find . -type d -name ".mypy_cache" -exec rm -rf {} +
	rm -rf data/output

fclean: clean
	rm -rf .venv
	rm -rf .uv_cache

re: fclean install

lint:
	uv run flake8 $(SRC)
	uv run mypy --warn-return-any --warn-unused-ignores --ignore-missing-imports --disallow-untyped-defs --check-untyped-defs $(SRC)

lint-strict:
	uv run flake8 $(SRC)
	uv run mypy --strict $(SRC)