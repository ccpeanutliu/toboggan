.PHONY: test lint format bundle bundle-gz env-image gap-report

test:
	uv run pytest -q

lint:
	uv run ruff check .
	uv run ruff format --check .

format:
	uv run ruff check --fix .
	uv run ruff format .

# 送進 GPU 環境的程式碼包。GPU 環境沒有 zstd 時用 bundle-gz。
bundle:
	uv run python -m tools.bundle --compress zst

bundle-gz:
	uv run python -m tools.bundle --compress gz

# 環境包（Docker image）。只在 uv.lock 改變時重建。要在 Linux x86_64 的機器上執行。
env-image:
	env/build.sh

# 把帶出來的報告彙整成 docs/gap-report.md
gap-report:
	uv run python -m tools.accept.gap_report reports/report-*.json -o docs/gap-report.md
