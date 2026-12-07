# LLM bake-off harness

Compares production `Qwen3.8-27B-NVFP4` against candidate models on DGX Spark.

## Commands

```bash
uv run python scripts/llm_bakeoff/make_fixtures.py

# Against whatever is on :8003 / :9000
uv run python scripts/llm_bakeoff/run_bakeoff.py \
  --base-url http://192.168.6.202:8003/v1 \
  --model qwen_vl_ocr --label baseline --leg vision

uv run python scripts/llm_bakeoff/run_bakeoff.py \
  --base-url http://192.168.6.202:8003/v1 \
  --model qwen38_briefs --label lightning --leg text --disable-thinking

uv run python scripts/llm_bakeoff/aggregate_report.py \
  scripts/llm_bakeoff/results/*.json \
  --out scripts/llm_bakeoff/results/BAKEOFF_REPORT.md
```

Latest report: [`results/BAKEOFF_REPORT.md`](results/BAKEOFF_REPORT.md).
