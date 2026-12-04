# Qwen3.5-4B on the CyFinX FAA Framework — Benchmark Guide

This release runs the CyFinX FAA workflow with `Qwen/Qwen3.5-4B`. The FAA
phases and agent responsibilities follow the research paper; the model
provider, local inference stack, and database schema are project adaptations.

## Release fixes in this version

- The executor explicitly permits the preloaded `datetime`, `date`, and
  `timedelta` constructors and common safe date/time methods. This fixes the
  `ValueError: Call to unapproved function: datetime` failure.
- Planning-derived table **and column** permissions are enforced at runtime,
  including query columns, filter columns, order-by columns, group-by columns,
  and aggregate metric columns.
- The next investigative lead from Analysis is explicitly handed to the next
  Planning prompt.
- The investigation result preserves generated Python, execution stdout,
  evidence payloads, chart path, and the Vision Agent interpretation.
- Each investigation has a unique `run_id`; JSON and chart artifacts from
  reruns of the same alert are not overwritten.
- RGA Stage 2 selects stable evidence IDs. The application inserts the source
  evidence payloads into the final report without allowing the model to
  rewrite the underlying evidence.
- Optional evidence evaluation validates that every evidence ID receives one
  four-aspect Likert rating.
- The Qwen notebook, entry point, and benchmark runner use `model_client=`.
  The old `gemma_client=` name remains only as a deprecated compatibility
  alias.

## What is measured

The Qwen client records stage, input/output token counts, latency, output
throughput, and GPU memory after each model call. The framework records model
load time, investigation wall time, number of steps, Information-Gathering
execution time, code-generation retries, and Vision Agent invocations.

- `framework_wall_time_seconds` measures the investigation through the RGA
  and Detective hand-off; it excludes model loading.
- `total_model_inference_seconds` sums model-call latency, including prompt
  tokenization and response decoding.
- `paused_max_steps` is not a completed investigation and has no final RGA or
  Detective decision.
- Runtime/token/memory measurements are not fraud-classification accuracy.
  Evaluate precision, recall, F1, and minimal trajectory ratio separately
  after investigations have been saved. Do not expose `Ground_Truth` to the
  investigation agents.

## Run in Kaggle or Colab

1. Upload `CyFinX_Qwen_Fixed_Release.zip` to the runtime.
2. Extract it into the project root. The ZIP contains `app/`, `scripts/`,
   `tests/`, the Qwen notebook, and documentation. It does **not** contain the
   operational database.
3. Set `CYFINX_OPERATIONAL_DB` before importing any `app` modules. Keep the
   operational database separate from the code ZIP.
4. Run `notebooks/cyfinx_qwen.ipynb`, or load Qwen once:

```python
from app.llm.qwen_client import QwenClient
model_client = QwenClient.load()
```

5. Run one known alert first, then inspect the result, generated code, and
   chart-image inference.
6. Run a multi-alert benchmark:

```python
from scripts.benchmark_qwen_framework import run_benchmark

ALERT_IDS = ["ALT0000039", "ALT0000073"]
benchmark = run_benchmark(
    alert_ids=ALERT_IDS,
    max_steps=12,
    model_client=model_client,
    evaluate_evidence=False,
    output_dir="/path/to/persistent-storage/qwen_faa_benchmark",
    resume=True,
)
```

The benchmark writes one JSON result per alert, `all_results.json`, and
`summary.csv`. Resume skips only completed cases with matching model ID,
`max_steps`, and evidence-evaluation settings. Paused/error cases are eligible
to run again.

## Local regression tests

From the project root:

```bash
python -m pytest -q
```

The tests use fake model responses; run live Qwen text and image smoke tests in
the target GPU runtime before treating a benchmark as valid. The generated
code executor is not a hardened security sandbox and must not be used with
production banking data.
