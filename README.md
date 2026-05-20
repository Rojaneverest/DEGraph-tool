# DEGraph

**Static data lineage graph extraction for PySpark codebases — designed to be pasted into an in-editor LLM (Cursor, GitHub Copilot Chat, Claude Code) as a compact context layer.**

DEGraph parses your repository with Python's AST and `sqlglot`, builds a data-semantic graph (tables, dataframes, typed edges for `Reads` / `Writes` / `Derives` / `Filters` / `Joins` / `Aggregates` / `OpaqueTransform`), and emits a compact JSON bundle that captures column-level lineage at a fraction of the token cost of pasting raw source.

No Spark cluster, no code execution, no LLM API key, no telemetry. Pure static analysis.

---

## Why use this

You're a data engineer on a large monorepo (hundreds of PySpark files across bronze / silver / gold layers) and you want to ask your editor's LLM:

- *"If I rename column `cust_segment` in `bronze.customers`, which downstream silver and gold tables break?"*
- *"Where does `gold.customer_ltv.lifetime_revenue` come from?"*
- *"What does the pipeline not know how to trace?"*

Pasting raw source files into the LLM is expensive (often 20k+ tokens) and noisy. DEGraph extracts the same lineage information into a ~2–5k token structured graph that the LLM can reason over deterministically.

This repo contains **only the tool**. For the research paper, benchmarks, and capability-scaling experiments, see the [main research repo](https://github.com/Rojaneverest/DEGraph).

---

## Install

Requires Python 3.10+.

```bash
git clone https://github.com/Rojaneverest/DEGraph-tool.git
cd DEGraph-tool

python -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate
pip install -e .

degraph --help
```

The `pip install -e .` registers a global `degraph` CLI on your PATH. After install, you can run `degraph extract` / `degraph context` from any directory.

If your machine is air-gapped, build a wheel on an internet-connected machine (`pip wheel -e . -w dist/`), transfer it, and install with `pip install --no-index --find-links dist/ degraph`.

---

## Quick start

```bash
# 1. Extract a full lineage graph (writes JSON to stdout or --output)
degraph extract /path/to/repo --output graph.json --pretty

# 2. Build a paste-ready LLM context bundle (Markdown with preamble + compact graph + question)
degraph context /path/to/repo \
    --output context.md \
    --question "If I rename column X in table Y, what breaks downstream?"

# 3. Open context.md, Ctrl+A / Ctrl+C, paste into Cursor's composer or any other LLM.
```

---

## Scoping a large repo

For a monorepo where only certain folders are relevant, drop a JSON config at `<repo>/.degraph/scope.json`:

```json
{
  "scope_dirs": [
    "etl/customer_360/bronze",
    "etl/customer_360/silver",
    "etl/customer_360/gold"
  ],
  "include": ["**/*.py"],
  "exclude": [
    "**/tests/**",
    "**/test_*.py",
    "**/*_test.py",
    "**/conftest.py",
    "**/__pycache__/**"
  ]
}
```

DEGraph auto-discovers this file when you point it at the repo root. The walk is pruned at the directory level, so paths outside `scope_dirs` are never touched.

See [`docs/scope.example.json`](docs/scope.example.json) for a template and [`docs/CORPORATE_USAGE.md`](docs/CORPORATE_USAGE.md) for the full corporate workflow guide (no-API-key, paste-into-Cursor pattern).

CLI flags also work and **append** to any committed scope file:

```bash
degraph extract /path/to/repo \
    --scope "etl/customer_360/bronze" \
    --include "**/*.py" \
    --exclude "**/tests/**" \
    --output graph.json --pretty
```

---

## Commands

| Command | Purpose |
|---|---|
| `degraph extract <repo>` | Build the full graph JSON. For programmatic use, debugging, comparison. |
| `degraph context <repo>` | Build a compact graph wrapped in a Markdown bundle with a "how to read this" preamble and a question slot. For pasting into an in-editor LLM. |
| `degraph compare <gt> <ex>` | Compare an extracted graph against a ground-truth graph. |

Run any command with `--help` for the full flag list.

---

## What gets traced

| Pattern | Handled |
|---|---|
| `spark.read.table("...")` / `spark.table("...")` | ✅ → `reads` edge |
| `df.write.saveAsTable("...")` / `.mode("...")` | ✅ → `writes` edge with mode |
| `.withColumn("c", expr(...))` | ✅ → `derives` edge with `source_cols` |
| `.select(...)` / `.drop(...)` | ✅ → `projects` edge |
| `.filter(...)` / `.where(...)` | ✅ → `filters` edge with `referenced_cols` |
| `.join(other, on=..., how=...)` | ✅ → `joins` edge with `join_keys` |
| `.groupBy(...).agg(...)` | ✅ → `aggregates` edge with `group_keys` + `agg_outputs` |
| Imported helper functions | ✅ → `opaque_transform` edge (register in `.degraph/helpers.json` for deeper tracing) |
| Databricks notebooks (`.py` with `# COMMAND ----------`) | ✅ |
| Jupyter notebooks (`.ipynb`) | ✅ |
| SQL files (`.sql`) — standard ANSI / Delta | ✅ via sqlglot |
| Databricks DLT SQL (`CREATE LIVE VIEW ... CONSTRAINT EXPECT ON VIOLATION`) | ❌ sqlglot dialect gap |
| `@dp.table` / `@dp.materialized_view` decorator pattern (Spark Declarative Pipelines) | ❌ not yet — register manually for now |

Any pattern DEGraph cannot fully resolve produces a `GraphWarning` rather than a silent drop. Scan the `warnings` block of the output to audit blind spots.

---

## License

MIT (matches the upstream research project).
