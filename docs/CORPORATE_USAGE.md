# Using DEGraph on a Corporate / Air-Gapped Repository

This guide is for the workflow where:

- You have DEGraph cloned on a corporate workstation.
- You want to run it against a large internal monorepo containing many
  PySpark / SQL / notebook files, **most of which are irrelevant** to any
  single question you'd ask.
- The corporate proprietary code **cannot leave the machine**, so you can't
  call external LLM APIs.
- Your in-editor LLM (Cursor's composer-2, GitHub Copilot Chat, etc.) is
  the only LLM you can paste context into.

DEGraph supports this workflow end-to-end. There are three pieces:

1. **Scope filtering** — tell the extractor which folders / file patterns
   to process. The remaining 95% of the repo is never touched.
2. **`degraph context` subcommand** — produces a single Markdown file
   containing a compact graph + a built-in "how to read this" preamble +
   a question placeholder.
3. **Paste into Cursor** — open the Markdown file, copy it into the
   composer-2 chat, then ask your question.

No API calls, no key files, no telemetry. The extractor is pure static
analysis (Python AST + sqlglot); the only "LLM" in the loop is the one
you're already using inside your editor.

---

## One-time setup on the corporate workstation

```bash
# 1. Clone DEGraph (do this from your workstation, not the corporate repo)
git clone <your-fork-or-mirror-of-DEGraph> ~/tools/degraph
cd ~/tools/degraph

# 2. Install in editable mode (Python 3.10+)
python -m venv .venv
source .venv/bin/activate         # Windows: .venv\Scripts\activate
pip install -e .

# 3. Verify
degraph --help
```

If your corporate Python install can't reach PyPI, build a wheel on a
machine that can (`pip wheel -e . -w dist/`), transfer the resulting
wheels, and `pip install --no-index --find-links dist/ degraph`.

---

## Step 1: Define what to extract

You almost certainly do **not** want to point DEGraph at the corporate
repo root. A 50,000-file monorepo full of dashboards, infra-as-code,
documentation, and dead notebooks will produce a noisy graph and run
slowly. Instead, scope it.

### Option A — Commit a scope file to the corporate repo

Drop a JSON config at `<corporate_repo>/.degraph/scope.json`:

```json
{
  "scope_dirs": [
    "data_pipelines/customer_360/",
    "data_pipelines/risk_models/shared/"
  ],
  "include": [
    "**/*.py",
    "**/*.sql",
    "**/*.ipynb"
  ],
  "exclude": [
    "**/tests/**",
    "**/test_*.py",
    "**/*_test.py",
    "**/conftest.py",
    "**/notebooks/sandbox/**",
    "**/archive/**"
  ]
}
```

What each key means:

- `scope_dirs` — walk only these subdirectories. Anything outside is
  never enumerated, so it's also fast. Leave empty (`[]`) to walk the
  whole repo.
- `include` — accept files matching at least one of these globs. Empty
  means "everything not excluded."
- `exclude` — always reject these. Excludes win over includes.

Commit this file to source control so every collaborator extracts the
same subgraph.

### Option B — Use CLI flags ad hoc

If you don't want to commit anything to the corporate repo (or you want
to widen / narrow the scope for one specific question), pass the same
options on the command line:

```bash
degraph extract /path/to/corp_repo \
    --scope "data_pipelines/customer_360/" \
    --scope "data_pipelines/risk_models/shared/" \
    --include "**/*.py" \
    --include "**/*.sql" \
    --exclude "**/tests/**" \
    --exclude "**/archive/**" \
    --output corp_repo.graph.json \
    --pretty
```

CLI flags **append** to any committed `.degraph/scope.json`, so a baseline
config in the repo plus a few extra `--include` flags on the command line
is a perfectly fine pattern.

### Option C — Include patterns from a file

For long pattern lists, put them in a text file (one glob per line,
`#` for comments):

```
# scope_includes.txt
**/*.py
**/*.sql
# also pull in two ad-hoc notebooks for this run:
analytics/exploration/customer_segmentation.ipynb
analytics/exploration/churn_features.ipynb
```

Then:

```bash
degraph extract /path/to/corp_repo --include-from scope_includes.txt -o corp.graph.json
```

---

## Step 2: Generate the LLM context bundle

Once you've verified the scope (with `degraph extract` and inspecting the
file count + warnings), run `degraph context` to produce a paste-ready
Markdown file:

```bash
degraph context /path/to/corp_repo \
    --output customer_360_context.md \
    --question "If I rename the column 'cust_segment' in bronze.customers, which downstream silver and gold tables break?"
```

The output file looks like this:

```markdown
# DEGraph Context Bundle

You are answering data lineage / impact-analysis questions about a PySpark
codebase. The block below is a compact data-semantic graph...

[how-to-read-this preamble — auto-included]

## Compact graph

```json
{"legend": ..., "tables": [...], "edges": [...], "warnings": [...]}
```

## Question

If I rename the column 'cust_segment' in bronze.customers, which downstream
silver and gold tables break?
```

Useful flags:

| Flag | Meaning |
|---|---|
| `--question / -q` | Pre-fill the question section. Omit to leave a placeholder. |
| `--minify` / `--pretty` | Default is minified JSON (saves ~30% tokens). Pretty for readability. |
| `--graph-only` | Skip the preamble — emit just the compact JSON. Useful for piping. |
| `-o -` | Print to stdout instead of a file. |

The CLI also prints an approximate token count to stderr so you can tell
at a glance whether the bundle will fit in your editor's context window.

---

## Step 3: Paste into Cursor composer-2

1. Open the generated Markdown file (`customer_360_context.md`).
2. Select all (`Ctrl+A`) and copy (`Ctrl+C`).
3. Open the Cursor composer panel (`Ctrl+I` or whatever your binding is)
   with composer-2 selected as the model.
4. Paste the entire file as the first message.
5. composer-2 will respond with its impact-analysis answer.

If you want to ask follow-up questions, just type them in subsequent
turns — composer-2 keeps the graph in context for the rest of the
conversation.

### Why the bundle works

The preamble that `degraph context` includes is the result of the
experiments documented in `dev/research_status.md`: it tells the model
**how to read the graph**, specifically that `column_provenance` is the
authoritative answer to reverse-lineage questions and that `join_keys`
and `group_keys` are NOT value contributors. This single instruction is
worth several percentage points of accuracy on impact-analysis questions.

---

## Step 4 (recommended): Audit the warnings before trusting the graph

Real corporate code is messier than the synthetic benchmarks. Some
patterns are not handled by the extractor yet (star imports, certain
dynamic table-name patterns, custom sink classes you haven't registered).
Every such case produces a `GraphWarning` rather than a silent drop.

After extraction, scan the warnings:

```bash
degraph extract /path/to/corp_repo -o /tmp/corp.graph.json --pretty
python -c "import json; g=json.load(open('/tmp/corp.graph.json')); \
    [print(w['category'], '-', w['file'], '-', w['message']) for w in g['warnings'][:50]]"
```

Common warning categories and what to do about them:

| Category | What it means | Fix |
|---|---|---|
| `opaque-call-fallback` | An imported function was called that DEGraph can't analyze. | Add the function to `.degraph/helpers.json` with a `kind` of `passthrough` or `suffix_rename`. |
| `unregistered-sink` | A custom sink class (`MergeSink`, `DeltaSink`, ...) wrote to a table. | Add the class to `.degraph/sinks.json`. |
| `dynamic-aggregation` | Aggregation list built in a runtime loop. | Leave alone — graph correctly flags the limit. |
| `scope-missing-dir` | A directory in `scope_dirs` doesn't exist. | Fix the path in `scope.json`. |

---

## Tips for getting good answers from composer-2

1. **Scope tightly.** A graph with 200 tables will get you noisier answers
   than one with 20 tables, even if both fit in context. If you're asking
   a question about `customer_360`, scope to `customer_360`.

2. **Be specific about the column.** "If I rename `cust_segment` in
   `bronze.customers`" beats "if I change the customer segmentation logic"
   by a wide margin — the first is a graph traversal, the second requires
   semantic understanding the graph doesn't have.

3. **For reverse-lineage, name the table and column.** "Where does
   `gold.customer_ltv.lifetime_revenue` come from?" works much better
   than "where does lifetime revenue come from?" — composer-2 can look
   up `column_provenance[lifetime_revenue]` directly.

4. **When the graph genuinely doesn't know, ask for the gap.** "What
   does the graph warn about in this scope?" is one of the highest-value
   questions you can ask — it surfaces the `warnings` block.

5. **Don't paste the full graph if you only need part of it.** Use a
   tighter `--scope` to produce a smaller bundle for a specific question;
   composer-2's attention is better on focused inputs.

---

## Limitations to keep in mind

- DEGraph traces data flow that crosses files **only via named tables**.
  Files that share data via Python imports (function calls, shared
  module-level DataFrames) will appear disconnected in the graph. See
  the explanation of the four cross-file patterns in the project README
  or `paper/draft.md` §3.
- Notebooks that use `%run` to import top-level constants are supported,
  but function bodies in `%run` targets are NOT inlined. Register the
  imported helpers in `.degraph/helpers.json` if you need their semantics.
- Star imports (`from utils import *`) drop bare-name function calls on
  the floor (they appear as opaque calls only if qualified). Convert to
  explicit imports in the corporate code or list the helpers explicitly.
- The extractor produces a snapshot of the current state of the files. If
  the corporate repo is under active development, regenerate the context
  bundle before each session.

---

## Frequently asked questions

**Q: Does any data leave the corporate machine during extraction?**
No. `degraph extract` and `degraph context` are pure static analysis —
the only network calls are the ones Python makes to load standard-library
modules. No telemetry, no API calls. The compact-graph bundle is written
to local disk and you paste it into your editor manually.

**Q: Does the graph include source code?**
No. Edges record file paths and line numbers, but the source code itself
is not embedded. Expression bodies (the inside of a `withColumn` call)
appear in the **full** graph (the output of `degraph extract`) but are
stripped from the **compact** graph used for the LLM bundle. If your
threat model is paranoid about even file paths leaking, you can run a
post-processing step to strip them.

**Q: Can I script this on CI?**
Yes — there's no interactive prompt. `degraph context --output bundle.md
--question "..." /path/to/repo` is fully scriptable. A nightly job that
regenerates the bundle and commits it to a wiki / artifact store is a
reasonable pattern.

**Q: What if the bundle is too big for composer-2's context window?**
Tighten `--scope` (walk fewer directories) or add more `--exclude`
patterns. The CLI prints an approximate token count to stderr after each
run; if it exceeds your model's window, the bundle won't be useful as-is.
