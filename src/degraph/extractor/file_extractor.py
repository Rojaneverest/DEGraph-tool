"""FileExtractor — extract lineage subgraph from a single source file.

Handles ``.py`` (Databricks notebook exports), ``.ipynb`` (Jupyter notebooks),
and ``.sql`` files (DDL / DML).

For each Python file the extractor:
  1. Preprocesses the source (strips magic comments, extracts ``%run`` paths).
  2. Seeds a ``SymbolTable`` from the ``%run`` targets (config variables).
  3. Parses the clean source with ``ast.parse()``.
  4. Walks top-level statements looking for DataFrame assignments and writes.
  5. For each assignment: unrolls the RHS method chain, emits edges.
  6. For each write expression: emits a ``WritesEdge``.

For SQL files the extractor uses sqlglot to parse DDL statements and populate
``Table.columns`` — no DataFrame edges are emitted from SQL.

Returns ``FileSubgraph`` which the assembler merges across files.
"""

from __future__ import annotations

import ast
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Optional

from degraph.graph import (
    UNRESOLVED,
    AggregatesEdge,
    DataFrameNode,
    DerivesEdge,
    Edge,
    Expression,
    ExternalSource,
    FiltersEdge,
    GraphWarning,
    JoinType,
    JoinsEdge,
    OpaqueKind,
    OpaqueTransformEdge,
    ProjectsEdge,
    ReadsEdge,
    Table,
    Column,
    WindowSpec,
    WritesEdge,
    WriteMode,
)
from degraph.extractor.chain_walker import (
    ChainOp,
    find_write_op,
    group_by_family,
    is_read_chain,
    is_write_chain,
    unroll_chain,
)
from degraph.extractor.df_tracker import DataFrameTracker
from degraph.extractor.notebook import PreparedSource, prepare
from degraph.extractor.registry import HelperRegistry, SinkRegistry
from degraph.extractor.safe_eval import SafeEvaluator, SymbolTable


# ---------------------------------------------------------------------------
# FileSubgraph — result of extracting one file
# ---------------------------------------------------------------------------


@dataclass
class FileSubgraph:
    """All nodes and edges emitted from a single source file."""

    rel_path: str
    """File path relative to the repo root."""

    dataframes: list[DataFrameNode] = field(default_factory=list)
    tables_referenced: list[Table] = field(default_factory=list)
    """Partial Table stubs (fqn + written_by/read_by); merged later."""

    external_sources_referenced: list[ExternalSource] = field(default_factory=list)
    """ExternalSource stubs (file paths, JDBC URLs); merged later."""

    expressions: list[Expression] = field(default_factory=list)
    edges: list[Edge] = field(default_factory=list)
    warnings: list[GraphWarning] = field(default_factory=list)


# ---------------------------------------------------------------------------
# FileExtractor
# ---------------------------------------------------------------------------


class FileExtractor:
    """Extract a lineage subgraph from one file.

    Parameters
    ----------
    path:
        Absolute path to the file.
    repo_root:
        Absolute path to the repo root (used to compute relative paths and
        to resolve ``%run`` targets).
    symbol_table:
        Pre-seeded symbol table (e.g. from ``%run ../_resources/setup``).
        The extractor adds any top-level assignments it can resolve.
    helper_registry / sink_registry:
        Loaded from ``.degraph/helpers.json`` / ``sinks.json``.
    """

    def __init__(
        self,
        path: Path,
        repo_root: Path,
        symbol_table: SymbolTable,
        helper_registry: HelperRegistry,
        sink_registry: SinkRegistry,
        table_schema: Optional[dict[str, list[str]]] = None,
    ) -> None:
        self.path = path
        self.repo_root = repo_root
        self.rel_path = path.relative_to(repo_root).as_posix()
        self.symbols = symbol_table
        self.helpers = helper_registry
        self.sinks = sink_registry

        self.tracker = DataFrameTracker()
        self._subgraph = FileSubgraph(rel_path=self.rel_path)
        self._expr_cache: dict[str, Expression] = {}
        self._expr_counter = 0
        self._edge_counter = 0
        # var_name → kwargs dict for DeltaMergeSink-style patterns
        self._pending_sinks: dict[str, dict] = {}
        # FQN → column name list for column-set propagation (from DDL)
        self._table_schema: dict[str, list[str]] = table_schema or {}
        # bare_name → fully-qualified "module.name" for unregistered opaque call detection
        self._imported_fqn: dict[str, str] = {}
        # cell_start_lines and cell_global_indices for .ipynb cell-prefix DF IDs
        self._cell_start_lines: list[int] = []
        self._cell_global_indices: list[int] = []

    # ------------------------------------------------------------------ #
    # Node ID helpers                                                       #
    # ------------------------------------------------------------------ #

    def _node_prefix(self, lineno: int) -> str:
        """Return the lineno string (or cell<N> for .ipynb) for use in DF node IDs.

        For .py files this is just str(lineno).
        For .ipynb files it maps the line in the joined source back to the
        global cell index (1-based, counting all cell types) so that node IDs
        read as ``cell5:customers_landing`` rather than raw line numbers.
        """
        if not self._cell_start_lines:
            return str(lineno)
        # Binary search: find the last cell whose start line <= lineno
        idx = len(self._cell_start_lines) - 1
        for i, start in enumerate(self._cell_start_lines):
            if start > lineno:
                idx = i - 1
                break
        global_idx = self._cell_global_indices[max(idx, 0)]
        return f"cell{global_idx}"

    # ------------------------------------------------------------------ #
    # Public entry point                                                   #
    # ------------------------------------------------------------------ #

    def extract(self) -> FileSubgraph:
        """Run extraction and return the subgraph."""
        if self.path.suffix == ".sql":
            self._extract_sql()
            return self._subgraph

        prepared = prepare(self.path)
        self._cell_start_lines = prepared.cell_start_lines
        self._cell_global_indices = prepared.cell_global_indices
        # Add any top-level assignments discoverable in this file's source
        self._seed_symbols_from_source(prepared.source)
        self._process_prepared(prepared)
        # Flush all DataFrameNodes registered in the tracker to the subgraph
        self._subgraph.dataframes.extend(self.tracker.all_nodes())
        return self._subgraph

    # ------------------------------------------------------------------ #
    # Symbol table seeding                                                 #
    # ------------------------------------------------------------------ #

    def _seed_symbols_from_source(self, source: str) -> None:
        try:
            tree = ast.parse(source, filename=self.rel_path)
            self.symbols.update_from_ast(tree)
        except SyntaxError:
            pass

    # ------------------------------------------------------------------ #
    # Python AST processing                                                #
    # ------------------------------------------------------------------ #

    def _process_prepared(self, prepared: PreparedSource) -> None:
        try:
            tree = ast.parse(prepared.source, filename=self.rel_path)
        except SyntaxError as e:
            self._warn(0, "syntax-error", f"ast.parse failed: {e}")
            return

        # First pass: collect imported names for opaque-call detection.
        # _imported_fqn maps bare_name → "module.name" so we can emit FQN in OpaqueTransform.
        for stmt in tree.body:
            if isinstance(stmt, ast.ImportFrom):
                module = stmt.module or ""
                for alias in stmt.names:
                    bare = alias.asname if alias.asname else alias.name
                    # Keep the original module.name as FQN; asname is just an alias, FQN stays
                    fqn = f"{module}.{alias.name}" if module and not alias.asname else bare
                    self._imported_fqn[bare] = fqn
            elif isinstance(stmt, ast.Import):
                for alias in stmt.names:
                    bare = alias.asname if alias.asname else alias.name.split(".")[0]
                    self._imported_fqn[bare] = bare

        # Second pass: extract lineage
        for stmt in ast.walk(tree):
            if isinstance(stmt, ast.Assign):
                self._process_assign(stmt)
            elif isinstance(stmt, ast.Expr):
                self._process_expr_stmt(stmt)

    def _process_assign(self, stmt: ast.Assign) -> None:
        """Handle ``varname = <expr>``."""
        if len(stmt.targets) != 1:
            return
        target = stmt.targets[0]
        if not isinstance(target, ast.Name):
            return
        var_name = target.id
        lineno = stmt.lineno

        value = stmt.value
        base, ops = unroll_chain(value)

        # ---- Spark read: spark.table(...) / spark.read.* ------------------
        if is_read_chain(ops) or self._is_spark_table_call(value) or _is_spark_read_base(base):
            node = self._emit_reads(var_name, lineno, base, ops, value)
            if node:
                self.tracker.assign(var_name, node)
            return

        # ---- spark.sql("SELECT ... FROM ...") ----------------------------
        if self._is_spark_sql_call(value):
            node = self._emit_spark_sql(var_name, lineno, value)
            if node:
                self.tracker.assign(var_name, node)
            return

        # ---- Registered sink instantiation (DeltaMergeSink pattern) --------
        if self._try_sink_instantiation(var_name, lineno, value):
            return

        # ---- Registered helper call (trim / suffix rename) ---------------
        helper_result = self._try_helper_call(var_name, lineno, value)
        if helper_result is not None:
            self.tracker.assign(var_name, helper_result)
            return

        # ---- Unregistered imported function call (opaque) ----------------
        opaque_result = self._try_opaque_call(var_name, lineno, value)
        if opaque_result is not None:
            self.tracker.assign(var_name, opaque_result)
            return

        # ---- DataFrame method chain --------------------------------------
        if not ops:
            return  # not a chain — ignore (e.g. plain variable copies)

        # Resolve base to a known DataFrame
        source_id = self._resolve_base_to_id(base)
        if source_id is None:
            return

        self._process_chain(var_name, lineno, source_id, ops)

    def _process_expr_stmt(self, stmt: ast.Expr) -> None:
        """Handle bare expression statements — mostly write calls."""
        value = stmt.value
        if not isinstance(value, ast.Call):
            return

        # sink.run(df)  pattern for registered sinks
        if (
            isinstance(value.func, ast.Attribute)
            and value.func.attr == "run"
            and isinstance(value.func.value, ast.Name)
        ):
            sink_var = value.func.value.id
            if sink_var in self._pending_sinks:
                df_arg = value.args[0] if value.args else None
                df_id = self._resolve_base_to_id(df_arg) if df_arg else None
                if df_id:
                    self._emit_sink_writes(sink_var, df_id, stmt.lineno)
                return

        # Direct write chains:  (df.write.format(...).saveAsTable(...))
        base, ops = unroll_chain(value)
        if is_write_chain(ops):
            df_source_id = self._resolve_base_to_id(base)
            if df_source_id:
                self._emit_writes_from_chain(df_source_id, ops, stmt.lineno)

    # ------------------------------------------------------------------ #
    # Chain processing (the core loop)                                    #
    # ------------------------------------------------------------------ #

    def _process_chain(
        self,
        var_name: str,
        lineno: int,
        source_id: str,
        ops: list[ChainOp],
    ) -> None:
        """Process a method chain and emit edges.

        Creates the final target DataFrameNode and, where the chain has
        operations of different types, intermediate anonymous nodes at each
        type boundary.
        """
        # Separate write ops from transform ops
        transform_ops = [op for op in ops if op.family not in ("write_chain", "unknown")]
        write_ops = [op for op in ops if op.family == "write_chain"]

        if not transform_ops and not write_ops:
            return

        # Build the final (assignment) target node
        final_node = DataFrameNode(
            id=f"df:{self.rel_path}:{self._node_prefix(lineno)}:{var_name}",
            file=self.rel_path,
            var_name=var_name,
            lineno=lineno,
        )
        self.tracker.assign(var_name, final_node)

        if not transform_ops:
            # Pure write chain — just emit writes, no DataFrame produced
            self._emit_writes_from_chain(source_id, write_ops, lineno)
            return

        groups = group_by_family(transform_ops)

        current_source = source_id
        for g_idx, group in enumerate(groups):
            is_last = g_idx == len(groups) - 1
            group_family = group[0].family
            # Normalise agg families
            if group_family in ("agg_start", "agg_end"):
                group_family = "aggregates"

            if is_last:
                current_target = final_node.id
            else:
                anon_id = self.tracker.make_anon_id(self.rel_path, self._node_prefix(group[0].lineno))
                anon_node = DataFrameNode(
                    id=anon_id,
                    file=self.rel_path,
                    var_name=None,
                    lineno=group[0].lineno,
                )
                self.tracker.register(anon_node)
                current_target = anon_id

            # Emit edges for this group
            self._emit_group(group_family, group, current_source, current_target)
            self._propagate_cols(group_family, group, current_source, current_target)
            current_source = current_target

        # Emit any trailing write chain
        if write_ops:
            self._emit_writes_from_chain(current_source, write_ops, lineno)

    def _emit_group(
        self,
        family: str,
        group: list[ChainOp],
        source_id: str,
        target_id: str,
    ) -> None:
        """Dispatch to the per-family edge emitter."""
        if family == "derives":
            for op in group:
                self._emit_derives_op(op, source_id, target_id)
        elif family == "projects":
            self._emit_projects(group, source_id, target_id)
        elif family == "filters":
            self._emit_filters(group[0], source_id, target_id)
        elif family == "joins":
            # Each join is independent; caller should have created separate groups
            for op in group:
                self._emit_join(op, source_id, target_id)
        elif family == "aggregates":
            self._emit_aggregates(group, source_id, target_id)

    def _propagate_cols(
        self,
        family: str,
        group: list[ChainOp],
        source_id: str,
        target_id: str,
    ) -> None:
        """Forward-propagate column sets through schema-preserving transforms.

        Populates the target DataFrameNode.columns in-place. Best-effort:
        produces an empty list if input is unknown.
        """
        source_node = self.tracker.get_node_by_id(source_id)
        target_node = self.tracker.get_node_by_id(target_id)
        if not target_node:
            return

        ev = SafeEvaluator(self.symbols.symbols)
        cols = list(source_node.columns) if (source_node and source_node.columns) else []

        if family == "filters":
            target_node.columns = cols

        elif family == "projects":
            if not cols:
                return
            removed = set()
            for op in group:
                for arg in op.args:
                    removed.add(ev.resolve(arg))
            target_node.columns = [c for c in cols if c not in removed]

        elif family == "derives":
            for op in group:
                if op.method == "withColumn":
                    new_col = ev.resolve(op.positional(0)) if op.positional(0) else None
                    if new_col and new_col not in cols:
                        cols = cols + [new_col]
                elif op.method == "withColumnRenamed":
                    old_col = ev.resolve(op.positional(0)) if op.positional(0) else None
                    new_col = ev.resolve(op.positional(1)) if op.positional(1) else None
                    if new_col:
                        cols = [new_col if c == old_col else c for c in cols]
                        if new_col not in cols:
                            cols = cols + [new_col]
            target_node.columns = cols

        elif family == "joins":
            # Best-effort union of left + right columns minus the right-side
            # duplicate of any single-key (string or USING-style) join column.
            #
            # If the right side is an inline ``.select(...)`` projection (e.g.
            # ``timeline.join(orders.select('order_id','customer_id'), ...)``)
            # the static positional columns are honoured instead of the full
            # right-source column list. Without this, every column of the right
            # source spuriously propagates into the join target and downstream
            # writes — over-counting the silver/gold table schema.
            for op in group:
                right_arg = op.positional(0)
                right_id = self._resolve_base_to_id(right_arg) if right_arg else None
                inline_proj = _extract_inline_select_cols(right_arg)
                if inline_proj:
                    right_cols = list(inline_proj)
                else:
                    right_node = self.tracker.get_node_by_id(right_id) if right_id else None
                    right_cols = list(right_node.columns) if (right_node and right_node.columns) else []
                on_arg = op.get_kwarg("on") or op.positional(1)
                using_keys: set[str] = set()
                if isinstance(on_arg, ast.Constant) and isinstance(on_arg.value, str):
                    using_keys.add(on_arg.value)
                elif isinstance(on_arg, ast.List):
                    for elt in on_arg.elts:
                        if isinstance(elt, ast.Constant) and isinstance(elt.value, str):
                            using_keys.add(elt.value)
                for c in right_cols:
                    if c in using_keys:
                        continue
                    if c not in cols:
                        cols.append(c)
            target_node.columns = cols

        elif family == "aggregates":
            # Output schema = group_keys + agg output cols (already computed by emitter)
            group_keys: list[str] = []
            output_cols: list[str] = []
            for op in group:
                if op.method == "groupBy":
                    for arg in op.args:
                        group_keys.append(ev.resolve(arg))
                elif op.method == "agg":
                    for arg in op.args:
                        if isinstance(arg, ast.Starred):
                            output_cols.append(UNRESOLVED)
                        else:
                            _, _, alias = _parse_agg_call(arg, ev)
                            output_cols.append(alias)
            target_node.columns = [
                c for c in group_keys + output_cols if c
            ]

    # ------------------------------------------------------------------ #
    # Reads                                                                #
    # ------------------------------------------------------------------ #

    def _is_spark_table_call(self, node: ast.expr) -> bool:
        """True for  spark.table(...)."""
        return (
            isinstance(node, ast.Call)
            and isinstance(node.func, ast.Attribute)
            and node.func.attr == "table"
            and isinstance(node.func.value, ast.Name)
            and node.func.value.id == "spark"
        )

    def _is_spark_sql_call(self, node: ast.expr) -> bool:
        """True for  spark.sql(...)."""
        return (
            isinstance(node, ast.Call)
            and isinstance(node.func, ast.Attribute)
            and node.func.attr == "sql"
            and isinstance(node.func.value, ast.Name)
            and node.func.value.id == "spark"
        )

    def _emit_spark_sql(
        self,
        var_name: str,
        lineno: int,
        value: ast.Call,
    ) -> Optional[DataFrameNode]:
        """Parse spark.sql() WITH...SELECT and emit CTE lineage edges."""
        try:
            import sqlglot
            import sqlglot.expressions as exp
        except ImportError:
            return DataFrameNode(
                id=f"df:{self.rel_path}:{self._node_prefix(lineno)}:{var_name}",
                file=self.rel_path,
                var_name=var_name,
                lineno=lineno,
            )

        if not value.args:
            return None
        ev = SafeEvaluator(self.symbols.symbols)
        sql_str = ev.resolve(value.args[0])
        if not isinstance(sql_str, str) or not sql_str.strip():
            return DataFrameNode(
                id=f"df:{self.rel_path}:{self._node_prefix(lineno)}:{var_name}",
                file=self.rel_path,
                var_name=var_name,
                lineno=lineno,
            )

        try:
            statements = sqlglot.parse(sql_str.strip(), dialect="spark")
            parsed = statements[0] if statements else None
        except Exception:
            parsed = None

        output_node = DataFrameNode(
            id=f"df:{self.rel_path}:{self._node_prefix(lineno)}:{var_name}",
            file=self.rel_path,
            var_name=var_name,
            lineno=lineno,
        )

        if parsed is None:
            return output_node

        with_clause = parsed.find(exp.With)
        if not with_clause:
            return output_node

        # cte_name → final DataFrameNode for that CTE
        cte_nodes: dict[str, DataFrameNode] = {}
        # monotonic counter so every CTE node gets a unique lineno-offset ID
        _cte_seq = [0]

        def _cte_lineno() -> int:
            _cte_seq[0] += 1
            return lineno + _cte_seq[0]

        def _make_cte_node(node_name: str) -> DataFrameNode:
            nl = _cte_lineno()
            n = DataFrameNode(
                id=f"df:{self.rel_path}:{self._node_prefix(nl)}:{node_name}",
                file=self.rel_path,
                var_name=node_name,
                lineno=nl,
            )
            self.tracker.register(n)
            return n

        for cte_expr in with_clause.expressions:
            cte_name = cte_expr.alias
            select = cte_expr.this

            from_clause = select.find(exp.From)
            from_tbl = from_clause.find(exp.Table) if from_clause else None
            joins = list(select.find_all(exp.Join))
            group = select.find(exp.Group)

            # SELECT-list parsing:
            #  - bare Column → projected_cols entry (passthrough column from source)
            #  - Alias of an aggregate → output of aggregation (handled below)
            #  - Alias of an expression with a Window → derived window col
            #  - Alias of a non-aggregate expression → derived col
            projected_cols: list[str] = []
            computed_cols: list[tuple[str, Optional[exp.Window]]] = []
            for sel_item in select.selects:
                if isinstance(sel_item, exp.Column):
                    projected_cols.append(sel_item.name)
                elif isinstance(sel_item, exp.Alias) and isinstance(sel_item.this, exp.Column):
                    # `SELECT col AS alias` — projects col through under a new name.
                    # Record the alias name as the surviving output column.
                    projected_cols.append(sel_item.alias)
                elif isinstance(sel_item, exp.Alias):
                    computed_cols.append((sel_item.alias, sel_item.this.find(exp.Window)))

            cte_node = _make_cte_node(f"{cte_name}_cte")

            if from_tbl is None:
                cte_nodes[cte_name] = cte_node
                continue

            from_name = from_tbl.name

            # FROM a catalog table (not a CTE)
            if from_name not in cte_nodes:
                fqn_parts = [p for p in [from_tbl.catalog, from_tbl.db, from_tbl.name] if p]
                fqn = ".".join(fqn_parts) if fqn_parts else from_name
                source_id = f"table:{fqn}"
                table_stub = Table(id=source_id, fqn=fqn, read_by=[self.rel_path])
                self._subgraph.tables_referenced.append(table_stub)
                self._subgraph.edges.append(ReadsEdge(
                    id=self._next_edge_id("r"),
                    file=self.rel_path,
                    lineno=lineno,
                    source=source_id,
                    target=cte_node.id,
                    projected_cols=projected_cols,
                    streaming=False,
                ))
                # Seed the CTE node's column set from the SELECT list so downstream
                # propagation can walk through it.
                cte_node.columns = list(projected_cols)
                cte_nodes[cte_name] = cte_node
                continue

            from_source_id = cte_nodes[from_name].id

            # Aggregation CTE: GROUP BY, no JOINs
            if group and not joins:
                gkeys = [col.name for col in group.find_all(exp.Column)]
                agg_ops_list: list[str] = []
                agg_inputs_list: list[str] = []
                output_cols_list: list[str] = []
                for sel_item in select.selects:
                    if isinstance(sel_item, exp.Alias):
                        output_cols_list.append(sel_item.alias)
                        agg_ops_list.append(type(sel_item.this).__name__.lower())
                        # Extract first column reference inside the aggregate
                        inner_cols = [c.name for c in sel_item.this.find_all(exp.Column)]
                        agg_inputs_list.append(inner_cols[0] if inner_cols else UNRESOLVED)
                self._subgraph.edges.append(AggregatesEdge(
                    id=self._next_edge_id("a"),
                    file=self.rel_path,
                    lineno=lineno,
                    source=from_source_id,
                    target=cte_node.id,
                    group_keys=gkeys,
                    agg_ops=agg_ops_list,
                    agg_inputs=agg_inputs_list,
                    output_cols=output_cols_list,
                ))
                # Output columns = group_keys + aggregate output columns
                cte_node.columns = list(gkeys) + [
                    c for c in output_cols_list if c and c != UNRESOLVED
                ]
                cte_nodes[cte_name] = cte_node
                continue

            # JOIN CTE: create intermediate join node then emit derives
            if joins:
                join_node = _make_cte_node(f"{cte_name}_joined")

                first_join = joins[0]
                right_tbl = first_join.find(exp.Table)
                right_name = right_tbl.name if right_tbl else None
                right_source_id = (
                    cte_nodes[right_name].id if right_name and right_name in cte_nodes
                    else UNRESOLVED
                )

                jside = str(first_join.args.get("side") or "").lower()
                join_type = _parse_join_type(jside or "inner")

                jusing = first_join.args.get("using") or []
                join_keys = [[str(c), str(c)] for c in jusing]

                self._subgraph.edges.append(JoinsEdge(
                    id=self._next_edge_id("j"),
                    file=self.rel_path,
                    lineno=lineno,
                    left_source=from_source_id,
                    right_source=right_source_id,
                    target=join_node.id,
                    join_type=join_type,
                    join_keys=join_keys,
                ))

                # Compose the join_node's column set from the two sides' columns.
                left_cols = list(cte_nodes[from_name].columns) if from_name in cte_nodes else []
                right_cols = (
                    list(cte_nodes[right_name].columns)
                    if right_name and right_name in cte_nodes else []
                )
                # USING(key) coalesces the key column; otherwise both sides' cols carry.
                using_set = {str(c) for c in jusing}
                merged = list(left_cols)
                for c in right_cols:
                    if c in using_set:
                        continue
                    if c not in merged:
                        merged.append(c)
                join_node.columns = merged

                for col_name, window_node in computed_cols:
                    window_spec: Optional[WindowSpec] = None
                    if window_node is not None:
                        order = window_node.args.get("order")
                        order_cols: list[str] = []
                        if order:
                            for ord_item in order.expressions:
                                col_str = str(ord_item.this)
                                desc = type(ord_item).__name__ == "Desc"
                                order_cols.append(f"{col_str} desc" if desc else col_str)
                        window_spec = WindowSpec(partition_cols=[], order_cols=order_cols, frame=None)
                    self._subgraph.edges.append(DerivesEdge(
                        id=self._next_edge_id("d"),
                        file=self.rel_path,
                        lineno=lineno,
                        source=join_node.id,
                        target=cte_node.id,
                        output_col=col_name,
                        window_spec=window_spec,
                    ))

                # cte_node output cols: projected_cols (passthrough) + new derived cols
                cte_node.columns = list(projected_cols) + [
                    cn for cn, _ in computed_cols if cn
                ]
                cte_nodes[cte_name] = cte_node
                continue

            # SELECT without join or group — straight passthrough/projection
            if projected_cols or computed_cols:
                cte_node.columns = list(projected_cols) + [
                    cn for cn, _ in computed_cols if cn
                ]
            else:
                # Fall back to source columns (SELECT * FROM cte)
                src_node = cte_nodes.get(from_name)
                if src_node and src_node.columns:
                    cte_node.columns = list(src_node.columns)

            cte_nodes[cte_name] = cte_node

        # Outer SELECT: projects edge from the final CTE to the output var
        outer_from = parsed.find(exp.From)
        if outer_from:
            outer_tbl = outer_from.find(exp.Table)
            if outer_tbl and outer_tbl.name in cte_nodes:
                source_cte = cte_nodes[outer_tbl.name]
                # Determine kept/removed columns from the outer SELECT.
                # Expand "*" to the source CTE's known column set when available
                # so downstream consumers see the actual columns flowing through.
                outer_selects = list(parsed.selects)
                is_star = any(isinstance(s, exp.Star) for s in outer_selects)
                if is_star and source_cte.columns:
                    kept = list(source_cte.columns)
                elif is_star:
                    kept = ["*"]
                else:
                    kept = [s.alias or str(s) for s in outer_selects]
                self._subgraph.edges.append(ProjectsEdge(
                    id=self._next_edge_id("p"),
                    file=self.rel_path,
                    lineno=lineno,
                    source=source_cte.id,
                    target=output_node.id,
                    removed_cols=[],
                    kept_cols=kept,
                ))
                # Propagate column set to the output DataFrame node
                output_node.columns = [c for c in kept if c != "*"]

        return output_node

    def _emit_reads(
        self,
        var_name: str,
        lineno: int,
        base: ast.expr,
        ops: list[ChainOp],
        original_node: ast.expr,
    ) -> Optional[DataFrameNode]:
        """Emit a ReadsEdge and create the target DataFrameNode.

        If the resolved location looks like a file path (starts with ``/``,
        ``s3://``, ``abfss://``, ``dbfs:``, ``wasbs://``) it is registered as
        an ``ExternalSource``; otherwise as a catalog ``Table``.
        """
        location, streaming = self._resolve_read_fqn(base, ops, original_node)

        # Distinguish ExternalSource (file path) from Table (catalog FQN)
        if _looks_like_path(location):
            source_id = f"ext:{location}"
            ext_source = ExternalSource(
                id=source_id,
                location=location,
                format=self._detect_format(ops),
                read_by=[self.rel_path],
            )
            self._subgraph.external_sources_referenced.append(ext_source)
        else:
            source_id = f"table:{location}"
            table_stub = Table(id=source_id, fqn=location, read_by=[self.rel_path])
            self._subgraph.tables_referenced.append(table_stub)

        df_node = DataFrameNode(
            id=f"df:{self.rel_path}:{self._node_prefix(lineno)}:{var_name}",
            file=self.rel_path,
            var_name=var_name,
            lineno=lineno,
            columns=list(self._table_schema.get(location, [])),
        )

        edge_id = self._next_edge_id("r")
        self._subgraph.edges.append(ReadsEdge(
            id=edge_id,
            file=self.rel_path,
            lineno=lineno,
            source=source_id,
            target=df_node.id,
            streaming=streaming,
        ))
        return df_node

    def _detect_format(self, ops: list[ChainOp]) -> Optional[str]:
        """Extract format string from a read chain's .format() call."""
        ev = SafeEvaluator(self.symbols.symbols)
        for op in ops:
            if op.method == "format":
                return ev.resolve(op.positional(0)) if op.positional(0) else None
        return None

    def _resolve_read_fqn(
        self,
        base: ast.expr,
        ops: list[ChainOp],
        original_node: ast.expr,
    ) -> tuple[str, bool]:
        """Return (fqn_or_path, streaming) for a read chain."""
        ev = SafeEvaluator(self.symbols.symbols)

        # spark.table(fqn)
        if self._is_spark_table_call(original_node) and isinstance(original_node, ast.Call):
            fqn_arg = original_node.args[0] if original_node.args else None
            fqn = ev.resolve(fqn_arg) if fqn_arg else UNRESOLVED
            return fqn, False

        # Detect streaming from base: spark.readStream.xxx
        streaming = (
            isinstance(base, ast.Attribute) and base.attr == "readStream"
        )

        # Walk ops for load() or table()
        for op in ops:
            if op.method in ("load", "table", "insertInto"):
                fqn_arg = op.positional(0)
                return ev.resolve(fqn_arg) if fqn_arg else UNRESOLVED, streaming

        return UNRESOLVED, streaming

    # ------------------------------------------------------------------ #
    # Derives                                                              #
    # ------------------------------------------------------------------ #

    def _emit_derives_op(
        self,
        op: ChainOp,
        source_id: str,
        target_id: str,
    ) -> None:
        """Emit one DerivesEdge for a withColumn / withColumnRenamed / select op."""
        ev = SafeEvaluator(self.symbols.symbols)

        if op.method == "withColumn":
            col_name = ev.resolve(op.positional(0)) if op.positional(0) else UNRESOLVED
            expr_arg = op.positional(1)
            expr_node = self._intern_expr(expr_arg)
            # Lift the column references off the Expression onto the edge so
            # the compact graph sees which input columns feed `col_name`.
            source_cols = list(expr_node.referenced_cols) if expr_node else []
            if not source_cols and expr_arg is not None:
                source_cols = _extract_col_refs(expr_arg)
            edge_id = self._next_edge_id("d")
            self._subgraph.edges.append(DerivesEdge(
                id=edge_id,
                file=self.rel_path,
                lineno=op.lineno,
                source=source_id,
                target=target_id,
                output_col=col_name,
                source_cols=source_cols,
                expr_id=expr_node.id if expr_node else None,
            ))

        elif op.method == "withColumnRenamed":
            old_col = ev.resolve(op.positional(0)) if op.positional(0) else UNRESOLVED
            new_col = ev.resolve(op.positional(1)) if op.positional(1) else UNRESOLVED
            expr_id_val = self._intern_expr_text(f"rename({old_col} → {new_col})", [old_col])
            edge_id = self._next_edge_id("d")
            self._subgraph.edges.append(DerivesEdge(
                id=edge_id,
                file=self.rel_path,
                lineno=op.lineno,
                source=source_id,
                target=target_id,
                output_col=new_col,
                source_cols=[old_col],
                expr_id=expr_id_val,
            ))

    # ------------------------------------------------------------------ #
    # Projects                                                             #
    # ------------------------------------------------------------------ #

    def _emit_projects(
        self,
        group: list[ChainOp],
        source_id: str,
        target_id: str,
    ) -> None:
        ev = SafeEvaluator(self.symbols.symbols)
        removed: list[str] = []
        for op in group:
            for arg in op.args:
                removed.append(ev.resolve(arg))
        lineno = group[0].lineno
        edge_id = self._next_edge_id("p")
        self._subgraph.edges.append(ProjectsEdge(
            id=edge_id,
            file=self.rel_path,
            lineno=lineno,
            source=source_id,
            target=target_id,
            removed_cols=removed,
        ))

    # ------------------------------------------------------------------ #
    # Filters                                                              #
    # ------------------------------------------------------------------ #

    def _emit_filters(
        self,
        op: ChainOp,
        source_id: str,
        target_id: str,
    ) -> None:
        pred_arg = op.positional(0)
        expr_node = self._intern_expr(pred_arg)
        # Lift referenced_cols off the Expression so downstream consumers
        # (compact graph, LLM context) can see WHICH columns the filter touches
        # without needing to chase the expr_id back to its Expression node.
        refs = list(expr_node.referenced_cols) if expr_node else []
        edge_id = self._next_edge_id("f")
        self._subgraph.edges.append(FiltersEdge(
            id=edge_id,
            file=self.rel_path,
            lineno=op.lineno,
            source=source_id,
            target=target_id,
            predicate_id=expr_node.id if expr_node else None,
            referenced_cols=refs,
        ))

    # ------------------------------------------------------------------ #
    # Joins                                                                #
    # ------------------------------------------------------------------ #

    def _emit_join(
        self,
        op: ChainOp,
        left_source: str,
        target_id: str,
    ) -> None:
        """Emit a JoinsEdge.

        The left source is the DataFrame the ``.join()`` is called on.
        The right source is the first positional argument.
        """
        ev = SafeEvaluator(self.symbols.symbols)

        # Right source: first positional arg (another DataFrame variable)
        right_arg = op.positional(0)
        right_id = self._resolve_base_to_id(right_arg) if right_arg else None
        if right_id is None:
            right_id = UNRESOLVED

        # Extract inline projection if right arg is df.select("col1", "col2", ...)
        # This captures the narrowing projection so column-propagation only carries
        # the selected columns into the join target (not all columns of right_source).
        right_projected_cols = _extract_inline_select_cols(right_arg)

        # Join condition: second positional or `on=` kwarg
        on_arg = op.get_kwarg("on") or op.positional(1)

        # Join type: third positional or `how=` kwarg
        how_arg = op.get_kwarg("how") or op.positional(2)
        how_str = ev.resolve(how_arg) if how_arg else "inner"
        join_type = _parse_join_type(how_str)

        # Parse join keys from on= condition
        join_keys = _extract_join_keys(on_arg)

        edge_id = self._next_edge_id("j")
        self._subgraph.edges.append(JoinsEdge(
            id=edge_id,
            file=self.rel_path,
            lineno=op.lineno,
            left_source=left_source,
            right_source=right_id,
            target=target_id,
            join_type=join_type,
            join_keys=join_keys,
            right_projected_cols=right_projected_cols,
        ))

    # ------------------------------------------------------------------ #
    # Aggregates                                                           #
    # ------------------------------------------------------------------ #

    def _emit_aggregates(
        self,
        group: list[ChainOp],
        source_id: str,
        target_id: str,
    ) -> None:
        """Emit an AggregatesEdge from a groupBy().agg() pair."""
        ev = SafeEvaluator(self.symbols.symbols)

        group_keys: list[str] = []
        agg_ops: list[str] = []
        agg_inputs: list[str] = []
        output_cols: list[str] = []
        dynamic = False
        dynamic_note: Optional[str] = None

        for op in group:
            if op.method == "groupBy":
                for arg in op.args:
                    group_keys.append(ev.resolve(arg))

            elif op.method == "agg":
                for arg in op.args:
                    # Star-unpack: *aggregations → dynamic
                    if isinstance(arg, ast.Starred):
                        dynamic = True
                        dynamic_note = (
                            "agg list star-unpacked from a runtime-built variable; "
                            "column list cannot be enumerated statically"
                        )
                        agg_ops.append(UNRESOLVED)
                        agg_inputs.append(UNRESOLVED)
                        output_cols.append(UNRESOLVED)
                    else:
                        fn, inp, alias = _parse_agg_call(arg, ev)
                        agg_ops.append(fn)
                        agg_inputs.append(inp)
                        output_cols.append(alias)

        lineno = group[0].lineno
        edge_id = self._next_edge_id("a")
        self._subgraph.edges.append(AggregatesEdge(
            id=edge_id,
            file=self.rel_path,
            lineno=lineno,
            source=source_id,
            target=target_id,
            group_keys=group_keys,
            agg_ops=agg_ops,
            agg_inputs=agg_inputs,
            output_cols=output_cols,
            dynamic=dynamic,
            dynamic_note=dynamic_note if dynamic else None,
        ))

        if dynamic:
            self._warn(
                lineno,
                "dynamic-aggregation",
                f"agg list contains star-unpacked runtime variable in {self.rel_path}:{lineno}",
            )

    # ------------------------------------------------------------------ #
    # Writes                                                               #
    # ------------------------------------------------------------------ #

    def _emit_writes_from_chain(
        self,
        source_df_id: str,
        ops: list[ChainOp],
        lineno: int,
    ) -> None:
        """Emit a WritesEdge from a write chain."""
        ev = SafeEvaluator(self.symbols.symbols)
        write_op = find_write_op(ops)
        if write_op is None:
            return

        # Resolve target FQN
        fqn_arg = write_op.positional(0)
        fqn = ev.resolve(fqn_arg) if fqn_arg else UNRESOLVED

        # Resolve mode
        mode = WriteMode.UNRESOLVED
        for op in ops:
            if op.method == "mode":
                mode_str = ev.resolve(op.positional(0)) if op.positional(0) else UNRESOLVED
                mode = _parse_write_mode(mode_str)

        # Resolve format
        fmt: Optional[str] = None
        for op in ops:
            if op.method == "format":
                fmt = ev.resolve(op.positional(0)) if op.positional(0) else None

        streaming = any(op.method == "writeStream" for op in ops)
        # Streaming writes have no explicit .mode() call; the semantic default is append
        if streaming and mode == WriteMode.UNRESOLVED:
            mode = WriteMode.APPEND

        table_id = f"table:{fqn}"
        table_stub = Table(id=table_id, fqn=fqn, written_by=[self.rel_path])
        self._subgraph.tables_referenced.append(table_stub)

        edge_id = self._next_edge_id("w")
        self._subgraph.edges.append(WritesEdge(
            id=edge_id,
            file=self.rel_path,
            lineno=lineno,
            source=source_df_id,
            target=table_id,
            mode=mode,
            format=fmt,
            streaming=streaming,
        ))

    # ------------------------------------------------------------------ #
    # Registered helper calls                                              #
    # ------------------------------------------------------------------ #

    def _try_helper_call(
        self,
        var_name: str,
        lineno: int,
        value: ast.expr,
    ) -> Optional[DataFrameNode]:
        """Check if value is a call to a registered helper; emit edge if so."""
        if not isinstance(value, ast.Call):
            return None

        func_name = _extract_func_name(value.func)
        spec = self.helpers.get(func_name)
        if spec is None:
            return None

        # Resolve the source DataFrame (first positional arg)
        df_arg = value.args[0] if value.args else None
        source_id = self._resolve_base_to_id(df_arg) if df_arg else None
        if source_id is None:
            return None

        target_node = DataFrameNode(
            id=f"df:{self.rel_path}:{self._node_prefix(lineno)}:{var_name}",
            file=self.rel_path,
            var_name=var_name,
            lineno=lineno,
        )

        # Always propagate input columns onto the result node so downstream
        # transforms see the full column set. Passthrough preserves names
        # verbatim; suffix_rename remaps them below.
        source_node_lookup = self.tracker.get_node_by_id(source_id)
        if source_node_lookup and source_node_lookup.columns:
            if spec.kind == "passthrough":
                target_node.columns = list(source_node_lookup.columns)

        if spec.kind == "passthrough":
            edge_id = self._next_edge_id("o")
            self._subgraph.edges.append(OpaqueTransformEdge(
                id=edge_id,
                file=self.rel_path,
                lineno=lineno,
                source=source_id,
                target=target_node.id,
                operator=spec.qualified_name,
                opaque_kind=OpaqueKind.PASSTHROUGH,
                is_passthrough=True,
            ))

        elif spec.kind == "suffix_rename":
            ev = SafeEvaluator(self.symbols.symbols)
            suffix_idx = spec.suffix_arg if spec.suffix_arg is not None else 1
            suffix_arg = value.args[suffix_idx] if suffix_idx < len(value.args) else None
            suffix = ev.resolve(suffix_arg) if suffix_arg else UNRESOLVED

            # Look up source columns from the source DataFrameNode
            source_node = self.tracker.get_node_by_id(source_id)
            cols = source_node.columns if source_node else []
            renamed_cols: list[str] = []
            for col in cols:
                out_col = f"{col}{suffix}" if not suffix.startswith(UNRESOLVED) else UNRESOLVED
                renamed_cols.append(out_col)
                edge_id = self._next_edge_id("d")
                self._subgraph.edges.append(DerivesEdge(
                    id=edge_id,
                    file=self.rel_path,
                    lineno=lineno,
                    source=source_id,
                    target=target_node.id,
                    output_col=out_col,
                    source_cols=[col],
                ))
            target_node.columns = renamed_cols

        return target_node

    # ------------------------------------------------------------------ #
    # Unregistered imported function calls (opaque fallback)              #
    # ------------------------------------------------------------------ #

    def _try_opaque_call(
        self,
        var_name: str,
        lineno: int,
        value: ast.expr,
    ) -> Optional[DataFrameNode]:
        """Detect unregistered imported-function calls that return DataFrames.

        Only fires for module-qualified imports like
        ``utils.event_parsers.parse_event_payload(df)`` — NOT for DataFrame
        method calls like ``df.join(...)`` or ``df.withColumn(...)``.
        """
        if not isinstance(value, ast.Call):
            return None

        func_name = _extract_func_name(value.func)
        if not func_name:
            return None

        # Qualified call: utils.event_parsers.parse_event_payload(df)
        is_qualified = "." in func_name
        # Bare imported name: parse_event_payload(df)
        is_imported_bare = (not is_qualified) and (func_name in self._imported_fqn)

        if not is_qualified and not is_imported_bare:
            return None  # looks like a built-in or local def — skip

        # If the root of a qualified call is a known DataFrame variable, it's a
        # method call (df.join, df.filter, etc.) — not an opaque import call.
        if is_qualified:
            root_name = func_name.split(".")[0]
            if self.tracker.is_known(root_name):
                return None

        # Is the first argument a known DataFrame?
        df_arg = value.args[0] if value.args else None
        if df_arg is None:
            return None
        source_id = self._resolve_base_to_id(df_arg)
        if source_id is None:
            return None

        target_node = DataFrameNode(
            id=f"df:{self.rel_path}:{self._node_prefix(lineno)}:{var_name}",
            file=self.rel_path,
            var_name=var_name,
            lineno=lineno,
        )

        # Resolve the operator to a fully-qualified name when imported bare
        operator = self._imported_fqn.get(func_name, func_name) if not is_qualified else func_name

        edge_id = self._next_edge_id("o")
        self._subgraph.edges.append(OpaqueTransformEdge(
            id=edge_id,
            file=self.rel_path,
            lineno=lineno,
            source=source_id,
            target=target_node.id,
            operator=operator,
            opaque_kind=OpaqueKind.UNKNOWN,
            is_passthrough=False,
        ))

        self._warn(
            lineno,
            "opaque-call-fallback",
            f"Unregistered function '{operator}' called with DataFrame arg; "
            f"column-set change across this call is unknown.",
        )

        return target_node

    # ------------------------------------------------------------------ #
    # Sink patterns (DeltaMergeSink)                                       #
    # ------------------------------------------------------------------ #

    def _try_sink_instantiation(
        self,
        var_name: str,
        lineno: int,
        value: ast.expr,
    ) -> bool:
        """Detect  sink = SinkClass(target_table=..., mode=...) patterns.

        If *value* is a call to a registered sink class, record the kwargs
        in ``_pending_sinks`` and return True.  Returns False otherwise.
        """
        if not isinstance(value, ast.Call):
            return False

        # The function must be a simple Name (not a method call)
        if not isinstance(value.func, ast.Name):
            return False

        class_name = value.func.id
        spec = self.sinks.get(class_name)
        if spec is None:
            return False

        ev = SafeEvaluator(self.symbols.symbols)

        # Extract target table and mode from kwargs
        kwargs: dict[str, str] = {}
        for kw in value.keywords:
            if kw.arg == spec.target_kwarg:
                kwargs["target"] = ev.resolve(kw.value)
            elif kw.arg == spec.mode_kwarg:
                kwargs["mode"] = ev.resolve(kw.value)
            elif spec.merge_keys_kwarg and kw.arg == spec.merge_keys_kwarg:
                # merge_keys is a list literal — keep as list, not comma-string
                if isinstance(kw.value, ast.List):
                    kwargs["merge_keys"] = [
                        ev.resolve(elt) for elt in kw.value.elts
                    ]

        kwargs.setdefault("target", UNRESOLVED)
        kwargs.setdefault("mode", spec.default_mode)
        kwargs["sink_class"] = class_name

        self._pending_sinks[var_name] = kwargs
        return True

    def _emit_sink_writes(
        self,
        sink_var: str,
        df_source_id: str,
        lineno: int,
    ) -> None:
        """Emit a WritesEdge for a pending sink.run(df) call."""
        info = self._pending_sinks.get(sink_var)
        if info is None:
            return

        fqn = info.get("target", UNRESOLVED)
        mode_str = info.get("mode", UNRESOLVED)
        sink_class = info.get("sink_class")
        merge_keys = info.get("merge_keys") or []

        table_id = f"table:{fqn}"
        table_stub = Table(id=table_id, fqn=fqn, written_by=[self.rel_path])
        self._subgraph.tables_referenced.append(table_stub)

        edge_id = self._next_edge_id("w")
        self._subgraph.edges.append(WritesEdge(
            id=edge_id,
            file=self.rel_path,
            lineno=lineno,
            source=df_source_id,
            target=table_id,
            mode=_parse_write_mode(mode_str),
            sink_class=sink_class,
            merge_keys=merge_keys,
        ))

    # ------------------------------------------------------------------ #
    # SQL DDL (populate Table.columns)                                    #
    # ------------------------------------------------------------------ #

    def _extract_sql(self) -> None:
        """Parse a .sql file and extract CREATE TABLE column definitions."""
        try:
            import sqlglot
        except ImportError:
            self._warn(0, "missing-dependency", "sqlglot not installed; SQL parsing skipped")
            return

        sql = self.path.read_text(encoding="utf-8")
        try:
            statements = sqlglot.parse(sql)
        except Exception as e:
            self._warn(0, "sql-parse-error", f"sqlglot failed: {e}")
            return

        for stmt in statements:
            if stmt is None:
                continue
            # CREATE TABLE
            if stmt.key == "create":
                self._handle_create_table(stmt)

    def _handle_create_table(self, stmt: object) -> None:
        """Extract a Table stub from a CREATE TABLE statement."""
        try:
            import sqlglot.expressions as exp
            if not isinstance(stmt, exp.Create):
                return
            table_expr = stmt.find(exp.Table)
            if table_expr is None:
                return

            # Build FQN
            parts = []
            for attr in ("catalog", "db", "name"):
                val = getattr(table_expr, attr, None)
                if val:
                    parts.append(str(val))
            fqn = ".".join(parts) if parts else UNRESOLVED

            # Extract columns
            cols: list[Column] = []
            schema = stmt.find(exp.Schema)
            if schema:
                for col_def in schema.find_all(exp.ColumnDef):
                    col_name = col_def.name
                    dtype_expr = col_def.find(exp.DataType)
                    dtype = str(dtype_expr) if dtype_expr else UNRESOLVED
                    cols.append(Column(name=col_name, dtype=dtype.lower()))

            table_id = f"table:{fqn}"
            stub = Table(id=table_id, fqn=fqn, columns=cols)
            self._subgraph.tables_referenced.append(stub)

        except Exception as e:
            self._warn(0, "sql-parse-error", f"Error processing CREATE TABLE: {e}")

    # ------------------------------------------------------------------ #
    # Expression interning                                                 #
    # ------------------------------------------------------------------ #

    def _intern_expr(self, node: Optional[ast.expr]) -> Optional[Expression]:
        """Intern an AST expression node; return the Expression object or None."""
        if node is None:
            return None
        text = ast.unparse(node)
        return self._get_or_create_expr(text, _extract_col_refs(node))

    def _intern_expr_text(self, text: str, refs: list[str]) -> str:
        """Intern by text string; return the expr_id (str)."""
        return self._get_or_create_expr(text, refs).id

    def _get_or_create_expr(self, text: str, refs: list[str]) -> Expression:
        """Return existing Expression for *text*, or create and register a new one."""
        if text in self._expr_cache:
            return self._expr_cache[text]
        self._expr_counter += 1
        expr = Expression(
            id=f"expr:e{self._expr_counter:02d}",
            text=text,
            referenced_cols=refs,
        )
        self._expr_cache[text] = expr
        self._subgraph.expressions.append(expr)
        return expr

    # ------------------------------------------------------------------ #
    # Helpers                                                              #
    # ------------------------------------------------------------------ #

    def _resolve_base_to_id(self, node: Optional[ast.expr]) -> Optional[str]:
        """Resolve an AST node to a DataFrameNode ID via the tracker.

        Handles:
        - ``Name("orders")``  → direct tracker lookup
        - ``Attribute(Name("orders"), "write")``  → strip attribute, recurse
          (covers ``df.write``, ``df.writeStream``, ``df.groupBy``, etc.)
        - ``Call(Attribute(Name("orders"), "select"), ...)``  → inline method
          chain on a known DataFrame (e.g. ``orders_df.select("a","b")`` used
          as a join argument). Resolve to the receiver's ID so the upstream
          DataFrame is preserved as the lineage source even when the inline
          projection is not assigned to a variable. Without this, joins like
          ``timeline.join(orders_df.select("order_id","customer_id"), ...)``
          emit ``right_source=<unresolved>``.
        """
        if node is None:
            return None
        if isinstance(node, ast.Name):
            return self.tracker.get_id(node.id)
        if isinstance(node, ast.Attribute):
            # Strip any chained attribute access and resolve the root object.
            # This handles df.write, df.writeStream, df.select etc. where the
            # DataFrame is the leftmost object, not the accessor.
            return self._resolve_base_to_id(node.value)
        if isinstance(node, ast.Call):
            # spark.table(...) → not a variable reference
            if self._is_spark_table_call(node):
                return None
            # Method-chain call on something: recurse into the receiver.
            # For ``orders_df.select("order_id", "customer_id")`` the func is
            # ``Attribute(value=Name("orders_df"), attr="select")`` and we want
            # ``orders_df``'s ID. For unrelated calls (e.g. ``F.col(...)``,
            # ``helper(df)``) the receiver chain bottoms out at a non-tracker
            # name and we still return None — safe.
            if isinstance(node.func, ast.Attribute):
                return self._resolve_base_to_id(node.func.value)
        return None

    def _next_edge_id(self, prefix: str) -> str:
        self._edge_counter += 1
        return f"e:{prefix}:{self.rel_path.replace('/', ':').replace('.py','').replace('.ipynb','')}:{self._edge_counter:03d}"

    def _warn(self, lineno: int, category: str, message: str) -> None:
        self._subgraph.warnings.append(GraphWarning(
            file=self.rel_path,
            lineno=lineno or None,
            category=category,
            message=message,
        ))


# ---------------------------------------------------------------------------
# Module-level helpers
# ---------------------------------------------------------------------------


_PATH_PREFIXES = ("/", "s3://", "s3a://", "abfss://", "abfs://", "wasbs://",
                  "dbfs:/", "gs://", "hdfs://")


def _looks_like_path(location: str) -> bool:
    """True when *location* looks like a file-system path rather than a catalog FQN."""
    if location.startswith(UNRESOLVED):
        return False
    return any(location.startswith(p) for p in _PATH_PREFIXES)


def _is_spark_read_base(base: ast.expr) -> bool:
    """True when base is ``spark.read`` or ``spark.readStream`` (attribute, not call)."""
    return (
        isinstance(base, ast.Attribute)
        and base.attr in ("read", "readStream")
        and isinstance(base.value, ast.Name)
        and base.value.id == "spark"
    )


def _extract_func_name(func_node: ast.expr) -> str:
    """Extract qualified function name from a Call's func node."""
    if isinstance(func_node, ast.Name):
        return func_node.id
    if isinstance(func_node, ast.Attribute):
        prefix = _extract_func_name(func_node.value)
        return f"{prefix}.{func_node.attr}" if prefix else func_node.attr
    return ""


def _extract_col_refs(node: ast.expr) -> list[str]:
    """Heuristically extract column name strings from an expression AST."""
    refs: list[str] = []
    for n in ast.walk(node):
        # F.col("name") or col("name")
        if (
            isinstance(n, ast.Call)
            and isinstance(n.func, ast.Attribute)
            and n.func.attr == "col"
            and n.args
            and isinstance(n.args[0], ast.Constant)
            and isinstance(n.args[0].value, str)
        ):
            refs.append(n.args[0].value)
        # df["col_name"]
        elif (
            isinstance(n, ast.Subscript)
            and isinstance(n.slice, ast.Constant)
            and isinstance(n.slice.value, str)
        ):
            refs.append(n.slice.value)
    return list(dict.fromkeys(refs))  # deduplicate preserving order


def _parse_join_type(how: str) -> JoinType:
    mapping = {
        "inner": JoinType.INNER,
        "left": JoinType.LEFT,
        "left_outer": JoinType.LEFT,
        "right": JoinType.RIGHT,
        "right_outer": JoinType.RIGHT,
        "full": JoinType.FULL,
        "full_outer": JoinType.FULL,
        "outer": JoinType.FULL,
        "cross": JoinType.CROSS,
        "left_semi": JoinType.LEFT_SEMI,
        "left_anti": JoinType.LEFT_ANTI,
    }
    return mapping.get(how.lower(), JoinType.UNRESOLVED)


def _parse_write_mode(mode: str) -> WriteMode:
    mapping = {
        "overwrite": WriteMode.OVERWRITE,
        "append": WriteMode.APPEND,
        "merge": WriteMode.MERGE,
        "ignore": WriteMode.IGNORE,
        "error": WriteMode.ERROR,
        "errorifexists": WriteMode.ERROR,
    }
    return mapping.get(mode.lower(), WriteMode.UNRESOLVED)


def _extract_inline_select_cols(arg: Optional[ast.expr]) -> list[str]:
    """If *arg* is ``<something>.select("col1", "col2", ...)``, return those col names.

    Returns ``[]`` for any other AST shape — meaning "no inline projection
    detected; downstream should fall back to the source's full column list."

    Handles only the static positional-string form. Dynamic forms like
    ``df.select(*cols)`` or ``df.select(F.col("x"))`` return ``[]`` (caller
    falls back to full source columns, which is the conservative choice).
    """
    if not isinstance(arg, ast.Call):
        return []
    if not isinstance(arg.func, ast.Attribute):
        return []
    if arg.func.attr != "select":
        return []
    cols: list[str] = []
    for a in arg.args:
        if isinstance(a, ast.Constant) and isinstance(a.value, str):
            cols.append(a.value)
        else:
            # Non-string arg (e.g. F.col(...), *list_expr) — bail; caller falls
            # back to the source's full column list rather than emit a partial
            # projection that could mislead downstream consumers.
            return []
    return cols


def _extract_join_keys(on_arg: Optional[ast.expr]) -> list[tuple[str, str]]:
    """Best-effort extraction of join key pairs from the on= argument."""
    if on_arg is None:
        return []

    # on="customer_id"  (single string key — same column name on both sides)
    if isinstance(on_arg, ast.Constant) and isinstance(on_arg.value, str):
        return [(on_arg.value, on_arg.value)]

    # on=["key1", "key2"]
    if isinstance(on_arg, ast.List):
        keys = []
        for elt in on_arg.elts:
            if isinstance(elt, ast.Constant) and isinstance(elt.value, str):
                keys.append((elt.value, elt.value))
        return keys

    # on=df1["col"] == df2["col"]  or  F.col("col") == F.col("col")
    if isinstance(on_arg, ast.Compare) and on_arg.comparators:
        left_col = _col_from_expr(on_arg.left)
        right_col = _col_from_expr(on_arg.comparators[0])
        if left_col and right_col:
            return [(left_col, right_col)]

    return []


def _col_from_expr(node: ast.expr) -> Optional[str]:
    """Extract column name from F.col("x") / df["x"] / Name."""
    # F.col("x") or col("x")
    if (
        isinstance(node, ast.Call)
        and isinstance(node.func, ast.Attribute)
        and node.func.attr == "col"
        and node.args
        and isinstance(node.args[0], ast.Constant)
    ):
        return node.args[0].value
    # df["x"]
    if isinstance(node, ast.Subscript) and isinstance(node.slice, ast.Constant):
        return node.slice.value
    # bare Name
    if isinstance(node, ast.Name):
        return node.id
    return None


def _parse_agg_call(
    node: ast.expr,
    ev: SafeEvaluator,
) -> tuple[str, str, str]:
    """Parse a single agg argument like F.sum("col").alias("total").
    Returns (agg_func_name, agg_input_col, output_col_name).

    agg_input_col is the column the aggregate consumes, e.g. 'total_amount'
    for F.sum('total_amount'). Returns UNRESOLVED when the input cannot be
    resolved (e.g., count('*') or a complex expression argument).
    """
    alias_name = UNRESOLVED
    inner = node

    # Strip .alias(...)
    if (
        isinstance(inner, ast.Call)
        and isinstance(inner.func, ast.Attribute)
        and inner.func.attr == "alias"
        and inner.args
    ):
        alias_name = ev.resolve(inner.args[0])
        inner = inner.func.value

    # F.sum("col") / F.count("col") / etc.
    func_name = UNRESOLVED
    agg_input = UNRESOLVED
    if isinstance(inner, ast.Call) and isinstance(inner.func, ast.Attribute):
        func_name = inner.func.attr
        if inner.args:
            # First positional arg is the aggregated column. Resolve string
            # literals, F.col("x"), df["x"], or bare names.
            arg0 = inner.args[0]
            resolved = ev.resolve(arg0)
            if isinstance(resolved, str) and resolved and resolved != UNRESOLVED:
                agg_input = resolved
            else:
                col_ref = _col_from_expr(arg0)
                if col_ref:
                    agg_input = col_ref
                else:
                    # Fallback: walk the expr for any column reference
                    refs = _extract_col_refs(arg0)
                    if refs:
                        agg_input = refs[0]

    return func_name, agg_input, alias_name
