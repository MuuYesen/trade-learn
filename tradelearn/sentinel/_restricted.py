"""Structured, restricted read access on top of ``QueryClient``: select / where / aggregate over registered views.

Nothing here accepts free SQL. ``RestrictedQuery`` builds one ``SELECT`` from structured arguments and always adds
the caller's ``binding_id`` and ``generation`` (bound parameters) and the day range; view and column names must come
from ``describe()``; the three key columns are never selectable or filterable. Row and character caps apply to
every result. ``lq-query``'s own SQL admission still checks the statement a second time.
"""
import re

HIDDEN = frozenset({"tenant_id", "binding_id", "generation"})
OPERATORS = ("=", "<>", "<", ">", "<=", ">=")
AGGREGATES = ("count", "sum", "avg", "min", "max")
MAX_ROWS = 200
MAX_CHARS = 30_000

_IDENT = re.compile(r"^[a-z_][a-z0-9_]{0,62}$")
_AGG = re.compile(r"^(count|sum|avg|min|max)\(\s*(\*|[a-z_][a-z0-9_]*)\s*\)$")
_DAY = re.compile(r"^[0-9]{8}$")
_DAY_DASH = re.compile(r"^[0-9]{4}-[0-9]{2}-[0-9]{2}$")


def parse_day(value):
    """One day parser for ``QueryClient.files`` and ``RestrictedQuery``: ``YYYYMMDD``, ``YYYY-MM-DD``, or a ``date``.

    Returns ``YYYYMMDD``. ``datetime`` is refused (a day is a calendar date, not a timestamp).
    """
    import datetime as dt

    if isinstance(value, dt.datetime):
        raise ValueError("day must be YYYYMMDD or YYYY-MM-DD")
    if isinstance(value, dt.date):
        return value.strftime("%Y%m%d")
    if not isinstance(value, str):
        raise ValueError("day must be YYYYMMDD or YYYY-MM-DD")
    text = value.strip()
    if _DAY.fullmatch(text):
        return text
    if _DAY_DASH.fullmatch(text):
        return text.replace("-", "")
    raise ValueError("day must be YYYYMMDD or YYYY-MM-DD")


class QueryRejected(ValueError):
    """The structured request is not allowed; the message is safe to show to a user or model (no internals)."""


class RestrictedQuery:
    """``RestrictedQuery(client, binding_id, generation, start="20261201", end="20261207")``.

    ``client`` is any object with ``describe()`` and ``sql(statement, parameters)`` returning the service's JSON
    (``QueryClient`` of either kind). ``start`` / ``end`` accept ``YYYYMMDD`` or ``YYYY-MM-DD`` and are required and bound the
    ``day`` column of every view that has one. ``generation`` is passed through exactly as ``describe()`` reports it.
    """

    def __init__(self, client, binding_id, generation, start, end, *, max_rows=MAX_ROWS, max_chars=MAX_CHARS):
        if not isinstance(binding_id, str) or not binding_id:
            raise ValueError("binding_id is required")
        self._client, self._binding, self._generation = client, binding_id, generation
        self._start, self._end = self._day(start), self._day(end)
        if self._start > self._end:
            raise ValueError("start is after end")
        self._max_rows, self._max_chars = int(max_rows), int(max_chars)
        self._views = None

    @staticmethod
    def _day(value):
        return parse_day(value)

    # ---- registered views, from describe(), fetched once ----
    def views(self):
        """``{view: {"schema", "columns" (key columns hidden), "definitions", "undefined_columns"}}`` for the bounded views.

        The first registered source is the metadata table with unbounded jsonb, so it is never offered here.
        """
        if self._views is None:
            views = {}
            for item in (self._client.describe().get("sources") or [])[1:]:
                schema, relation, columns = item.get("schema"), item.get("relation"), item.get("columns")
                if not (isinstance(schema, str) and isinstance(relation, str) and isinstance(columns, list)
                        and _IDENT.match(schema) and _IDENT.match(relation)):
                    continue
                columns = [c for c in columns if isinstance(c, str) and _IDENT.match(c)]
                if not {"binding_id", "generation"} <= set(columns):
                    continue
                definitions = item.get("definitions") if isinstance(item.get("definitions"), dict) else {}
                views[relation] = {
                    "schema": schema, "all_columns": columns,
                    "columns": [c for c in columns if c not in HIDDEN],
                    "definitions": {c: definitions[c] for c in columns if c not in HIDDEN and isinstance(definitions.get(c), str)},
                    "undefined_columns": [c for c in columns if c not in HIDDEN and not isinstance(definitions.get(c), str)],
                }
            self._views = views
        return self._views

    # ---- structured arguments -> one SELECT ----
    @staticmethod
    def _column(name, columns, what):
        if not isinstance(name, str) or not _IDENT.match(name) or name in HIDDEN or name not in columns:
            raise QueryRejected(f"{what} 列不可用：{str(name)[:40]}")
        return name

    def _expression(self, text, columns, what):
        if not isinstance(text, str):
            raise QueryRejected(f"{what} 无效")
        text = text.strip().lower()
        match = _AGG.match(text)
        if match:
            agg, column = match.groups()
            if column == "*":
                if agg != "count":
                    raise QueryRejected(f"{what} 无效：只有 count 可用 *")
                return "count(*)", "count_all"
            self._column(column, columns, what)
            return f"{agg}({column})", f"{agg}_{column}"
        self._column(text, columns, what)
        return text, None

    def build(self, args):
        """Return ``(statement, parameters)`` for ``{"view", "select", "where", "group_by", "order_by", "limit"}``."""
        if not isinstance(args, dict) or set(args) - {"view", "select", "where", "group_by", "order_by", "limit"}:
            raise QueryRejected("query 参数无效")
        view, registry = args.get("view"), self.views()
        if not isinstance(view, str) or view not in registry:
            raise QueryRejected("视图不可用，请先 describe 并只用其中列出的视图")
        entry = registry[view]
        columns = entry["columns"]
        select = args.get("select")
        if not isinstance(select, list) or not 1 <= len(select) <= 8:
            raise QueryRejected("select 需要 1–8 项")
        parts = []
        for item in select:
            expression, alias = self._expression(item, columns, "select")
            parts.append(f"{expression} AS {alias}" if alias else expression)
        params = [self._binding, self._generation]
        conditions = ["binding_id = $1", "generation = $2"]  # forced: the caller's binding and generation
        if "day" in entry["all_columns"]:  # forced: the page / report range
            params += [self._start, self._end]
            conditions += ["day >= $3", "day <= $4"]
        where = args.get("where") or []
        if not isinstance(where, list) or len(where) > 8:
            raise QueryRejected("where 最多 8 项")
        for condition in where:
            if not isinstance(condition, list) or len(condition) != 3 or condition[1] not in OPERATORS:
                raise QueryRejected("where 项须为 [列, 比较符, 值]，比较符限 = <> < > <= >=")
            column, operator, value = condition
            if not isinstance(column, str):
                raise QueryRejected("where 列无效")
            column = self._column(column.strip().lower(), columns, "where")
            if isinstance(value, bool) or not isinstance(value, (str, int, float)):
                raise QueryRejected("where 值无效")
            if isinstance(value, str) and (len(value) > 200 or "\x00" in value):
                raise QueryRejected("where 值无效")
            params.append(str(value) if isinstance(value, float) else value)
            conditions.append(f"{column} {operator} ${len(params)}")
        statement = f"SELECT {', '.join(parts)} FROM {entry['schema']}.{view} WHERE {' AND '.join(conditions)}"
        group_by = args.get("group_by") or []
        if not isinstance(group_by, list) or len(group_by) > 4:
            raise QueryRejected("group_by 最多 4 列")
        if group_by:
            statement += " GROUP BY " + ", ".join(self._column(str(g).strip().lower(), columns, "group_by") for g in group_by)
        order_by = args.get("order_by") or []
        if not isinstance(order_by, list) or len(order_by) > 3:
            raise QueryRejected("order_by 最多 3 项")
        orders = []
        for item in order_by:
            if not isinstance(item, str):
                raise QueryRejected("order_by 无效")
            direction, text = "", item.strip().lower()
            for word in ("asc", "desc"):
                if text.endswith(" " + word):
                    text, direction = text[: -len(word)].strip(), " " + word.upper()
            orders.append(self._expression(text, columns, "order_by")[0] + direction)
        if orders:
            statement += " ORDER BY " + ", ".join(orders)
        limit = args.get("limit", 50)
        if isinstance(limit, bool) or not isinstance(limit, int) or not 1 <= limit <= self._max_rows:
            raise QueryRejected(f"limit 须为 1–{self._max_rows} 的整数")
        return statement + f" LIMIT {limit}", params

    def run(self, args):
        """Execute and cap: ``{"columns", "rows", "truncated"}``; rows beyond ``max_rows`` or ``max_chars`` are dropped."""
        statement, params = self.build(args)
        result = self._client.sql(statement, params)
        columns, rows = result.get("columns"), result.get("rows")
        if not isinstance(columns, list) or not isinstance(rows, list):
            raise QueryRejected("明细查询响应无效")
        truncated = len(rows) > self._max_rows
        kept, used = [], sum(len(str(c)) + 3 for c in columns)
        for row in rows[: self._max_rows]:
            used += sum(len("" if v is None else str(v)) + 3 for v in row)
            if used > self._max_chars:
                truncated = True
                break
            kept.append(row)
        return {"columns": columns, "rows": kept, "truncated": truncated}
