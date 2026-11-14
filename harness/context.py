"""What goes into the model's context window.

full_schema    : every CREATE TABLE statement (used by A0 and A1).
select_schema  : only the tables that look relevant to the question, with
                 sample values per column (used by A2 and A3).
compact_history: shrink old tool results so long runs stay inside small
                 context windows and per-minute token limits.

The table picker here is deliberately simple (word overlap). Week 3 of the
plan is about improving it and measuring whether that helps.
"""
from __future__ import annotations

import re

from .tools import SQLSandbox, quote_ident

_WORD = re.compile(r"[a-z0-9]+")
_STOP = {"the", "a", "an", "of", "in", "is", "are", "what", "which", "who", "how", "many",
         "for", "to", "and", "or", "with", "by", "on", "that", "have", "has", "list", "name",
         "refers", "refer", "all", "from", "than", "does", "do", "was", "were", "be", "at", "as"}


def _words(text: str) -> set[str]:
    # split camelCase and snake_case so "AvgScrMath" matches "avg", "scr", "math"
    text = re.sub(r"([a-z])([A-Z])", r"\1 \2", text)
    return {w for w in _WORD.findall(text.lower()) if w not in _STOP and len(w) > 1}


def full_schema(sandbox: SQLSandbox) -> str:
    _, rows = sandbox.execute(
        "SELECT sql FROM sqlite_master WHERE type='table' AND name NOT LIKE 'sqlite_%' ORDER BY name",
        max_rows=None,
    )
    return "\n\n".join(r[0] for r in rows if r[0])


def rank_tables(sandbox: SQLSandbox, question: str, evidence: str = "") -> list[tuple[str, int]]:
    """Score each table by word overlap between the question and its names."""
    q = _words(question + " " + evidence)
    scored = []
    for table in sandbox.list_tables():
        info = sandbox.table_info(table)
        score = 3 * len(q & _words(table))
        for col in info["columns"]:
            score += len(q & _words(col["name"]))
        scored.append((table, score))
    return sorted(scored, key=lambda t: (-t[1], t[0]))


def select_schema(sandbox: SQLSandbox, question: str, evidence: str = "", top_k: int = 5,
                  sample_values: int = 3) -> str:
    """Schema text for the most relevant tables, plus tables they link to."""
    ranked = rank_tables(sandbox, question, evidence)
    chosen = [t for t, s in ranked[:top_k] if s > 0] or [t for t, _ in ranked[:top_k]]
    # pull in tables referenced by foreign keys so joins are possible
    for table in list(chosen):
        for fk in sandbox.table_info(table)["foreign_keys"]:
            if fk["ref_table"] not in chosen:
                chosen.append(fk["ref_table"])
    all_tables = sandbox.list_tables()
    parts = []
    for table in chosen:
        if table not in all_tables:
            continue
        info = sandbox.table_info(table)
        lines = [f"Table {quote_ident(table)}:"]
        for col in info["columns"]:
            examples = _column_examples(sandbox, table, col["name"], sample_values)
            pk = " PK" if col["pk"] else ""
            lines.append(f"  {quote_ident(col['name'])} {col['type']}{pk}  e.g. {examples}")
        for fk in info["foreign_keys"]:
            lines.append(f"  FK {quote_ident(fk['column'])} -> "
                         f"{quote_ident(fk['ref_table'])}.{quote_ident(fk['ref_column'] or '')}")
        parts.append("\n".join(lines))
    others = [t for t in all_tables if t not in chosen]
    if others:
        parts.append("Other tables (use describe_table to inspect): " + ", ".join(others))
    return "\n\n".join(parts)


def _column_examples(sandbox: SQLSandbox, table: str, column: str, n: int) -> str:
    try:
        _, rows = sandbox.execute(
            f"SELECT DISTINCT {quote_ident(column)} FROM {quote_ident(table)} "
            f"WHERE {quote_ident(column)} IS NOT NULL LIMIT {n}",
            max_rows=n,
        )
    except Exception:
        return "?"
    vals = []
    for (v,) in rows:
        s = repr(v)
        vals.append(s if len(s) <= 40 else s[:40] + "...'")
    return ", ".join(vals) if vals else "(all NULL)"


def compact_history(messages: list[dict], keep_last: int = 6, max_old_chars: int = 300) -> list[dict]:
    """Return a copy where tool results older than the last `keep_last` messages are shortened.

    Only message content is trimmed, so tool_call ids still pair up correctly.
    """
    if len(messages) <= keep_last:
        return messages
    cutoff = len(messages) - keep_last
    out = []
    for i, m in enumerate(messages):
        content = m.get("content") or ""
        if i < cutoff and m.get("role") == "tool" and len(content) > max_old_chars:
            m = {**m, "content": content[:max_old_chars] + "\n...(truncated)"}
        out.append(m)
    return out
