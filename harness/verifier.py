"""The verifier: no answer leaves the harness without passing through here.

Two layers:
1. Rule checks (free): does the SQL run, is the result empty, is it all NULL.
2. LLM judge (one model call): given the question, the SQL and the first
   result rows, should we pass, revise or abstain?

Week 4 of the plan is about tuning this and measuring the false-success rate.
"""
from __future__ import annotations

import json
import re
from dataclasses import dataclass, field

from .tools import SQLSandbox

JUDGE_SYSTEM = (
    "You review SQL answers. Decide if the SQL correctly answers the question. "
    "Check: the right columns are returned and nothing extra, filters match the question and the hint, "
    "joins are correct, aggregation and ordering match what is asked. "
    'Reply with JSON only: {"verdict": "pass" | "revise" | "abstain", "reason": "<one sentence>"}. '
    "Use revise when you can name a specific fix. Use abstain only when the question cannot be answered "
    "from this database."
)


@dataclass
class Verdict:
    verdict: str  # "pass" | "revise" | "abstain"
    reason: str = ""
    issues: list[str] = field(default_factory=list)
    prompt_tokens: int = 0
    completion_tokens: int = 0
    used_judge: bool = False


def rule_checks(sandbox: SQLSandbox, sql: str) -> tuple[list[str], str, bool]:
    """Returns (issues, result preview for the judge, hard_fail).

    hard_fail means the SQL did not run, so it must be revised without asking the judge.
    """
    try:
        cols, rows = sandbox.execute(sql, max_rows=sandbox.max_rows)
    except Exception as e:
        return [f"SQL failed to run: {type(e).__name__}: {e}"], "", True
    preview = sandbox.format_rows(cols, rows)
    issues = []
    if not rows:
        issues.append("The query returned 0 rows.")
    elif all(v is None for r in rows for v in r):
        issues.append("Every returned value is NULL.")
    return issues, preview, False


def parse_judge(text: str) -> tuple[str, str]:
    """Pull the verdict out of the judge's reply. Unparseable replies count as pass,
    so a broken judge never blocks answers (and shows up in traces as 'unparsed')."""
    match = re.search(r"\{.*\}", text, flags=re.DOTALL)
    if match:
        try:
            data = json.loads(match.group(0))
            verdict = str(data.get("verdict", "")).lower().strip()
            if verdict in {"pass", "revise", "abstain"}:
                return verdict, str(data.get("reason", ""))
        except json.JSONDecodeError:
            pass
    return "pass", "unparsed judge reply"


def verify(model, sandbox: SQLSandbox, question: str, evidence: str, sql: str,
           use_judge: bool = True) -> Verdict:
    issues, preview, hard_fail = rule_checks(sandbox, sql)
    if hard_fail:
        return Verdict("revise", issues[0], issues)
    if not use_judge:
        return Verdict("revise" if issues else "pass", " ".join(issues), issues)
    user = (
        f"Question: {question}\n"
        f"Hint: {evidence or '(none)'}\n\n"
        f"SQL:\n{sql}\n\n"
        f"First result rows:\n{preview}\n\n"
        f"Automatic checks: {' '.join(issues) if issues else 'no issues found'}"
    )
    reply = model.chat([
        {"role": "system", "content": JUDGE_SYSTEM},
        {"role": "user", "content": user},
    ])
    verdict, reason = parse_judge(reply.content)
    return Verdict(verdict, reason, issues, reply.prompt_tokens, reply.completion_tokens, True)
