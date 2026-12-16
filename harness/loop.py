"""The agent loop.

One function, run_question, covers all four ablation configs:

  A0  use_loop=False                       one-shot SQL from the full schema
  A1  use_loop=True                        loop + tools
  A2  + use_context=True                   relevant-schema retrieval + compaction
  A3  + use_verifier=True                  verifier gate with revise / abstain
"""
from __future__ import annotations

import ast
import json
import re
from dataclasses import asdict, dataclass

from .budget import Budget
from .context import compact_history, full_schema, select_schema
from .tools import SQLSandbox, dispatch, parse_args, tool_specs
from .tracing import NULL_TRACER, Tracer
from .verifier import JUDGE_SYSTEM, verify

ONE_SHOT_SYSTEM = (
    "You are an expert SQLite analyst. Write one SQLite query that answers the question. "
    "Return only the SQL inside a ```sql code block, with no explanation."
)

# Tried on dev (2026-12-15): telling the agent "the full schema is already given,
# do not call list_tables / describe_table" did not cut exploring (sample_rows
# went up instead) and scored 46-47% vs 49% for this prompt, so this one stays.
AGENT_SYSTEM = (
    "You are an expert SQLite analyst. Answer the question by writing one SQLite query.\n"
    "Work in steps using the tools:\n"
    "- Inspect tables and sample values before you rely on a column.\n"
    "- Test your query with run_sql and read the result or the error.\n"
    "- When the result looks right, call final_answer with the final query.\n"
    "Return only the columns the question asks for. You have a limited number of steps."
)


def system_prompt(cfg: "AgentConfig") -> str:
    """Every prompt a config runs with, joined (hashed into each result row's settings):
    the one-shot or agent prompt, plus the judge prompt when the verifier is on."""
    prompts = [AGENT_SYSTEM if cfg.use_loop else ONE_SHOT_SYSTEM]
    if cfg.use_verifier:
        prompts.append(JUDGE_SYSTEM)
    return "\n\n".join(prompts)


@dataclass
class AgentConfig:
    name: str = "A1"
    use_loop: bool = True
    use_context: bool = False
    use_verifier: bool = False
    use_judge: bool = True          # A3: also ask the LLM judge (rule checks always run)
    max_steps: int = 8
    max_revisions: int = 2
    max_tokens: int = 40_000
    max_seconds: float = 120.0
    top_k_tables: int = 5
    keep_last_messages: int = 6
    sql_timeout_s: float = 10.0
    max_rows: int = 30

    @classmethod
    def from_dict(cls, data: dict) -> "AgentConfig":
        known = {k: v for k, v in data.items() if k in cls.__dataclass_fields__}
        return cls(**known)


@dataclass
class RunResult:
    status: str                 # answered | abstained | budget | error (A3: budget after a "revise" is abstained)
    sql: str | None = None
    steps: int = 0
    prompt_tokens: int = 0
    completion_tokens: int = 0
    seconds: float = 0.0
    revisions: int = 0
    detail: str = ""

    def to_dict(self) -> dict:
        return asdict(self)


# final_answer("...") / final_answer(sql='...') typed as text instead of called as a tool
_TEXT_FINAL_ANSWER = re.compile(
    r"""final_answer\s*\(\s*(?:sql\s*=\s*)?("(?:[^"\\]|\\.)*"|'(?:[^'\\]|\\.)*')\s*\)""",
    re.DOTALL)


def _text_final_answer(text: str, sandbox: SQLSandbox | None) -> str | None:
    """The SQL inside the last final_answer("...") written as plain text, if it compiles."""
    for m in reversed(list(_TEXT_FINAL_ANSWER.finditer(text))):
        try:
            sql = ast.literal_eval(m.group(1))
        except (ValueError, SyntaxError):
            continue
        sql = sql.strip().rstrip(";").strip()
        if sql and (sandbox is None or not sandbox.compile_error(sql)):
            return sql
    return None


def _json_sql(text: str, sandbox: SQLSandbox | None) -> str | None:
    """The SQL in a reply that is only a JSON object like {"sql": "SELECT ..."}, if it compiles.

    gpt-oss-120b sometimes writes final_answer's arguments as text instead of
    calling the tool. A ```json fence around the object is allowed.
    """
    body = text.strip()
    fence = re.fullmatch(r"```(?:json)?\s*(.*?)```", body, flags=re.DOTALL | re.IGNORECASE)
    if fence:
        body = fence.group(1).strip()
    if not body.startswith("{"):
        return None
    try:
        obj = json.loads(body)
    except ValueError:
        return None
    sql = obj.get("sql") if isinstance(obj, dict) else None
    if not isinstance(sql, str):
        return None
    sql = sql.strip().rstrip(";").strip()
    if sql and (sandbox is None or not sandbox.compile_error(sql)):
        return sql
    return None


def extract_sql(text: str, sandbox: SQLSandbox | None = None) -> str | None:
    """Find a SQL query in free text: a {"sql": "..."} JSON reply first, then a ```sql
    block, then final_answer("...") written as text, else a bare SELECT/WITH.

    Some models type the tool call out instead of making it, e.g.
    'The result is 1.0. final_answer("SELECT ...")'. That is a deliberate answer, so
    the quoted SQL is used (if it compiles, when a sandbox is given).

    A bare match is a guess: prose like "I'll select the columns from schools" also
    starts with "select". So a bare match stops at the first blank line (where
    explanation usually starts), and when a sandbox is given it is kept only if
    SQLite can compile it; each later SELECT/WITH is tried in turn, so prose
    followed by a real query still finds the query. Fenced blocks are taken as the
    model's deliberate answer.
    """
    as_json = _json_sql(text, sandbox)
    if as_json:
        return as_json
    block = re.search(r"```(?:sql|sqlite)?\s*(.*?)```", text, flags=re.DOTALL | re.IGNORECASE)
    if block and block.group(1).strip():
        return block.group(1).strip().rstrip(";").strip()
    typed = _text_final_answer(text, sandbox)
    if typed:
        return typed
    for start in re.finditer(r"\b(?:SELECT|WITH)\b", text, flags=re.IGNORECASE):
        sql = re.split(r"\n\s*\n", text[start.start():], maxsplit=1)[0].strip().rstrip(";").strip()
        if sandbox is None or not sandbox.compile_error(sql):
            return sql
    return None


def _user_prompt(schema: str, question: str, evidence: str) -> str:
    hint = f"\nHint: {evidence}" if evidence else ""
    return f"Database schema:\n{schema}\n\nQuestion: {question}{hint}"


def run_question(model, sandbox: SQLSandbox, question: str, evidence: str = "",
                 cfg: AgentConfig | None = None, tracer: Tracer = NULL_TRACER,
                 qid: object = None) -> RunResult:
    cfg = cfg or AgentConfig()
    budget = Budget(cfg.max_steps, cfg.max_tokens, cfg.max_seconds)

    def finish(status: str, sql: str | None, revisions: int = 0, detail: str = "") -> RunResult:
        result = RunResult(status, sql, budget.steps, budget.prompt_tokens,
                           budget.completion_tokens, round(budget.seconds, 2), revisions, detail)
        tracer.log("result", qid=qid, config=cfg.name, **result.to_dict())
        return result

    try:
        if cfg.use_context:
            schema = select_schema(sandbox, question, evidence, cfg.top_k_tables)
        else:
            schema = full_schema(sandbox)
        user = _user_prompt(schema, question, evidence)

        # ---- A0: one shot, no loop --------------------------------------
        if not cfg.use_loop:
            messages = [{"role": "system", "content": ONE_SHOT_SYSTEM},
                        {"role": "user", "content": user}]
            reply = model.chat(messages)
            budget.charge(reply.prompt_tokens, reply.completion_tokens)
            tracer.log("model", qid=qid, step=1, content=reply.content,
                       prompt_tokens=reply.prompt_tokens, completion_tokens=reply.completion_tokens,
                       latency_s=round(reply.latency_s, 2))
            sql = extract_sql(reply.content, sandbox)
            return finish("answered" if sql else "error", sql, detail="" if sql else "no SQL in reply")

        # ---- A1-A3: agent loop -------------------------------------------
        messages = [{"role": "system", "content": AGENT_SYSTEM},
                    {"role": "user", "content": user}]
        specs = tool_specs()
        revisions = 0
        last_sql: str | None = None
        last_verdict: str | None = None      # A3: the verifier's most recent verdict
        last_reason = ""

        while True:
            spent = budget.exceeded()
            if spent:
                # A3: the verifier rejected the answer and the agent ran out while fixing
                # it, so the harness is withholding an answer, not just out of budget.
                if cfg.use_verifier and last_verdict == "revise":
                    return finish("abstained", last_sql, revisions,
                                  f"verifier asked for a fix ({last_reason}), "
                                  f"then the {spent} ran out")
                return finish("budget", last_sql, revisions, spent)

            view = compact_history(messages, cfg.keep_last_messages) if cfg.use_context else messages
            reply = model.chat(view, tools=specs)
            budget.charge(reply.prompt_tokens, reply.completion_tokens)
            tracer.log("model", qid=qid, step=budget.steps, content=reply.content,
                       tool_calls=[{"name": t.name, "arguments": t.arguments} for t in reply.tool_calls],
                       prompt_tokens=reply.prompt_tokens, completion_tokens=reply.completion_tokens,
                       latency_s=round(reply.latency_s, 2))
            messages.append(reply.as_message())

            final_sql: str | None = None
            if reply.tool_calls:
                for call in reply.tool_calls:
                    output, ok = dispatch(sandbox, call.name, call.arguments)
                    if call.name == "final_answer" and ok:
                        final_sql = parse_args(call.name, call.arguments).sql.strip().rstrip(";").strip()
                    elif call.name == "run_sql" and ok:
                        last_sql = parse_args(call.name, call.arguments).sql.strip().rstrip(";").strip()
                    tracer.log("tool", qid=qid, step=budget.steps, name=call.name,
                               arguments=call.arguments, ok=ok, output=output[:2000])
                    messages.append({"role": "tool", "tool_call_id": call.id, "content": output})
            else:
                # some small models answer in plain text instead of calling final_answer
                # (prose that only starts with "select" is rejected inside extract_sql)
                final_sql = extract_sql(reply.content, sandbox)
                if final_sql is None:
                    messages.append({"role": "user", "content":
                                     "Use a tool, or call final_answer with your SQL query."})

            if final_sql is None:
                continue
            last_sql = final_sql

            if not cfg.use_verifier:
                return finish("answered", final_sql, revisions)

            verdict = verify(model, sandbox, question, evidence, final_sql, cfg.use_judge)
            budget.charge(verdict.prompt_tokens, verdict.completion_tokens, step=False)
            tracer.log("verdict", qid=qid, step=budget.steps, verdict=verdict.verdict,
                       reason=verdict.reason, issues=verdict.issues, used_judge=verdict.used_judge)
            last_verdict, last_reason = verdict.verdict, verdict.reason
            if verdict.verdict == "pass":
                return finish("answered", final_sql, revisions)
            if verdict.verdict == "abstain":
                return finish("abstained", final_sql, revisions, verdict.reason)
            if revisions >= cfg.max_revisions:
                return finish("abstained", final_sql, revisions,
                              f"still failing after {revisions} revisions: {verdict.reason}")
            revisions += 1
            messages.append({"role": "user", "content":
                             f"A reviewer rejected that answer: {verdict.reason} "
                             "Fix the query, test it with run_sql, then call final_answer again."})
    except Exception as e:
        return finish("error", None, detail=f"{type(e).__name__}: {e}")
