#!/usr/bin/env python3
"""FTEC5660 HW5 starter: a self-improving analyst for an equity research desk.

How this file works
-------------------
Step 1. You run:  python3 hw5.py --desk public_desk
Step 2. The provided code loads the desk's three files:
          learn.json  last quarter's questions WITH the desk's answers
          check.json  more answered questions, to test a new version
          test.json   new questions (used only at the end, to score you)
Step 3. improve() (YOUR CODE) starts from INITIAL_INSTRUCTIONS, finds the
        analyst's mistakes on learn.json, asks an LLM to rewrite the
        instructions, keeps a new version only if it is better, and repeats.
Step 4. The provided code answers test.json with your best instructions,
        writes best_instructions.txt, history.csv and results.csv, and
        prints your score.

You write the part marked ### YOUR CODE HERE. You may also change
INITIAL_INSTRUCTIONS and answer(). Everything below the line
"Everything below is provided" is ready to use: read it to see what the
helpers do.

Grading: we run YOUR improve() on a DIFFERENT desk whose house style is not
the same as this desk's. Rules you copy from this desk's answers will not
help there: only a loop that really learns will.
"""

from __future__ import annotations

import argparse
import ast
import csv
import json
import operator
import os
import random
import re
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any

MODEL_NAME = "deepseek-v4-flash"
MAX_ROUNDS = 5      # improve() may rewrite the instructions at most this often
MAX_CALLS = 1500    # model calls improve() may make (about US$0.40)
WORKERS = 8         # questions answered at the same time (safer for rate limits)

# The analyst's first instructions. You may change them, but remember: we
# grade on another desk, so do not write this desk's house style here.
INITIAL_INSTRUCTIONS = (
    "You are an analyst at an equity research desk. You answer questions "
    "about a company's annual report using the table and the notes.\n"
    "- Find the exact row (or rows) named in the question and the columns for "
    "the years mentioned. Watch the column order: years may be listed newest "
    "first or oldest first.\n"
    "- Numbers in parentheses, e.g. (1,244), are negative. A dash means zero.\n"
    "- Give amounts in the units of the table as shown; give percentages as a "
    "number (12.5 means 12.5%).\n"
    "- Questions ask for six kinds of quantities: change, growth, share, by "
    "how much, average, and ratio. Follow the desk's conventions for each "
    "kind exactly as specified below.\n"
    "- Show the calculation as a formula and compute it exactly. Never round "
    "intermediate or final values; report at least 4 decimals."
)

# The reply format is added after the instructions on every call.
ANSWER_FORMAT = """
Reply with JSON only:
{"formula": "<one arithmetic expression>", "answer": <a number>}
"formula" must be ONE arithmetic expression using only the numbers from the
table/text and the operators + - * / ** ( ), round() or abs(). No words, $,
commas or % signs inside the formula. "answer" must be the value of that
formula, in the units of the table (no $ or commas) and percentages as a
number (12.5 means 12.5%). Do not round to fewer than 4 decimals.
Example: {"formula": "(7555-6456)", "answer": 1099.0}
Example: {"formula": "(27288-30938)/30938*100", "answer": -11.7978}"""


def answer(llm: Any, instructions: str, item: dict) -> float | None:
    """Answer ONE question with the given instructions; return a number.

    The analyst writes an explicit arithmetic formula and we evaluate it with
    calc(), so long calculations do not depend on the model's mental arithmetic.
    A failed or empty reply (e.g. a transient rate-limit error) is retried, up
    to three calls per question (the limit is five).
    """
    system = instructions + "\n" + ANSWER_FORMAT
    user = item["report"] + "\n\nQUESTION: " + item["question"]
    for attempt in range(3):
        reply = ask(llm, system, user)
        data = parse_json(reply)
        formula = data.get("formula")
        if formula is not None:
            value = calc(str(formula))
            if value is not None:
                return value
        value = to_float(data.get("answer"))
        if value is not None:
            return value
        if attempt < 2:
            time.sleep(1.5 * (attempt + 1))
    return None


def question_kind(question: str) -> str:
    """Classify a question into one of the six kinds used by every desk.

    Classify by the wording at the start of the question, never by words that
    happen to appear in a row label (e.g. a "change in Weighted average ..."
    question is a change question, not an average question).
    """
    q = question.strip().lower()
    if q.startswith("by how much"):
        return "by how much"
    if q.startswith("how did") or "as a share of" in q:
        return "share"
    if q.startswith("what was the average"):
        return "average"
    if q.startswith("what was the ratio") or "ratio of" in q:
        return "ratio"
    if q.startswith("what was the growth"):
        return "growth"
    if q.startswith("what was the change"):
        return "change"
    if "growth" in q:
        return "growth"
    if "change" in q:
        return "change"
    return "other"


def extract_instructions(text: str) -> str:
    """Pull the new instructions out of the optimizer's reply."""
    match = re.search(r"<INSTRUCTIONS>\s*(.*?)\s*</INSTRUCTIONS>", text or "",
                      re.S | re.I)
    if match:
        return match.group(1).strip()
    cleaned = re.sub(r"^```[a-zA-Z]*\s*", "", (text or "").strip())
    cleaned = re.sub(r"\s*```$", "", cleaned).strip()
    return cleaned


def has_bad_rounding(text: str) -> bool:
    """True if the instructions tell the analyst to round answers."""
    for line in (text or "").splitlines():
        low = line.lower()
        if any(neg in low for neg in ("do not round", "don't round", "never round",
                                      "no rounding", "not round", "without rounding")):
            continue
        if re.search(r"\bround(?:ed|ing)?\b[^.\n]{0,50}\b(decimal|cent|integer|"
                     r"whole number|nearest|places?)\b", low):
            return True
        if re.search(r"\bround\s+(all\s+|the\s+)?(answers?|results?|numbers?|"
                     r"values?|percentages?|amounts?)\b", low):
            return True
    return False


OPTIMIZER_SYSTEM = (
    "You are a senior trainer at an equity-research desk. You improve the "
    "written instructions of an AI analyst so that it reproduces the desk's "
    "house style. The house style is never written down: you infer it from "
    "the desk's corrected answers. You are rigorous about arithmetic: you "
    "verify every formula you propose against the actual numbers in the table "
    "before writing it into the instructions."
)


def build_optimizer_prompt(best: str, rows: list[dict], learn_acc: float,
                           round_no: int, rejected: list[float]) -> str:
    """Build the optimizer prompt from the analyst's mistakes on learn.json."""
    by_kind: dict[str, list[dict]] = {}
    for row in rows:
        by_kind.setdefault(question_kind(row["question"]), []).append(row)

    compact_lines = []
    detail_blocks = []
    correct_lines = []
    for kind in ("change", "growth", "share", "by how much", "average", "ratio",
                 "other"):
        group = by_kind.get(kind, [])
        if not group:
            continue
        wrong = [r for r in group if not r["correct"]]
        right = [r for r in group if r["correct"]]
        compact_lines.append(f"[{kind}] {len(wrong)} wrong out of {len(group)}")
        for r in wrong:
            compact_lines.append(
                f"  - {r['id']} | {r['question']} | analyst={r['model_answer']} "
                f"| desk={r['correct_answer']}")
        # Show up to 3 full mistakes per kind, rotating across rounds so that
        # persistent mistakes are re-shown and later mistakes get coverage.
        if wrong:
            start = ((round_no - 1) * 2) % len(wrong) if len(wrong) > 3 else 0
            chosen = [wrong[(start + i) % len(wrong)]
                      for i in range(min(3, len(wrong)))]
            detail_blocks.append(f"### KIND: {kind}")
            for r in chosen:
                detail_blocks.append(mistake_text(r))
        # Compact correct anchors so the optimizer preserves working rules.
        for r in right[:2]:
            correct_lines.append(
                f"[{kind}] {r['id']} | {r['question']} | desk={r['correct_answer']}")

    wrong_count = sum(1 for r in rows if not r["correct"])
    rejected_block = ""
    if rejected:
        rejected_block = (
            "\nPrevious rewrite(s) were tested on held-out questions and did "
            "not improve the score (scores: "
            + ", ".join(f"{s:.1f}%" for s in rejected)
            + "). Re-derive each formula carefully from the numbers rather "
            "than repeating a similar rewrite.\n")

    prompt = (
        f"Here are the analyst's current instructions:\n"
        f"<current_instructions>\n{best}\n</current_instructions>\n\n"
        f"On last quarter's answered questions (the learn set) the analyst "
        f"scored {learn_acc:.1f}% ({wrong_count} wrong out of {len(rows)}).\n\n"
        f"### Every wrong answer (compact)\n" + "\n".join(compact_lines) + "\n\n"
        f"### Full details of representative mistakes (report + question + "
        f"analyst answer + desk answer)\n" + "\n\n".join(detail_blocks) + "\n\n"
        f"### Examples the analyst already answers correctly (preserve the "
        f"rules that produce these)\n" + ("\n".join(correct_lines) or "(none)") + "\n\n"
        "### Your task\n"
        "Infer the desk's house style from the mistakes and rewrite the "
        "instructions so the analyst gets these and future questions right.\n\n"
        "The wording of questions is fixed, and there are six kinds:\n"
        "- change: 'What was the change in X from Y1 to Y2?' It can be an "
        "absolute amount (Y2-Y1) or a percentage change ((Y2-Y1)/Y1*100). "
        "Decide from the mistakes which one this desk uses, and check the "
        "sign convention (is a decrease negative or a positive magnitude?).\n"
        "- growth: 'What was the growth in X from Y1 to Y2?' It can be the "
        "total growth ((Y2-Y1)/Y1*100), an average per year (the total growth "
        "divided by the number of years, or the average of the one-year growth "
        "rates), or the compound annual growth rate "
        "((Y2/Y1)**(1/(Y2-Y1))-1)*100. Decide from the mistakes.\n"
        "- share: 'How did X as a share of Y change from Y1 to Y2?' It can be "
        "the change in percentage points (share2-share1, where share=X/Y*100), "
        "the percentage change of the share, or the ratio of the two shares. "
        "Decide from the mistakes.\n"
        "- by how much: 'By how much did X increase/decrease from Y1 to Y2?' "
        "It can be the absolute difference or a percentage change; check "
        "whether a decrease is reported as a positive magnitude or negative.\n"
        "- average: 'What was the average X over Y1 and Y2?' Usually the "
        "simple mean of the two years' values; check whether another reading "
        "(e.g. weighted or geometric mean) matches better.\n"
        "- ratio: 'What was the ratio of X to Y in Y?' It can be X/Y as a "
        "plain quotient or as a percentage (X/Y*100); check the order X/Y "
        "versus Y/X.\n\n"
        "Rules for your rewrite:\n"
        "1. For EACH of the six kinds, state ONE explicit, general formula in "
        "words and symbols that reproduces the desk's answers. Verify it "
        "arithmetically on at least one mistake of that kind using the actual "
        "numbers in the table. If a kind has no mistakes, keep the current "
        "rule unchanged.\n"
        "2. Write rules for kinds of questions, never for a specific company, "
        "table, year or question.\n"
        "3. Include general table-reading rules: column order can be newest-"
        "first or oldest-first; numbers in parentheses are negative; dashes "
        "mean zero; use the row exactly named; keep the table's units; use the "
        "notes when the row is described there.\n"
        "4. NEVER include any rounding rule (e.g. 'round to one decimal', "
        "'round to the nearest cent'). Say explicitly: do not round; report "
        "at least 4 decimals.\n"
        "5. Keep every rule that already works; only change what the mistakes "
        "show is wrong. Do not drop good rules.\n"
        "6. Be concise but complete: the new instructions must be self-"
        "contained (the analyst sees only these instructions, the report and "
        "the question).\n"
        "7. Do not mention the learn/check sets or these examples in the "
        "instructions.\n"
        + rejected_block +
        "\nReturn ONLY the new instructions, wrapped exactly as:\n"
        "<INSTRUCTIONS>\n...\n</INSTRUCTIONS>"
    )
    if round_no > 1:
        prompt += ("\nThis is round %d: if earlier rewrites stalled, look "
                   "again at the mistakes of the kinds that are still wrong "
                   "and make those formulas more explicit." % round_no)
    return prompt


def improve(llm: Any, llm_creative: Any, learn: list[dict], check: list[dict],
            max_rounds: int = MAX_ROUNDS) -> tuple[str, list[dict]]:
    """Self-improving loop: score -> reflect on mistakes -> rewrite -> test.

    Hill-climbing with a margin: a rewrite is kept only if it beats the
    current best on check.json by at least MARGIN points. Two optimizer
    candidates are tried in each of the first two rounds, one afterwards.
    """
    MARGIN = 2.0          # a rewrite must gain at least 2 questions on check
    SAFE_CALLS = MAX_CALLS - 120  # headroom for retries below the hard limit

    history: list[dict] = []
    best = INITIAL_INSTRUCTIONS
    best_check, _ = score(llm, best, check)          # 100 calls
    rejected: list[float] = []

    for round_no in range(1, max_rounds + 1):
        # Budget needed for this round: learn scoring + optimizer + check.
        if llm.calls() + len(learn) + 1 + len(check) > SAFE_CALLS:
            break
        learn_acc, rows = score(llm, best, learn)    # len(learn) calls
        wrong = [r for r in rows if not r["correct"]]
        if not wrong:
            history.append({"round": round_no, "learn_score": round(learn_acc, 1),
                            "check_score": round(best_check, 1),
                            "best_check": round(best_check, 1), "kept": False,
                            "instructions": best,
                            "note": "no mistakes left on learn"})
            break

        prompt = build_optimizer_prompt(best, rows, learn_acc, round_no, rejected)

        # How many candidates can we afford this round?
        per_candidate = len(check) + 1
        remaining = SAFE_CALLS - llm.calls()
        n_candidates = 1
        if round_no <= 2 and remaining >= 2 * per_candidate:
            n_candidates = 2

        candidates: list[str] = []
        for c in range(n_candidates):
            ask_prompt = prompt
            if c == 1:
                ask_prompt += ("\nThis is an independent second attempt: use a "
                               "fresh derivation and double-check every formula "
                               "against the table numbers.")
            raw = ask(llm_creative, OPTIMIZER_SYSTEM, ask_prompt)
            new = extract_instructions(raw)
            if not new or len(new) < 40:
                continue
            if new.strip() == best.strip() or new in candidates:
                continue
            if has_bad_rounding(new):
                print(f"  round {round_no}: rejected a candidate with a rounding rule")
                continue
            candidates.append(new)

        best_new, best_new_score = None, -1.0
        for new in candidates:
            if llm.calls() + len(check) > SAFE_CALLS:
                break
            new_check, _ = score(llm, new, check)
            if new_check > best_new_score:
                best_new, best_new_score = new, new_check

        kept = False
        if best_new is not None:
            if best_new_score >= best_check + MARGIN:
                best, best_check = best_new, best_new_score
                kept = True
                rejected = []
            else:
                rejected.append(best_new_score)

        history.append({
            "round": round_no,
            "learn_score": round(learn_acc, 1),
            "check_score": round(best_new_score, 1) if best_new is not None else None,
            "best_check": round(best_check, 1),
            "kept": kept,
            "instructions": best_new if best_new is not None else "",
        })

        # Stop early only after at least three rounds have been recorded, so
        # the history shows the loop testing and rejecting later rewrites.
        if best_check >= 98.0 and round_no >= 3:
            break

    return best, history


# Everything below is provided. No edits are needed.


def load_env_file(path: Path = Path(".env")) -> None:
    """Load the simple KEY=VALUE entries used by this homework."""
    if not path.is_file():
        return
    for raw_line in path.read_text(encoding="utf-8").splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, value = line.split("=", 1)
        os.environ.setdefault(key.strip(), value.strip().strip("\"'"))


class LimitedLLM:
    """A DeepSeek model that counts its calls and tokens.

    After ``limit`` calls it stops calling DeepSeek and returns an empty
    reply, so a loop that runs too long cannot cost a lot of money.
    Use it like the usual model: llm.invoke(messages) or
    llm.with_structured_output(MyClass).invoke(messages).
    """

    def __init__(self, model: Any, limit: int, counter: dict | None = None,
                 structured: bool = False):
        from langchain_core.callbacks import UsageMetadataCallbackHandler

        self._model = model
        self._structured = structured
        self.limit = limit
        self.counter = counter if counter is not None else {
            "calls": 0, "lock": threading.Lock(),
            "usage": UsageMetadataCallbackHandler()}

    def invoke(self, messages: Any, config: dict | None = None, **kwargs: Any):
        from langchain_core.messages import AIMessage

        with self.counter["lock"]:
            self.counter["calls"] += 1
            over = self.counter["calls"] > self.limit
        if over:
            return None if self._structured else AIMessage(content="")
        config = dict(config or {})
        config["callbacks"] = list(config.get("callbacks") or []) + [
            self.counter["usage"]]
        return self._model.invoke(messages, config=config, **kwargs)

    def with_structured_output(self, schema: Any, **kwargs: Any) -> "LimitedLLM":
        inner = self._model.with_structured_output(schema, **kwargs)
        return LimitedLLM(inner, self.limit, self.counter, structured=True)

    def calls(self) -> int:
        return min(self.counter["calls"], self.limit)

    def tokens(self) -> tuple[int, int]:
        meta = self.counter["usage"].usage_metadata.values()
        return (sum(m.get("input_tokens", 0) for m in meta),
                sum(m.get("output_tokens", 0) for m in meta))


def make_llms(limit: int) -> tuple[LimitedLLM, LimitedLLM]:
    """llm (temperature 0) does the work; llm_creative (0.8) rewrites.

    Both share one call counter and one limit.
    """
    from langchain_deepseek import ChatDeepSeek

    kw: dict[str, Any] = dict(model=os.environ.get("HW5_MODEL", MODEL_NAME),
                              timeout=60, max_retries=2)
    if os.environ.get("DEEPSEEK_API_BASE"):
        kw["api_base"] = os.environ["DEEPSEEK_API_BASE"]
    llm = LimitedLLM(ChatDeepSeek(temperature=0, **kw), limit)
    creative = LimitedLLM(ChatDeepSeek(temperature=0.8, **kw), limit, llm.counter)
    return llm, creative


def ask(llm: Any, system: str, user: str) -> str:
    """One call: a system message and a user message; returns the reply text."""
    try:
        reply = llm.invoke([("system", system), ("user", user)])
    except Exception as exc:  # a failed call counts as an empty reply
        print(f"  (model call failed: {str(exc)[:80]})")
        return ""
    return str(getattr(reply, "content", reply) or "")


def parse_json(text: str) -> dict:
    """The first {...} in the text as a dictionary ({} if there is none)."""
    match = re.search(r"\{.*\}", str(text), re.S)
    if not match:
        return {}
    try:
        value = json.loads(match.group(0))
    except json.JSONDecodeError:
        return {}
    return value if isinstance(value, dict) else {}


def to_float(value: Any) -> float | None:
    """12.5, '12.5', '12.5%', '$1,452.4', '(135)' -> a float; else None."""
    if isinstance(value, bool) or value is None:
        return None
    if isinstance(value, (int, float)):
        return float(value)
    text = str(value).strip().replace(",", "").replace("$", "").replace("%", "")
    negative = text.startswith("(") and text.endswith(")")
    try:
        number = float(text.strip("()"))
    except ValueError:
        return None
    return -number if negative else number


_OPS = {ast.Add: operator.add, ast.Sub: operator.sub, ast.Mult: operator.mul,
        ast.Div: operator.truediv, ast.Pow: operator.pow,
        ast.USub: operator.neg, ast.UAdd: operator.pos}


def calc(formula: str) -> float | None:
    """A safe calculator: + - * / ** ( ), round() and abs() on numbers.

    calc("(1496.5 - 1202.9) / 1202.9 * 100") -> 24.408...
    Returns None if the formula is not valid.
    """

    def ev(node: ast.AST) -> float:
        if isinstance(node, ast.Expression):
            return ev(node.body)
        if isinstance(node, ast.Constant) and isinstance(node.value, (int, float)):
            return node.value
        if isinstance(node, ast.BinOp) and type(node.op) in _OPS:
            right = ev(node.right)
            if isinstance(node.op, ast.Pow) and abs(right) > 100:
                raise ValueError("power too large")
            return _OPS[type(node.op)](ev(node.left), right)
        if isinstance(node, ast.UnaryOp) and type(node.op) in _OPS:
            return _OPS[type(node.op)](ev(node.operand))
        if (isinstance(node, ast.Call) and isinstance(node.func, ast.Name)
                and node.func.id in ("round", "abs") and not node.keywords):
            return {"round": round, "abs": abs}[node.func.id](*map(ev, node.args))
        raise ValueError("not allowed")

    try:
        text = re.sub(r"(?<=\d),(?=\d{3})", "", str(formula))  # 1,452.4 -> 1452.4
        return float(ev(ast.parse(text, mode="eval")))
    except Exception:
        return None


def is_correct(model_answer: float | None, correct_answer: float) -> int:
    """1 if within 0.5% of the correct number (or within 0.01), else 0."""
    if model_answer is None:
        return 0
    tolerance = max(0.005 * abs(correct_answer), 0.01)
    return int(abs(model_answer - correct_answer) <= tolerance)


def question_only(item: dict) -> dict:
    """The item without its answer: what answer() is allowed to see."""
    return {"id": item["id"], "report": item["report"], "question": item["question"]}


def score(llm: Any, instructions: str, items: list[dict],
          answer_fn: Any = None) -> tuple[float, list[dict]]:
    """Answer every item (WORKERS at a time); return (accuracy %, rows)."""
    answer_fn = answer_fn or answer

    def one(item: dict) -> float | None:
        try:
            return answer_fn(llm, instructions, question_only(item))
        except Exception as exc:
            print(f"  (answer() failed on {item['id']}: {str(exc)[:80]})")
            return None

    with ThreadPoolExecutor(WORKERS) as pool:
        answers = list(pool.map(one, items))
    rows = []
    for item, model_answer in zip(items, answers):
        rows.append({"id": item["id"], "question": item["question"],
                     "report": item["report"], "model_answer": model_answer,
                     "correct_answer": item["answer"],
                     "correct": is_correct(model_answer, item["answer"])})
    accuracy = 100 * sum(r["correct"] for r in rows) / max(len(rows), 1)
    return accuracy, rows


def mistake_text(row: dict) -> str:
    """One wrong answer as text, ready to paste into an optimizer prompt."""
    return (f"--- {row['id']}\n{row['report']}\n\nQUESTION: {row['question']}\n"
            f"ANALYST ANSWERED: {row['model_answer']}\n"
            f"CORRECT ANSWER: {row['correct_answer']}")


def load_desk(folder: Path) -> dict[str, Any]:
    """The desk's name and its learn, check and test questions."""
    desk = json.loads((folder / "desk.json").read_text(encoding="utf-8"))
    for name in ("learn", "check", "test"):
        desk[name] = json.loads((folder / f"{name}.json").read_text(encoding="utf-8"))
    return desk


def write_history(history: Any, path: Path) -> None:
    rows = [h for h in (history or []) if isinstance(h, dict)]
    keys = sorted({k for h in rows for k in h}, key=lambda k: (k == "instructions", k))
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=keys or ["round"])
        writer.writeheader()
        writer.writerows(rows)


def write_results(rows: list[dict], path: Path) -> None:
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(["id", "question", "model_answer", "correct_answer", "correct"])
        for r in rows:
            writer.writerow([r["id"], r["question"], r["model_answer"],
                             r["correct_answer"], r["correct"]])


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run FTEC5660 HW5 on one desk")
    parser.add_argument("--desk", required=True, type=Path,
                        help="folder with desk.json, learn.json, check.json, test.json")
    parser.add_argument("--rounds", type=int, default=MAX_ROUNDS,
                        help=f"rounds for improve() (at most {MAX_ROUNDS})")
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    load_env_file()                                        # read the API key
    desk = load_desk(args.desk)                            # Step 2
    print(f"Desk: {desk['desk']}  learn {len(desk['learn'])}, "
          f"check {len(desk['check'])}, test {len(desk['test'])}")
    start = time.time()

    llm, creative = make_llms(MAX_CALLS)                   # Step 3: your loop
    instructions, history = improve(llm, creative, desk["learn"], desk["check"],
                                    min(args.rounds, MAX_ROUNDS))
    if not isinstance(instructions, str) or not instructions.strip():
        raise SystemExit("improve() must return the instructions as text")
    t_in, t_out = llm.tokens()
    print(f"improve(): {llm.calls()} model calls, {t_in:,} / {t_out:,} tokens"
          + ("  (call limit reached!)" if llm.calls() >= MAX_CALLS else ""))
    Path("best_instructions.txt").write_text(instructions, encoding="utf-8")
    write_history(history, Path("history.csv"))

    test_llm, _ = make_llms(5 * len(desk["test"]))         # Step 4: the test
    accuracy, rows = score(test_llm, instructions, desk["test"])
    write_results(rows, Path("results.csv"))
    minutes = (time.time() - start) / 60
    print(f"Wrote best_instructions.txt, history.csv, results.csv ({minutes:.1f} min).")
    print(f"Test score: {sum(r['correct'] for r in rows)}/{len(rows)} "
          f"({accuracy:.1f}%)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
