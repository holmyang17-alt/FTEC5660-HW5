# FTEC5660 Homework 5: A Self-Improving Analyst

An equity research desk answers questions about company annual reports in its
own **house style**. For example, it may always answer "the change in revenue"
as a percentage, or "growth over three years" as an average per year. The
house style is **not written down anywhere**. New analysts learn it by being
corrected.

In this homework your LLM analyst learns the house style the same way. You
build a **self-improving loop** (Pattern 16, Learning and Adaptation; Tutorial
11, Part 3):

```
   instructions ──► answer last quarter's questions ──► compare with the desk
        ▲                                                       │
        │ keep the new version only if it scores better         ▼
   new instructions ◄────────── an optimizer LLM reads the mistakes
```

**We grade your loop, not your instructions.** Task 1 runs your `improve()`
on a different desk (also a research desk, with the same kinds of questions)
whose house style is different. Rules you copy by hand from this desk's
answers will not help there: only a loop that really learns will.

## The data

`public_desk/` is the Harbour Equity Research desk:

| File | Questions | What it is for |
| --- | --- | --- |
| `learn.json` | 80 | last quarter's questions **with the desk's answers**: find the mistakes here |
| `check.json` | 100 | more answered questions: test a new version here before you keep it |
| `test.json` | 100 | new questions, used only at the end to print your score |

Each question is about a **real** table and its notes from a company's annual
report (from the TAT-QA dataset, see below). One item looks like this (shortened):

```json
{
  "id": "L000",
  "report": "TABLE\n | 2019 | 2018\nPackaging | 110 | 102\n...\n\nTEXT\n[1] ...",
  "question": "What was the average Packaging over 2018 and 2019?",
  "answer": 106.0
}
```

`answer` is always a number: an amount in the units of the table, or a
percentage written as a number (12.5 means 12.5%). An answer is **correct** if
it is within 0.5% of the desk's number (or within 0.01). So **do not round**:
3.0 for 3.0221 is wrong. Watch for optimizer rules like "round to one decimal".

## Setup

You need **Python 3.10 or newer** (on a Mac, the built-in `python3` may be 3.9:
install a newer Python, e.g. from python.org, and use `python3.12 -m venv .venv`).

```bash
git clone <your fork's url>
cd FTEC5660-HW5
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
echo "DEEPSEEK_API_KEY=your_key_here" > .env
python3 hw5.py --desk public_desk
```

The starter runs as it is, without learning anything. It prints the score of
`INITIAL_INSTRUCTIONS` on `test.json` and writes:

- `best_instructions.txt`: the instructions your loop kept,
- `history.csv`: one row per round of your loop,
- `results.csv`: every test question with your answer and the desk's answer.

A full run with a working loop takes about 5-15 minutes and about US$0.30-0.50
of DeepSeek credit.

## What you write

In `hw5.py`:

| Part | Must you change it? | What it is |
| --- | --- | --- |
| `improve(llm, llm_creative, learn, check, max_rounds)` | **yes** (`### YOUR CODE HERE`) | your self-improving loop; returns `(best_instructions, history)` |
| `INITIAL_INSTRUCTIONS` | optional | where the loop starts (do **not** write this desk's house style here) |
| `answer(llm, instructions, item)` | optional | how the analyst answers one question; e.g. ask for a formula and compute it with `calc()` |

`llm` (temperature 0) answers the questions. `llm_creative` (temperature 0.8)
is for your optimizer, which writes new instructions. Useful helpers, all
provided:

| Helper | What it does |
| --- | --- |
| `score(llm, instructions, items)` | answers every item, returns `(accuracy %, rows)`; each row has `id`, `question`, `report`, `model_answer`, `correct_answer`, `correct` |
| `mistake_text(row)` | one wrong row as text, ready for your optimizer prompt |
| `ask(llm, system, user)` | one model call, returns the reply text |
| `parse_json(text)`, `to_float(x)` | read the model's JSON reply / a number |
| `calc(formula)` | a safe calculator: `calc("(169.8 - 157.5) / 157.5 * 100")` |

Limits (set in `hw5.py`, the same when we grade): at most **5 rounds** and
**1,500 model calls** in `improve()`. After 1,500 calls the model returns empty
replies, so stop before that. One `score()` on `check.json` is 100 calls.

## Data source

The tables and their notes come from TAT-QA (Zhu et al., "TAT-QA: A Question
Answering Benchmark on a Hybrid of Tabular and Textual Content in Finance",
ACL 2021, <https://github.com/NExTplusplus/TAT-QA>), licence CC BY 4.0. The
questions and the desks' answers were written for this course.

## Homework 5 solution

### Task 1 — The self-improving loop

![The self-improving analyst loop](docs/loop.png)

**What the loop does.** The figure shows `improve()` and `answer()` in `hw5.py`.
At the start of each round the current best instructions are scored on all 80
questions of `learn.json` (80 calls); the analyst answers one question with
one model call (retried up to three times if the reply is empty or
unparseable, within the five-call limit), writing an explicit arithmetic
formula that is evaluated by
`calc()` (with the JSON `answer` as fallback), so long calculations do not
depend on mental arithmetic. The mistakes are then shown to the optimizer in
two layers: **every** wrong answer appears in a compact list
(`id | question | analyst answer | desk answer`), and up to **three full
mistakes per question kind** (report, question, analyst answer, desk answer)
are shown in full, with the starting offset rotated by round so different
mistakes get coverage. Up to two **correct anchors per kind** are also shown so
the optimizer preserves rules that already work; questions are classified by
their opening wording (`question_kind`), never by a word such as "average"
inside a row label. The **optimizer prompt** casts `llm_creative`
(temperature 0.8) as a senior desk trainer: it receives the current
instructions, the mistakes and correct anchors, and a list of the six kinds
with the plausible competing readings (amount vs percentage for change; total,
average-per-year vs CAGR for growth; percentage-point change vs percentage
change of the share for share; absolute vs percentage for by how much; simple
vs weighted/geometric mean for average; quotient vs percentage for ratio). It
must decide from the data, state one explicit general formula per kind, verify
it arithmetically on the table numbers, write general rules rather than rules
about one company, forbid rounding, and return a complete self-contained
instruction set inside `<INSTRUCTIONS>` tags. Up to **two independent
candidates** are requested in each of the first two rounds (one per round
afterwards) while the call budget allows. Each
candidate is scored on `check.json` (100 calls). The **keep rule** is
hill-climbing with a margin: a candidate replaces `best` only if its check
score is at least **2.0 points (two questions)** above `best_check`;
otherwise it is discarded and its score is fed back to the optimizer next
round. Candidates containing a rounding instruction are filtered out by
`has_bad_rounding()`. The loop **stops** after at most five rounds, or early if
`best_check >= 98%` after at least three recorded rounds, if `learn.json` has
no mistakes left, or when the next round would approach the 1,500-call limit
(the guard keeps total calls at or below 1,380, leaving room for retries). Finally `best` answers
`test.json`. No desk's house style is written into the code or the initial
instructions; the loop only uses the `learn` and `check` lists passed to it.

### Task 2 — Results

![Check score per round and test score](docs/check_score.png)

| Stage | learn.json (start of round) | check.json (round result) | Kept? | best check | test.json |
| --- | ---: | ---: | :---: | ---: | ---: |
| Initial instructions (before loop) | 57.5 | 56.0 | – | 56.0 | – |
| Round 1 | 57.5 | 91.0 | yes | 91.0 | – |
| Round 2 | 97.5 | 100.0 | yes | 100.0 | – |
| Round 3 | 100.0 | 100.0 | no (no mistakes left) | 100.0 | – |
| Final best instructions | – | – | – | 100.0 | **100.0** |

The table and chart are exactly the rows of `history.csv` (the round-3
`check_score` is `best_check` carried forward because no new candidate was
tested) plus the test score from `results.csv`. The final run used **744 model
calls**, 944,911 input / 333,414 output tokens and **4.0 minutes**. On
`test.json` the final analyst answered **100 / 100** correctly: change 25/25,
growth 20/20, share 20/20, by how much 15/15, average 10/10, ratio 10/10.

**What the loop found in the final `best_instructions.txt`.** The optimizer
recovered all six parts of the Harbour desk's house style:

- **change** — signed percentage change, `((V2 - V1) / V1) * 100`; a decrease is negative.
- **growth** — compound annual growth rate, `((V2 / V1) ** (1 / (Y2 - Y1)) - 1) * 100`, with `Y2 - Y1` annual periods; explicitly not total growth and not the average of one-year rates.
- **share** — change in percentage points, `(X2 / Y2) * 100 - (X1 / Y1) * 100`, signed.
- **by how much** — absolute difference as a non-negative magnitude, `|V2 - V1|`; a decrease is reported as a positive size, never a negative number and never a percentage.
- **average** — simple arithmetic mean, `(V1 + V2) / 2`.
- **ratio** — plain quotient `X / Y` in the order named, not multiplied by 100.
- **Rounding** — the final instructions explicitly say not to round intermediate or final values and to report at least 4 decimals; no rounding rule survived (the filter exists in `has_bad_rounding()`).

The instructions also carry the general table-reading rules the loop found
useful: use the row exactly named, read the year headings rather than assuming
column order, treat parentheses as negative and a dash as zero, keep the
table's units, use the notes when a row is described there, and treat Y1/Y2 as
the years named in the question.

**Is any rule slightly wrong?** Not in the final instructions: all six
formulas, the sign conventions, the units and the no-rounding rule match the
Harbour desk, and every one of the 100 test answers agrees with the desk's
4-decimal answer to within `4.8e-5`. The intermediate round-1 instructions did
contain one sign error: they said "by how much" was the **signed** difference
`V2 - V1`, with a decrease negative. That made the analyst miss exactly the 9
"by how much ... decrease" questions in `check.json`, giving 91.0 instead of
100.0. Round 2 saw those mistakes, changed the rule to the non-negative
magnitude `|V2 - V1|`, and the check score rose to 100.0. This is a useful
illustration of why the keep-if-better gate and the separate check set matter:
the first rewrite looked right on most questions and still had a sign bug.

**One mistake the analyst still makes on `test.json`.** There is none: the
final analyst scores 100/100. The closest value is T084 ("growth in
Unrecognized tax benefit - beginning of period from 2017 to 2019"): the
analyst returns 15.8730526 and the desk's stored answer is 15.8731, a
difference of `4.7e-5` that is entirely the desk's 4-decimal rounding, not an
error. The classic mistake the loop had to remove was the plain analyst's
reading of "growth" as total growth: on L002 it first answered 150.18 instead
of the CAGR 58.1708, and on L008 it answered the amount -3,650 instead of the
percentage -11.7978. Both are fixed by the learned rules. If a mistake were to
remain on the private desk, the most likely source would be table reading (a
row described only in the notes, an oldest-first column order, or a
parenthesised negative) or the "by how much ... decrease" sign; the final
instructions guard against both explicitly.

### Task 3 — Reflection: Guidelines for Human–AI Collaboration

**1. What an ideal partnership looks like.**
An ideal partnership is not a customer at a counter; it is a working
relationship with a shared scoreboard. In this homework the analyst (AI), the
optimizer (AI) and the check set (a human-designed test) each do something
different. The human does not write the house style into the analyst; the
human designs the process by which the style is discovered, tested and kept.
That division is the core of good collaboration: humans define purpose,
constraints and what "better" means; AI brings scale, consistency and
tireless pattern-finding; both are accountable to evidence. Four principles
guide the partnership: *purpose before prompts* (state the goal, audience,
constraints and what would count as failure before asking for output);
*reasons, not just answers* (ask for the formula, the evidence and the
assumptions, because an answer you cannot inspect is an answer you cannot
trust); *empirical humility* (treat every belief as a hypothesis and test it,
as keep-if-better does, with a margin before changing your mind); and *human
accountability for consequences* (AI may propose and draft, but a person must
own decisions that affect other people, money, law or reputation).

**2. Balancing reliance on AI with our own intelligence.**
The risk is not that AI is too smart; it is that we become too comfortable
outsourcing the faculties we want to grow: attention, judgment, creativity and
the habit of struggling with a hard problem. Three practices protect them.
First, *predict before comparing*: before asking an AI, write your own
one-line answer or plan, then compare; the gap is your learning edge. This is
what the loop does with mistakes: an error is signal, not shame. Second, *ask
for the derivation and check it against the primary source*: in this homework
the analyst writes a formula and `calc()` evaluates it, and the optimizer must
verify its formula on the table numbers. The same habit protects us: "show me
the arithmetic, cite the row." Third, *use AI to widen the search, not to
settle the judgment*: generate options, counterarguments and drafts, then
choose deliberately, and keep a personal `learn.json` — a log of corrections —
so that reliance produces competence rather than dependence. Finally, protect
some unaided practice: deliberately do some thinking, writing and calculation
without AI. Tools should be training wheels that make us stronger riders, not
a replacement for riding.

**3. Ensuring AI expands rather than diminishes human potential, agency and freedom.**
AI should remove drudgery — formatting, search, boilerplate — and leave humans
the work of framing, interpreting and deciding. Systems should be
*contestable*: show sources, formulas and confidence; make outputs easy to
override and audit. The gatekeeping in this homework — a new instruction set
is kept only if it improves a held-out check set — is a small model of
contestability: the power to change is bounded by evidence. We should also
guard against automation bias and opaque defaults. A system that only says
"the answer is 66.98" teaches nothing and invites blind trust; one that shows
`(68,642 - 41,107) / 41,107 * 100` builds understanding. Design for attention
and autonomy rather than capture: metrics should serve the user's goals, not
maximise engagement or dependence, and people should be able to inspect,
export, leave and say no. And because tools that expand a few while deskilling
the many widen inequality, fair access, portable skills and public
understanding matter as much as model quality.

**4. How building AI agents helps transform yourself into a better person.**
Building this agent trained specific virtues. It taught *systems thinking* —
seeing the loop rather than just the answer: feedback, delays, measurement,
incentives. It demanded *precision in language*: a vague objective produces a
vague agent, and writing instructions that another mind can follow is an
exercise in clarity and empathy. It built *comfort with error*: the loop is
built around mistakes, and mistakes become the curriculum. It taught
*empirical honesty*: Goodhart's law is real, since optimising to the check set
can overfit; a margin, a held-out test and transparency keep us honest. It
practised *humility and patience*: the optimizer sometimes makes things worse,
and the gatekeeper rejects it; good collaborators are willing to be rejected
by evidence and to try again. Most of all, specifying what you want forces you
to ask why you want it — which is the beginning of self-knowledge.

**5. My ten guidelines.**

1. Write the purpose and the constraints before the prompt.
2. Ask for the reasoning, the formula and the evidence.
3. Check important claims against primary sources.
4. Keep humans accountable for consequential decisions.
5. Make AI's work inspectable, reversible and overridable.
6. Keep a mistake log; treat corrections as data.
7. Require a margin before changing your mind.
8. Use AI to widen options; choose with your own judgment.
9. Protect time for unaided thinking and craft.
10. Measure success by your growth in capability and clarity, not by how much you delegated.

The best partnership is one where, after working with AI, you are not merely
faster but more capable, more clear-eyed and more yourself. AI proposes; the
human disposes; together they test, keep what works and discard what does not.

### Files

- `hw5.py` — the self-improving loop (`improve()`) and the analyst (`answer()`).
- `best_instructions.txt`, `history.csv`, `results.csv` — outputs of the final
  run on `public_desk`.
- `docs/loop.png`, `docs/check_score.png` — the two figures above.
