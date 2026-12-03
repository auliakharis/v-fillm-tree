"""
run_llm_eval.py
====================
Runs LLM evaluation on two Q&A datasets:

  10q  — 10q/final_qa_dataset.json
         context: one spreadsheet row per company from 10q/financial_spreadsheet.json

  single  — output/synthetic/synthetic_questions.json (2-generate-questions.py; override with --questions-single)
         context: all yearly rows for the entity from output/synthetic/synthetic_company_data.json
         (1-generate-data.py; override with --sheet-single)

For each question, a prompt is built:
  "You are a financial data assistant. Given the following financial sheets statements below
   [company financial sheet]
   Answer the following question using only the given instruction.
   [question]
   Answer only the final numeric value and give your reasoning."

Models evaluated (loaded from /cluster/scratch/$USER/models/):
  - Qwen3.5-4B
  - Qwen3.5-9B

Accuracy is computed as the fraction of answers within a relative tolerance
of the ground-truth numeric answer (default ±1%).

Usage:
  python run_llm_eval.py
  python run_llm_eval.py --limit 20 --tol 0.1
  python run_llm_eval.py --models Qwen3.5-4B --limit 10
  python run_llm_eval.py --output results.json

for the multi turn : 
the system message (financial data) is added once at the start of history and stays there for all turns — it's never re-added. But because history is passed in full each time, the model does see it on every turn:

history = [system_msg]          # ← financial data added once here

# Turn 1: history = [system_msg, user1]                            ✓ data present
# Turn 2: history = [system_msg, user1, asst1, user2]             ✓ data present  
# Turn 3: history = [system_msg, user1, asst1, user2, asst2, user3] ✓ data present
Since system_msg is always the first element in history, it's included in every apply_chat_template call. So the model sees the financial sheets on every single turn — it's just sent once in the list rather than duplicated.

"""

import argparse
import csv
import json
import os
import re
import sys
import time
from datetime import datetime
from pathlib import Path
from enum import Enum, auto
from typing import Any

from together import AsyncTogether
import openai
from dotenv import load_dotenv
from fireworks import AsyncFireworks
import asyncio

load_dotenv()


class ModelSource(Enum):
    Apertus = auto()
    Together = auto()
    Firework = auto()
    Local = auto()  # any OpenAI-compatible server, e.g. `vllm serve` on a GPU node

MODEL_SOURCE = None

_client = None
_rpm: float | None = None  # client-side cap in requests per minute; None = no cap
_base_url: str | None = None  # --base-url, for the Local provider
_concurrency = 4               # --concurrency: multi-turn questions in flight at once
_next_slot = 0.0           # time.monotonic() at which the next request may be sent
RETRY_STATUS = {429, 500, 502, 503, 504}
MAX_ATTEMPTS = 8


def make_client():
    if MODEL_SOURCE == ModelSource.Apertus:
        return openai.AsyncClient(
            api_key=os.environ.get("CSCS_SERVING_API"),
            base_url="https://api.swissai.svc.cscs.ch/v1",
        )
    if MODEL_SOURCE == ModelSource.Local:
        return openai.AsyncClient(api_key=os.environ.get("LOCAL_API_KEY", "EMPTY"), base_url=_base_url)
    if MODEL_SOURCE == ModelSource.Together:
        return AsyncTogether()
    return AsyncFireworks()


def run_async(coro):
    """asyncio.run() with a fresh client: an async client is bound to the event loop that first
    used it, so reusing one across asyncio.run() calls fails with 'Event loop is closed'."""
    global _client, _next_slot
    _client = make_client()
    _next_slot = 0.0
    return asyncio.run(coro)


async def _chat(**kwargs):
    """chat.completions.create, spaced to stay under _rpm and retried on rate-limit/server errors."""
    global _next_slot
    for attempt in range(1, MAX_ATTEMPTS + 1):
        if _rpm:
            now = time.monotonic()
            wait = _next_slot - now
            _next_slot = max(now, _next_slot) + 60.0 / _rpm
            if wait > 0:
                await asyncio.sleep(wait)
        try:
            return await _client.chat.completions.create(**kwargs)
        except Exception as err:
            status = getattr(err, "status_code", None)
            if status not in RETRY_STATUS or attempt == MAX_ATTEMPTS:
                raise
            m = re.search(r"[Rr]etry after (\d+)", str(err))
            delay = int(m.group(1)) + 1 if m else min(120, 5 * 2 ** (attempt - 1))
            print(f"    HTTP {status}, retry {attempt}/{MAX_ATTEMPTS - 1} in {delay}s", flush=True)
            await asyncio.sleep(delay)

# ---------------------------------------------------------------------------
# Paths
# ---------------------------------------------------------------------------

BASE_DIR = Path(__file__).parent.parent
MODELS_DIR = Path(f"/cluster/scratch/{os.environ.get('USER', 'user')}/models")
BASE_DIR = BASE_DIR / "compiler_pipeline_adversarial"
DATASET_10Q = BASE_DIR / "10q" / "final_qa_dataset.json"
SHEET_10Q   = BASE_DIR / "10q" / "financial_spreadsheet.json"

# single comes straight from the generator pipeline (script/generator-pipeline) output folder.
REPO_OUTPUT_DIR = Path(__file__).resolve().parents[2] / "output"
DATASET_SINGLE = REPO_OUTPUT_DIR / "synthetic" / "synthetic_questions.json"
SHEET_SINGLE   = REPO_OUTPUT_DIR / "synthetic" / "synthetic_company_data.json"
DATASET_MT  = BASE_DIR.parent.parent /  "output_augmented.json"
SHEET_MT    = BASE_DIR / "output" / "financial_spreadsheet.json"  # same synthetic companies
DEFAULT_MODELS = ["swiss-ai/Apertus-70B-Instruct-2509",
                  "Qwen/Qwen3-Coder-30B-A3B-Instruct",
                  "meta-llama/Llama-3.3-70B-Instruct",
                  "openai/gpt-oss-120b-evMj",
                  "deepseek-ai/deepseek-coder-33b-instruct",]
# DEFAULT_MODELS = ["swiss-ai/Apertus-70B-Instruct-2509"]


# ---------------------------------------------------------------------------
# Data loading
# ---------------------------------------------------------------------------

def load_json(path: Path) -> list:
    with open(path) as f:
        return json.load(f)


def build_10q_sheet_lookup(sheet: list) -> dict:
    """company_name -> dict of financial fields."""
    return {row["company_name"]: row for row in sheet}


def build_single_sheet_lookup(sheet: list) -> dict:
    """company_name -> list of rows (one per year), sorted by year."""
    lookup: dict = {}
    for row in sheet:
        name = row["company_name"]
        lookup.setdefault(name, []).append(row)
    for name in lookup:
        lookup[name].sort(key=lambda r: r.get("year", "0"))
    return lookup


# ---------------------------------------------------------------------------
# Prompt builders
# ---------------------------------------------------------------------------

def sheet_to_text_10q(row: dict) -> str:
    """Format a 10-Q spreadsheet row as readable key-value text."""
    lines = []
    for k, v in row.items():
        lines.append(f"  {k}: {v}")
    return "\n".join(lines)


CONCEPT_METADATA_PATH = Path(__file__).resolve().parents[2] / "configs" / "concept_metadata.json"
UNIT_LABELS = {"M_USD": "millions of USD", "ratio": "ratio", "M_shares": "millions of shares",
               "USD": "USD", "count": "count"}


def _load_field_units() -> dict:
    """field -> human-readable unit, from configs/concept_metadata.json (empty if the file is missing)."""
    try:
        with open(CONCEPT_METADATA_PATH) as f:
            define = json.load(f).get("define", {})
    except FileNotFoundError:
        return {}
    return {k: UNIT_LABELS.get(v.get("unit"), v.get("unit")) for k, v in define.items() if v.get("unit")}


FIELD_UNITS = _load_field_units()


def sheet_to_text_single(rows: list) -> str:
    """Format multiple annual rows for a company as a table-like text, each value labelled with its unit."""
    if not rows:
        return "(no data)"
    lines = []
    company = None
    for row in rows:
        if row.get("company_name") != company:
            company = row.get("company_name")
            lines.append(f"Company: {company}")
        year = row.get("year", "?")
        lines.append(f"  Year {year}:")
        for k, v in row.items():
            if k not in ("company_name", "year"):
                unit = FIELD_UNITS.get(k)
                lines.append(f"    {k}: {v} ({unit})" if unit else f"    {k}: {v}")
    return "\n".join(lines)


def find_company(question_text: str, sheet_lookup: dict) -> str | None:
    """Return the first company name from sheet_lookup that appears in question_text."""
    for name in sheet_lookup:
        if name in question_text:
            return name
    return None


def build_prompt(sheet_text: str, question: str) -> str:
    return (
    "ROLE: Financial analyst. Answer using ONLY the data below. No commentary.\n\n"
    "=== DATA ===\n"
    f"{sheet_text}\n"
    "=== END ===\n\n"
    f"QUESTION: {question}\n\n"
    "RULES:\n"
    "- Extract only the numbers you need.\n"
    "- Show calculations in 1–3 lines max if needed.\n"
    "- Last line MUST be: Answer: <value>\n"
    "- <value> is either a number, True, or False. Nothing else.\n"
    "- Do NOT explain, summarize, or add anything after the Answer line.\n\n"
    "- Do NOT show your thinking process.\n\n" 
    "SOLVE NOW:"
    )

# ---------------------------------------------------------------------------
# Answer extraction
# ---------------------------------------------------------------------------

def extract_number(text: str) -> float | bool | None:
    """
    Extract the value from the 'Answer: <value>' line.
    Handles numbers, True/False. Falls back to last number if no Answer line found.
    """
    # 1. Look for explicit "Answer: <value>" line (case-insensitive)
    match = re.search(r'Answer\s*:\s*(.+)', text, re.IGNORECASE)
    if match:
        raw = match.group(1).strip().rstrip(".,;")

        # Check for True/False first
        if raw.lower() == "true":
            return True
        if raw.lower() == "false":
            return False

        # Try to parse as number
        cleaned = re.sub(r'(\d),(\d)', r'\1\2', raw)
        num_match = re.search(r'-?\d+(?:\.\d+)?(?:[eE][+-]?\d+)?', cleaned)
        if num_match:
            return float(num_match.group())

    # 2. Fallback: last number in text (less reliable)
    cleaned = re.sub(r'(\d),(\d)', r'\1\2', text)
    matches = re.findall(r'-?\d+(?:\.\d+)?(?:[eE][+-]?\d+)?', cleaned)
    return float(matches[-1]) if matches else None


def is_correct(predicted, ground_truth, tol: float) -> bool:
    if predicted is None or ground_truth is None:
        return False

    # Boolean comparison
    if isinstance(predicted, bool) or isinstance(ground_truth, bool):
        return predicted == ground_truth

    # Coerce string ground truth to float; skip if not numeric
    if isinstance(ground_truth, str):
        try:
            ground_truth = float(ground_truth.replace(",", ""))
        except ValueError:
            return False

    # Numeric comparison
    if ground_truth == 0:
        return abs(predicted) < 1e-6
    return abs(predicted - ground_truth) / abs(ground_truth) <= tol


# ---------------------------------------------------------------------------
# LLM inference
# ---------------------------------------------------------------------------

def strip_thinking_tags(text: str) -> str:
    """Extract only the final message content, discarding thinking blocks and special tokens."""
    # The format is: <|channel|>analysis<|message|>THINKING<|end|><|start|>assistant<|channel|>final<|message|>ANSWER
    # Split on <|message|> and take the last segment as the final answer content
    parts = re.split(r'<\|message\|>', text)
    if len(parts) > 1:
        last = parts[-1]
        # Strip any trailing <|end|> or other special tokens
        last = re.sub(r'<\|[^|]*\|>', '', last)
        return last.strip()
    # Fallback: strip all special token blocks and standalone tokens
    text = re.sub(r'<\|(?!end\|)[^|]*\|>.*?<\|end\|>', '', text, flags=re.DOTALL)
    text = re.sub(r'<\|[^|]*\|>', '', text)
    return text.strip()


def _sanitize_messages(messages: list) -> list:
    """Strip thinking tags from all assistant messages before sending to API."""
    sanitized = []
    for msg in messages:
        if msg.get("role") == "assistant":
            sanitized.append({**msg, "content": strip_thinking_tags(msg["content"])})
        else:
            sanitized.append(msg)
    return sanitized


async def run_inference(model_name: str, prompt: str, max_new_tokens: int = 512) -> str:
    """Call the API with a single user prompt and return the response text."""
    if MODEL_SOURCE != ModelSource.Firework:
        response = await _chat(
            model=model_name,
            messages=[
                {"role": "system", "content": "Do not show your thinking process. Output only the answer."},
                {"role": "user", "content": prompt},
            ],
            max_tokens=max_new_tokens,
            extra_body={"chat_template_kwargs": {"enable_thinking": False}},
        )
    else:
        response = await _chat(
            model=model_name,
            messages=[
                {"role": "system", "content": "Do not show your thinking process. Output only the answer."},
                {"role": "user", "content": prompt},
            ],
            max_tokens=max_new_tokens,
        )
    return response.choices[0].message.content.strip()


async def run_multiturn_inference(model_name: str, messages: list, max_new_tokens: int = 2048) -> str:
    """Call the API with a full conversation history and return the response text."""
    response = await _chat(
        model=model_name,
        messages=_sanitize_messages(messages),
        max_tokens=max_new_tokens,
        extra_body={"chat_template_kwargs": {"enable_thinking": False}},
    )
    return response.choices[0].message.content.strip()


# ---------------------------------------------------------------------------
# Evaluation loops
# ---------------------------------------------------------------------------

async def evaluate_10q(
    questions: list,
    sheet_lookup: dict,
    model_name: str,
    limit: int | None,
    tol: float,
    max_new_tokens: int = 2048,
) -> list:
    """Evaluate on 10-Q questions. Returns per-question result dicts."""
    results = []
    subset = questions[:limit] if limit else questions
    limit = 10
    if MODEL_SOURCE == ModelSource.Apertus:
        limit = 2
    sem = asyncio.Semaphore(limit)

    async def run_one_10q(i, q):
        async with sem:
            return await run_one_10q_inference_question(i, max_new_tokens, model_name, q, sheet_lookup, subset, tol)

    tasks = [
        asyncio.create_task(run_one_10q(i, q))
        for i, q in enumerate(subset, 1)
    ]

    results = await asyncio.gather(*tasks)
    return results


async def run_one_10q_inference_question(i: int, max_new_tokens: int, model_name: str, q, sheet_lookup: dict, subset: list[Any] | list,
                      tol: float) -> dict[str | Any, str | float | bool | None | Any]:
    company = q.get("company", "")
    question_text = q.get("question", "")
    ground_truth = q.get("answer")

    sheet_row = sheet_lookup.get(company)
    if sheet_row is None:
        print(f"  [{i}/{len(subset)}] SKIP (no sheet for '{company}')")
        return {
            "source": "10q",
            "id": q.get("id"),
            "company": company,
            "depth": q.get("depth"),
            "question": question_text,
            "ground_truth": ground_truth,
            "llm_response": None,
            "predicted": None,
            "correct": False,
            "skip": True,
        }

    sheet_text = sheet_to_text_10q(sheet_row)
    prompt = build_prompt(sheet_text, question_text)

    response = await run_inference(model_name, prompt, max_new_tokens)
    predicted = extract_number(response)
    correct = is_correct(predicted, ground_truth, tol)

    status = "CORRECT" if correct else "WRONG "
    print(f"  [{i}/{len(subset)}] {status} | truth={ground_truth} pred={predicted} | {question_text[:60]}...")

    return {
        "source": "10q",
        "id": q.get("id"),
        "company": company,
        "depth": q.get("depth"),
        "question": question_text,
        "ground_truth": ground_truth,
        "prompt": prompt,
        "llm_response": response,
        "predicted": predicted,
        "correct": correct,
        "skip": False,
    }


def get_sheets(entity: str, sheet_lookup: dict) -> list:
    """The asked-about company's yearly rows only, so single-pass and multi-turn prompts carry the same data."""
    return sheet_lookup.get(entity) or []

async def evaluate_single(
    questions: list,
    sheet_lookup: dict,
    model_name: str,
    limit: int | None,
    tol: float,
    max_new_tokens: int = 2048,
) -> list:
    """Evaluate on single-pass dataset. Returns per-question result dicts."""
    results = []
    subset = questions[:limit] if limit else questions
    sem = asyncio.Semaphore(10)

    async def run_one(i, q):
        async with sem:
            return await ask_one_single_question(i, max_new_tokens, model_name, q, sheet_lookup, subset, tol)

    tasks = [
        asyncio.create_task(run_one(i, q))
        for i, q in enumerate(subset, 1)
    ]

    results = await asyncio.gather(*tasks)
    return results


async def ask_one_single_question(i: int, max_new_tokens: int, model_name: str, q, sheet_lookup: dict,
                               subset: list[Any] | list, tol: float):
    entity = q.get("entity") or q.get("leaf_1_entity", "")
    question_text = q.get("question", "")
    ground_truth = q.get("answer")

    sheet_rows = get_sheets(entity, sheet_lookup)
    if not sheet_rows:
        print(f"  [{i}/{len(subset)}] SKIP (no sheet for '{entity}')")
        return {
            "source": "single",
            "id": q.get("id") or q.get("question_id"),
            "entity": entity,
            "depth": q.get("depth"),
            "question": question_text,
            "ground_truth": ground_truth,
            "llm_response": None,
            "predicted": None,
            "correct": False,
            "skip": True,
        }

    sheet_text = sheet_to_text_single(sheet_rows)
    prompt = build_prompt(sheet_text, question_text)

    response = await run_inference(model_name, prompt, max_new_tokens)
    predicted = extract_number(response)
    correct = is_correct(predicted, ground_truth, tol)

    status = "CORRECT" if correct else "WRONG "
    print(
        f"  [{i}/{len(subset)}] {status} | truth={float(ground_truth):.4f} pred={predicted} | {question_text[:60]}...")

    return {
        "source": "single",
        "id": q.get("id") or q.get("question_id"),
        "entity": entity,
        "depth": q.get("depth"),
        "question": question_text,
        "ground_truth": ground_truth,
        "prompt": prompt,
        "llm_response": response,
        "predicted": predicted,
        "correct": correct,
        "skip": False,
        **question_meta(q, predicted, tol),
    }


QUESTION_META = ("style", "pattern", "metric", "tier", "pair_id", "reference_answer")


def question_meta(q: dict, predicted, tol: float) -> dict:
    """Generator metadata carried into each result, for failure analysis. On counterfactual data,
    matches_reference = the prediction equals the answer on the REAL numbers (answered from memory)."""
    meta = {k: q.get(k) for k in QUESTION_META if q.get(k) not in (None, "")}
    if "reference_answer" in meta:
        meta["matches_reference"] = is_correct(predicted, meta["reference_answer"], tol)
    return meta


def gold_turn_message(q: dict, turn_index: int) -> str | None:
    """--gold-history: assistant message carrying the correct answer of one turn, or None if it is unknown."""
    turns = q.get("turns", [])
    if turn_index >= len(turns) or turns[turn_index].get("ground_truth") is None:
        return None
    truth = turns[turn_index]["ground_truth"]
    if isinstance(truth, (int, float)) and not isinstance(truth, bool):
        truth = f"{truth:.10g}"
    return f"Answer: {truth}"


async def evaluate_multiturn(
    questions: list,
    sheet_lookup: dict,
    model_name: str,
    limit: int | None,
    tol: float,
    max_new_tokens: int = 512,
    gold_history: bool = False,
) -> list:
    """
    Evaluate multi-turn questions.

    For each question the model plays through all conversation turns
    sequentially. The financial context is injected as a system message.
    Accuracy is measured on the final turn against q['answer'].
    """
    subset = [q for q in questions if not q.get("skipped")]
    if limit:
        subset = subset[:limit]

    async def run_one(i: int, q: dict) -> dict:
        qid = q.get("question_id")
        original_q = q.get("original_question", "")
        ground_truth = q.get("answer")
        num_turns = q.get("num_turns", 1)
        depth = q.get("depth")

        # Build system message with financial context
        company = find_company(original_q, sheet_lookup)
        system_msg = None
        if company:
            sheet_rows = sheet_lookup.get(company)
            if sheet_rows:
                sheet_text = sheet_to_text_single(sheet_rows)
                system_content = (
                    "You are a financial analyst. Answer using ONLY the data below. "
                    "No commentary.\n\n"
                    "=== DATA ===\n"
                    f"{sheet_text}\n"
                    "=== END ===\n\n"
                    "RULES:\n"
                    "- Extract only the numbers you need.\n"
                    "- Show calculations in 1-3 lines max if needed.\n"
                    "- Last line MUST be: Answer: <value>\n"
                    "- <value> is either a number, True, or False. Nothing else.\n"
                    "- Do NOT explain or add anything after the Answer line.\n"
                    "- Do NOT show your thinking process.\n"
                )
                system_msg = {"role": "system", "content": system_content}

        if company is None:
            print(f"  [{i}/{len(subset)}] SKIP (company not found in spreadsheet) | {original_q[:60]}...")
            return {
                "source": "mt",
                "history": "gold" if gold_history else "model",
                "id": qid,
                "entity": None,
                "depth": depth,
                "num_turns": num_turns,
                "question": original_q,
                "ground_truth": ground_truth,
                "llm_response": None,
                "predicted": None,
                "correct": False,
                "skip": True,
            }

        # Replay conversation turn by turn
        history = [system_msg] if system_msg else []
        final_response = None
        turn_responses = []        # raw model output per turn
        turn_questions = []        # user question text per turn

        for msg in q.get("messages", []):
            if msg["role"] == "user":
                question_text = msg["content"].strip()
                history.append({"role": "user", "content": question_text})
                response = await run_multiturn_inference(model_name, history, max_new_tokens)
                gold = gold_turn_message(q, len(turn_responses)) if gold_history else None
                history.append({"role": "assistant", "content": gold or strip_thinking_tags(response)})
                turn_responses.append(response)
                turn_questions.append(question_text)
                final_response = response
            # assistant placeholder messages are skipped — we fill them ourselves

        predicted = extract_number(final_response) if final_response else None
        correct = is_correct(predicted, ground_truth, tol)

        # Per-turn correctness against intermediate ground truths
        turns_meta = q.get("turns", [])
        turn_correctness = []
        first_failure_depth = None
        for idx, tr in enumerate(turns_meta):
            tr_gt = tr.get("ground_truth")
            tr_response = turn_responses[idx] if idx < len(turn_responses) else None
            tr_question = turn_questions[idx] if idx < len(turn_questions) else tr.get("question", "")
            tr_pred = extract_number(tr_response) if tr_response else None
            tr_correct = is_correct(tr_pred, tr_gt, tol)
            turn_correctness.append({
                "turn_number": tr.get("turn_number"),
                "op": tr.get("op"),
                "question": tr_question,
                "ground_truth": tr_gt,
                "predicted": tr_pred,
                "llm_response": tr_response,
                "correct": tr_correct,
                "is_final": tr.get("is_final", False),
            })
            if not tr_correct and first_failure_depth is None:
                first_failure_depth = tr.get("turn_number")

        status = "CORRECT" if correct else "WRONG "
        try:
            gt_display = f"{float(ground_truth):.4f}"
        except (TypeError, ValueError):
            gt_display = str(ground_truth)
        failure_info = f" first_fail@turn={first_failure_depth}" if not correct and num_turns > 1 else ""
        print(f"  [{i}/{len(subset)}] {status} | turns={num_turns} depth={depth}{failure_info} | "
              f"truth={gt_display} pred={predicted} | {original_q[:50]}...")

        return {
            "source": "mt",
            "history": "gold" if gold_history else "model",
            "id": qid,
            "entity": company,
            "depth": depth,
            "num_turns": num_turns,
            "question": original_q,
            "ground_truth": ground_truth,
            "turn_responses": turn_responses,
            "turn_correctness": turn_correctness,
            "first_failure_depth": first_failure_depth,
            "llm_response": final_response,
            "predicted": predicted,
            "correct": correct,
            "skip": False,
            **question_meta(q, predicted, tol),
        }

    # Questions are independent, so several run at once; turns within a question stay sequential.
    sem = asyncio.Semaphore(_concurrency)

    async def guarded(i: int, q: dict) -> dict:
        async with sem:
            return await run_one(i, q)

    return list(await asyncio.gather(*(guarded(i, q) for i, q in enumerate(subset, 1))))


# ---------------------------------------------------------------------------
# Accuracy summary
# ---------------------------------------------------------------------------

def compute_accuracy(results: list) -> dict:
    evaluated = [r for r in results if not r.get("skip")]
    if not evaluated:
        return {"total": 0, "correct": 0, "accuracy": 0.0}
    correct = sum(1 for r in evaluated if r["correct"])
    # "recovered": final answer correct but had at least one wrong intermediate turn
    recovered = sum(
        1 for r in evaluated
        if r["correct"] and r.get("first_failure_depth") is not None
    )
    return {
        "total": len(evaluated),
        "skipped": len(results) - len(evaluated),
        "correct": correct,
        "accuracy": correct / len(evaluated),
        "recovered": recovered,
    }


def print_summary(model_name: str, results_10q: list, results_single: list, results_mt: list) -> None:
    acc10 = compute_accuracy(results_10q)
    acc90 = compute_accuracy(results_single)
    accmt = compute_accuracy(results_mt)
    total_eval = acc10["total"] + acc90["total"] + accmt["total"]
    total_correct = acc10["correct"] + acc90["correct"] + accmt["correct"]
    overall = total_correct / total_eval if total_eval else 0.0

    print(f"\n{'='*60}")
    print(f"  Model: {model_name}")
    print(f"{'='*60}")
    print(f"  10-Q      : {acc10['correct']}/{acc10['total']}  accuracy = {acc10['accuracy']:.1%}  (skipped {acc10.get('skipped',0)})")
    print(f"  Single    : {acc90['correct']}/{acc90['total']}  accuracy = {acc90['accuracy']:.1%}  (skipped {acc90.get('skipped',0)})")
    print(f"  Multi-turn: {accmt['correct']}/{accmt['total']}  accuracy = {accmt['accuracy']:.1%}  (skipped {accmt.get('skipped',0)})")

    # Break down multi-turn accuracy by number of turns + failure origin
    if results_mt:
        from collections import defaultdict
        by_turns: dict = defaultdict(list)
        for r in results_mt:
            if not r.get("skip"):
                by_turns[r.get("num_turns", "?")].append(r)

        total_recovered = sum(
            1 for r in results_mt
            if not r.get("skip") and r["correct"] and r.get("first_failure_depth") is not None
        )
        if total_recovered:
            print(f"    recovered (correct final, wrong intermediate): {total_recovered}")

        for nt in sorted(by_turns):
            rows = by_turns[nt]
            n_correct = sum(1 for r in rows if r["correct"])
            n_recovered = sum(
                1 for r in rows
                if r["correct"] and r.get("first_failure_depth") is not None
            )
            recovered_str = f"  [{n_recovered} recovered]" if n_recovered else ""
            print(f"    turns={nt}: {n_correct}/{len(rows)}  accuracy = {n_correct/len(rows):.1%}{recovered_str}")
            # For multi-turn questions, show where failures first occur
            if nt > 1:
                failed = [r for r in rows if not r["correct"]]
                if failed:
                    fail_counts: dict = defaultdict(int)
                    for r in failed:
                        fd = r.get("first_failure_depth")
                        fail_counts[fd if fd is not None else "?"] += 1
                    parts = [f"turn {fd}: {cnt}" for fd, cnt in sorted(fail_counts.items(), key=lambda x: (x[0] is None, x[0]))]
                    print(f"      first failure at — {', '.join(parts)}  (of {len(failed)} failed)")

    print(f"  Overall   : {total_correct}/{total_eval}  accuracy = {overall:.1%}")
    print(f"{'='*60}\n")


# ---------------------------------------------------------------------------
# CSV export
# ---------------------------------------------------------------------------

def save_csv(all_results: dict, path: Path, tol: float) -> None:
    """Write a flat CSV with one row per question across all models and datasets."""
    fieldnames = [
        "model", "dataset", "id", "entity", "depth",
        "question", "prompt", "ground_truth", "predicted_answer",
        "reasoning", "correct", "relative_error", "within_tol", "skipped",
    ]
    with open(path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for model_name, model_data in all_results.items():
            for dataset_key in ("10q", "single", "mt"):
                for r in model_data.get(dataset_key, []):
                    gt = r.get("ground_truth")
                    pred = r.get("predicted")
                    try:
                        gt = float(str(gt).replace(",", "")) if gt is not None else None
                    except (ValueError, TypeError):
                        gt = None
                    if gt is not None and pred is not None and gt != 0:
                        rel_err = abs(pred - gt) / abs(gt)
                    else:
                        rel_err = None
                    writer.writerow({
                        "model": model_name,
                        "dataset": dataset_key,
                        "id": r.get("id", ""),
                        "entity": r.get("company") or r.get("entity", ""),
                        "depth": r.get("depth", ""),
                        "question": r.get("question", ""),
                        "prompt": r.get("prompt", ""),
                        "ground_truth": gt,
                        "predicted_answer": pred,
                        "reasoning": r.get("llm_response", ""),
                        "correct": r.get("correct", False),
                        "relative_error": f"{rel_err:.6f}" if rel_err is not None else "",
                        "within_tol": (rel_err is not None and rel_err <= tol),
                        "skipped": r.get("skip", False),
                    })


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def parse_args():
    parser = argparse.ArgumentParser(description="LLM evaluation on 10-Q and Single financial QA datasets")
    parser.add_argument(
        "--models", nargs="+", default=DEFAULT_MODELS,
        help="Model folder names under MODELS_DIR (default: Qwen3.5-4B Qwen3.5-9B)",
    )
    parser.add_argument(
        "--provider", type=str, default="Together",
        help="Together, Fireworks, Apertus, Local (OpenAI-compatible server at --base-url, e.g. vllm serve)",
    )
    parser.add_argument(
        "--base-url", type=str, default="http://localhost:8000/v1",
        help="Server URL for --provider Local (default: http://localhost:8000/v1)",
    )
    parser.add_argument(
        "--limit", type=int, default=None,
        help="Max questions per dataset per model (default: all)",
    )
    parser.add_argument(
        "--tol", type=float, default=0.01,
        help="Relative tolerance for numeric correctness (default: 0.01 = 1%%)",
    )
    parser.add_argument(
        "--max-new-tokens", type=int, default=2048,
        help="Max new tokens to generate per answer (default: 512)",
    )
    parser.add_argument(
        "--output", type=str, default="output_llm/eval_results.json",
        help="Path to save per-question results JSON (default: eval_results.json)",
    )
    parser.add_argument(
        "--csv", type=str, default="output_llm/eval_results.csv",
        help="Path to save per-question results CSV (default: eval_results.csv)",
    )
    parser.add_argument(
        "--datasets", nargs="+",
        choices=["10q", "single", "mt", "multiturn-single", "multiturn-10q", "90q", "multiturn-90q"],
        default=["10q", "single", "mt"],
        help="Which dataset(s) to evaluate. Use multiturn-single or multiturn-10q to auto-generate "
             "multi-turn chains from the source dataset (default: all)",
    )
    parser.add_argument(
        "--questions-single", "--questions-90q", type=Path, default=DATASET_SINGLE,
        help=f"single questions JSON from 2-generate-questions.py (default: {DATASET_SINGLE})",
    )
    parser.add_argument(
        "--sheet-single", "--sheet-90q", type=Path, default=SHEET_SINGLE,
        help=f"single spreadsheet JSON from 1-generate-data.py (default: {SHEET_SINGLE})",
    )
    parser.add_argument(
        "--questions-mt", type=Path, default=DATASET_MT,
        help="Multi-turn questions JSON, e.g. output/real/real_questions_multiturn.json from "
        f"2-generate-questions.py --mode metrics (default: {DATASET_MT})",
    )
    parser.add_argument(
        "--sheet-mt", type=Path, default=SHEET_MT,
        help=f"Spreadsheet JSON for the multi-turn questions (default: {SHEET_MT})",
    )
    parser.add_argument(
        "--gold-history", action="store_true", default=False,
        help="Multi-turn: after each turn put the CORRECT answer in the history instead of the model's own, "
        "so every turn is scored independently (no error carried over from earlier turns)",
    )
    parser.add_argument(
        "--concurrency", type=int, default=None,
        help="Multi-turn questions evaluated at once (default: 32 for Local, 4 otherwise; the --rpm cap still applies)",
    )
    parser.add_argument(
        "--rpm", type=float, default=None,
        help="Max API requests per minute, shared by all requests of a run (default: 14 for Apertus, one under the "
        "CSCS limit per key; no cap for other providers). 429 responses are retried either way",
    )
    args = parser.parse_args()
    # "90q" was the old name of the single-pass dataset (from when it had 90 questions); still accepted.
    legacy = {"90q": "single", "multiturn-90q": "multiturn-single"}
    args.datasets = list(dict.fromkeys(legacy.get(d, d) for d in args.datasets))
    return args


def load_multiturn_generator():
    """Multi-turn chain generation lives in a Multi_turn module that is not part of this repo yet."""
    try:
        from Multi_turn.multi_turn_parser import process_dataset
    except ImportError as err:
        raise SystemExit(
            "multiturn-* datasets need the Multi_turn.multi_turn_parser module, which is not in this repo."
        ) from err
    return process_dataset


def main():
    args = parse_args()

    global MODEL_SOURCE
    global _rpm
    global _base_url

    match args.provider:
        case "Together":
            MODEL_SOURCE = ModelSource.Together
        case "Fireworks":
            MODEL_SOURCE = ModelSource.Firework
        case "Apertus":
            MODEL_SOURCE = ModelSource.Apertus
        case "Local":
            MODEL_SOURCE = ModelSource.Local
        case _:
            raise SystemExit(f"unknown --provider {args.provider!r}")
    _base_url = args.base_url
    global _concurrency
    _concurrency = args.concurrency or (32 if MODEL_SOURCE == ModelSource.Local else 4)
    # The client itself is created per asyncio.run() call, in run_async().
    _rpm = args.rpm if args.rpm is not None else (14 if MODEL_SOURCE == ModelSource.Apertus else None)

    # Load datasets
    print("Loading datasets...")
    if "10q" in args.datasets:
        questions_10q = load_json(DATASET_10Q)
        sheet_lookup_10q = build_10q_sheet_lookup(load_json(SHEET_10Q))
        print(f"  10-Q: {len(questions_10q)} questions, {len(sheet_lookup_10q)} companies")
    else:
        questions_10q, sheet_lookup_10q = [], {}

    if "single" in args.datasets or "multiturn-single" in args.datasets:
        questions_single = load_json(args.questions_single)
        sheet_lookup_single = build_single_sheet_lookup(load_json(args.sheet_single))
        print(f"  Single questions: {args.questions_single}")
        print(f"  Single sheet:     {args.sheet_single}")
        if "single" in args.datasets:
            print(f"  Single: {len(questions_single)} questions, {len(sheet_lookup_single)} companies")
    else:
        questions_single, sheet_lookup_single = [], {}

    if "10q" in args.datasets or "multiturn-10q" in args.datasets:
        if not questions_10q:
            questions_10q = load_json(DATASET_10Q)
            sheet_lookup_10q = build_10q_sheet_lookup(load_json(SHEET_10Q))

    questions_mt, sheet_lookup_mt = [], {}

    if "mt" in args.datasets:
        questions_mt = load_json(args.questions_mt)
        sheet_lookup_mt = build_single_sheet_lookup(load_json(args.sheet_mt))
        non_skipped = sum(1 for q in questions_mt if not q.get("skipped"))
        print(f"  Multi-turn: {len(questions_mt)} total, {non_skipped} non-skipped, {len(sheet_lookup_mt)} companies")

    elif "multiturn-single" in args.datasets:
        print(f"  Generating multi-turn chains from {len(questions_single)} single questions...")
        generate_multiturn = load_multiturn_generator()
        questions_mt = generate_multiturn(questions_single)
        sheet_lookup_mt = sheet_lookup_single
        ts_now = datetime.now().strftime("%Y%m%d_%H%M%S")
        mt_cache = Path("output_llm") / f"mt_from_single_{ts_now}.json"
        mt_cache.parent.mkdir(parents=True, exist_ok=True)
        with open(mt_cache, "w") as f:
            json.dump(questions_mt, f, indent=2)
        non_skipped = sum(1 for q in questions_mt if not q.get("skipped"))
        print(f"  Generated {len(questions_mt)} MT questions ({non_skipped} multi-turn) → {mt_cache}")

    elif "multiturn-10q" in args.datasets:
        print(f"  Generating multi-turn chains from {len(questions_10q)} 10q questions...")
        generate_multiturn = load_multiturn_generator()
        questions_mt = generate_multiturn(questions_10q)
        # wrap single-row dicts in a list so sheet_to_text_single works
        sheet_lookup_mt = {k: [v] for k, v in sheet_lookup_10q.items()}
        ts_now = datetime.now().strftime("%Y%m%d_%H%M%S")
        mt_cache = Path("output_llm") / f"mt_from_10q_{ts_now}.json"
        mt_cache.parent.mkdir(parents=True, exist_ok=True)
        with open(mt_cache, "w") as f:
            json.dump(questions_mt, f, indent=2)
        non_skipped = sum(1 for q in questions_mt if not q.get("skipped"))
        print(f"  Generated {len(questions_mt)} MT questions ({non_skipped} multi-turn) → {mt_cache}")

    all_results = {}

    # One timestamped JSON + CSV per run, rewritten after every model so a crash keeps what finished.
    ts = datetime.now().strftime("%Y%m%d_%H%M%S")
    output_path = Path(args.output)
    output_path = output_path.with_stem(f"{output_path.stem}_{ts}")
    output_path.parent.mkdir(parents=True, exist_ok=True)
    csv_path = Path(args.csv)
    csv_path = csv_path.with_stem(f"{csv_path.stem}_{ts}")
    csv_path.parent.mkdir(parents=True, exist_ok=True)

    for model_name in args.models:
        print(f"\n{'='*60}")
        print(f"  Evaluating model: {model_name}")
        print(f"{'='*60}")

        try:
            if "10q" in args.datasets:
                print(f"\n-- 10-Q evaluation ({args.limit or len(questions_10q)} questions) --")
                results_10q = run_async(evaluate_10q(
                    questions_10q, sheet_lookup_10q, model_name,
                    limit=args.limit, tol=args.tol, max_new_tokens=args.max_new_tokens,
                ))
            else:
                results_10q = []

            if "single" in args.datasets:
                print(f"\n-- Single evaluation ({args.limit or len(questions_single)} questions) --")
                results_single = run_async(evaluate_single(
                    questions_single, sheet_lookup_single, model_name,
                    limit=args.limit, tol=args.tol, max_new_tokens=args.max_new_tokens,
                ))
            else:
                results_single = []

            if questions_mt:
                non_skipped = sum(1 for q in questions_mt if not q.get("skipped"))
                print(f"\n-- Multi-turn evaluation ({args.limit or non_skipped} questions) --")
                results_mt = run_async(evaluate_multiturn(
                    questions_mt, sheet_lookup_mt, model_name,
                    limit=args.limit, tol=args.tol, max_new_tokens=args.max_new_tokens,
                    gold_history=args.gold_history,
                ))
            else:
                results_mt = []
        except Exception as err:
            # Retries are exhausted or the error is not retryable: record it and go on to the next model.
            print(f"\n!! {model_name} failed: {type(err).__name__}: {err}", flush=True)
            continue

        print_summary(model_name, results_10q, results_single, results_mt)

        all_results[model_name] = {
            "10q": results_10q,
            "single": results_single,
            "mt": results_mt,
            "accuracy_10q": compute_accuracy(results_10q),
            "accuracy_single": compute_accuracy(results_single),
            "accuracy_mt": compute_accuracy(results_mt),
        }

        with open(output_path, "w") as f:
            json.dump(all_results, f, indent=2, default=str)
        save_csv(all_results, csv_path, tol=args.tol)
        print(f"Results so far saved to {output_path} and {csv_path}", flush=True)

    # Final comparison across models
    if len(all_results) > 1:
        print("\n=== Model Comparison ===")
        print(f"{'Model':<20} {'10-Q Acc':>10} {'Single Acc':>10} {'MT Acc':>10} {'Overall':>10}")
        print("-" * 62)
        for m, r in all_results.items():
            a10 = r["accuracy_10q"]["accuracy"]
            a90 = r["accuracy_single"]["accuracy"]
            amt = r["accuracy_mt"]["accuracy"]
            t10 = r["accuracy_10q"]["total"]
            t90 = r["accuracy_single"]["total"]
            tmt = r["accuracy_mt"]["total"]
            total = t10 + t90 + tmt
            correct = r["accuracy_10q"]["correct"] + r["accuracy_single"]["correct"] + r["accuracy_mt"]["correct"]
            overall = correct / total if total else 0.0
            print(f"{m:<20} {a10:>10.1%} {a90:>10.1%} {amt:>10.1%} {overall:>10.1%}")


if __name__ == "__main__":
    main()
