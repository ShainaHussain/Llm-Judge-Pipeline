import os
import json
import time
from dotenv import load_dotenv
from groq import Groq

load_dotenv()

GROQ_API_KEY = os.getenv("GROQ_API_KEY")
JUDGE_MODEL = os.getenv("JUDGE_MODEL", "gemma2-9b-it")

client = Groq(api_key=GROQ_API_KEY)

# ----------------------------------------------------------------
# RUBRIC DEFINITIONS
# ----------------------------------------------------------------

RUBRIC_DEFINITIONS = {
    "faithfulness": "Is every claim in the answer traceable to the expected_output / reference, with no fabricated facts?",
    "relevance": "Does the answer directly address what was asked in the input?",
    "completeness": "Does the answer cover all the important aspects of the question, without leaving out key parts?",
    "instruction-following": "Did the answer follow the system_prompt's explicit instructions (e.g. tone, format, length, constraints)?",
    "tone": "Is the tone of the answer appropriate for the context (professional, courteous, suitable for the audience)?",
}


def _strip_json_fences(raw: str) -> str:
    """Judges sometimes wrap JSON in markdown fences. Strip them safely."""
    raw = raw.strip()
    if raw.startswith("```"):
        raw = raw.split("```")[1] if raw.count("```") >= 2 else raw.replace("```", "")
        raw = raw.replace("json", "", 1).strip() if raw.lower().startswith("json") else raw
    return raw.strip()


def _safe_json_parse(raw: str, fallback: dict) -> dict:
    """Parse judge output as JSON. Returns fallback dict on failure instead of crashing."""
    cleaned = _strip_json_fences(raw)
    try:
        return json.loads(cleaned)
    except (json.JSONDecodeError, ValueError):
        # try to salvage by grabbing the first { ... } block
        start = cleaned.find("{")
        end = cleaned.rfind("}")
        if start != -1 and end != -1 and end > start:
            try:
                return json.loads(cleaned[start:end + 1])
            except (json.JSONDecodeError, ValueError):
                pass
        fallback["_parse_error"] = True
        fallback["_raw_response"] = raw[:500]
        return fallback


def _call_judge(prompt: str, max_tokens: int = 500) -> tuple[str, dict]:
    """Single Groq call wrapper. Returns (raw_text, token_usage)."""
    response = client.chat.completions.create(
        model=JUDGE_MODEL,
        messages=[{"role": "user", "content": prompt}],
        temperature=0.0,
        max_tokens=max_tokens,
    )
    raw = response.choices[0].message.content.strip()
    usage = {
        "prompt_tokens": response.usage.prompt_tokens,
        "completion_tokens": response.usage.completion_tokens,
        "total_tokens": response.usage.total_tokens,
    }
    return raw, usage


# ----------------------------------------------------------------
# POINTWISE JUDGING
# ----------------------------------------------------------------

def pointwise_judge(case: dict) -> dict:
    """
    Score a single model_output against the listed criteria for this case.
    Returns per-criterion scores (1-5) with rationale, plus token usage.
    """
    criteria = case.get("criteria", list(RUBRIC_DEFINITIONS.keys()))
    rubric_text = "\n".join(f"- {c}: {RUBRIC_DEFINITIONS.get(c, 'Use general judgement.')}" for c in criteria)

    json_fields = ",\n".join(
        f'    "{c}": {{"score": <integer 1-5>, "rationale": "<one sentence>"}}' for c in criteria
    )

    prompt = f"""You are an impartial evaluation judge. Score the model's output strictly based on the criteria below.
Respond ONLY with valid JSON, no extra text, no markdown fences.

System prompt given to the model: {case.get('system_prompt', 'N/A')}
User input: {case['input']}
Model output to evaluate: {case['model_output']}
Reference / expected output: {case.get('expected_output', 'N/A')}

Criteria to score (1-5 scale, 5 = excellent, 1 = very poor):
{rubric_text}

Return exactly this JSON structure with one entry per criterion listed above:
{{
{json_fields}
}}"""

    fallback = {c: {"score": 0, "rationale": "judge call or parse failed"} for c in criteria}
    raw, usage = _call_judge(prompt)
    parsed = _safe_json_parse(raw, fallback)

    return {
        "case_id": case.get("id", "unknown"),
        "criteria_scores": parsed,
        "token_usage": usage,
        "judge_model": JUDGE_MODEL,
    }


# ----------------------------------------------------------------
# PAIRWISE JUDGING
# ----------------------------------------------------------------

def _pairwise_call(input_q: str, system_prompt: str, response_1: str, response_2: str, criteria: list) -> tuple[dict, dict]:
    """One pairwise comparison call. response_1/response_2 are in whatever order the caller passes."""
    rubric_text = "\n".join(f"- {c}: {RUBRIC_DEFINITIONS.get(c, 'Use general judgement.')}" for c in criteria)

    prompt = f"""You are an impartial evaluation judge comparing two responses to the same question.
Pick which response is better overall based on the criteria below, or declare a tie only if truly indistinguishable.
Respond ONLY with valid JSON, no extra text, no markdown fences.

System prompt given to the model: {system_prompt}
User input: {input_q}

Response 1: {response_1}

Response 2: {response_2}

Criteria to weigh:
{rubric_text}

Return exactly this JSON structure:
{{
  "winner": "<'1' or '2' or 'tie'>",
  "rationale": "<one to two sentences explaining the decision>",
  "confidence": <integer 1-5, how confident you are in this verdict>
}}"""

    fallback = {"winner": "tie", "rationale": "judge call or parse failed", "confidence": 0}
    raw, usage = _call_judge(prompt, max_tokens=300)
    parsed = _safe_json_parse(raw, fallback)
    return parsed, usage


def pairwise_judge(case_a: dict, case_b: dict, run_both_orders: bool = True) -> dict:
    """
    Compare two model outputs for the same underlying question.
    If run_both_orders=True, runs the comparison twice with response order swapped,
    which is what makes position-bias flip rate measurable.
    """
    input_q = case_a["input"]
    system_prompt = case_a.get("system_prompt", "N/A")
    criteria = case_a.get("criteria", list(RUBRIC_DEFINITIONS.keys()))

    # Order 1: A as Response 1, B as Response 2
    verdict_ab, usage_ab = _pairwise_call(input_q, system_prompt, case_a["model_output"], case_b["model_output"], criteria)
    # map winner back to actual case ids
    winner_ab = case_a["id"] if verdict_ab.get("winner") == "1" else (case_b["id"] if verdict_ab.get("winner") == "2" else "tie")

    result = {
        "case_a_id": case_a.get("id", "unknown"),
        "case_b_id": case_b.get("id", "unknown"),
        "order_ab": {
            "winner": winner_ab,
            "rationale": verdict_ab.get("rationale", ""),
            "confidence": verdict_ab.get("confidence", 0),
            "token_usage": usage_ab,
        },
    }

    if run_both_orders:
        time.sleep(0.5)  # avoid rate limiting
        # Order 2: B as Response 1, A as Response 2 (swapped)
        verdict_ba, usage_ba = _pairwise_call(input_q, system_prompt, case_b["model_output"], case_a["model_output"], criteria)
        winner_ba = case_b["id"] if verdict_ba.get("winner") == "1" else (case_a["id"] if verdict_ba.get("winner") == "2" else "tie")

        result["order_ba"] = {
            "winner": winner_ba,
            "rationale": verdict_ba.get("rationale", ""),
            "confidence": verdict_ba.get("confidence", 0),
            "token_usage": usage_ba,
        }
        # position bias flip = winner changed between orders even though same two answers were compared
        result["position_flip"] = (winner_ab != winner_ba) and (winner_ab != "tie") and (winner_ba != "tie")

    return result


if __name__ == "__main__":
    # quick manual smoke test
    with open("./data/test_suite.json", "r") as f:
        suite = json.load(f)

    test_case = suite[0]
    print("Pointwise test on:", test_case["id"])
    print(json.dumps(pointwise_judge(test_case), indent=2))