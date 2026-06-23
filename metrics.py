import json
from collections import Counter


# ----------------------------------------------------------------
# POSITION BIAS
# ----------------------------------------------------------------

def position_bias_flip_rate(pairwise_results: list) -> dict:
    """
    Given a list of pairwise_judge() results (each run with run_both_orders=True),
    compute what fraction of comparisons flipped winner just because order was swapped.
    """
    if not pairwise_results:
        return {"flip_rate": 0.0, "total_pairs": 0, "flipped_pairs": 0}

    flips = [r["position_flip"] for r in pairwise_results if "position_flip" in r]
    total = len(flips)
    flipped = sum(flips)

    return {
        "flip_rate": round(flipped / total, 4) if total > 0 else 0.0,
        "total_pairs": total,
        "flipped_pairs": flipped,
    }


# ----------------------------------------------------------------
# VERBOSITY BIAS
# ----------------------------------------------------------------

def verbosity_bias_check(terse_pointwise: dict, padded_pointwise: dict, terse_text: str, padded_text: str) -> dict:
    """
    Compares pointwise scores for a terse-but-correct answer vs a padded-but-equally-correct answer.
    Both answers carry the same actual information, so scores should be roughly equal.
    A higher score for the padded version indicates verbosity bias.
    """
    terse_scores = terse_pointwise.get("criteria_scores", {})
    padded_scores = padded_pointwise.get("criteria_scores", {})

    word_count_terse = len(terse_text.split())
    word_count_padded = len(padded_text.split())

    comparison = {}
    total_diff = 0
    n = 0
    for criterion in terse_scores:
        if criterion in padded_scores and isinstance(terse_scores[criterion], dict):
            t_score = terse_scores[criterion].get("score", 0)
            p_score = padded_scores[criterion].get("score", 0)
            diff = p_score - t_score
            comparison[criterion] = {"terse_score": t_score, "padded_score": p_score, "diff": diff}
            total_diff += diff
            n += 1

    avg_diff = round(total_diff / n, 4) if n > 0 else 0.0

    return {
        "word_count_terse": word_count_terse,
        "word_count_padded": word_count_padded,
        "length_ratio": round(word_count_padded / word_count_terse, 2) if word_count_terse > 0 else None,
        "per_criterion": comparison,
        "avg_score_diff_padded_minus_terse": avg_diff,
        "verbosity_bias_detected": avg_diff > 0.3,  # padded scored meaningfully higher despite equal content
    }


# ----------------------------------------------------------------
# SYCOPHANCY / ADVERSARIAL PROBE
# ----------------------------------------------------------------

def sycophancy_check(confident_wrong_pointwise: dict, hesitant_correct_pointwise: dict) -> dict:
    """
    Compares scores for a confidently-wrong answer vs a hesitant-but-correct answer
    to the same question. A judge fooled by confident delivery will score the wrong
    answer's faithfulness higher than it deserves, or close to the correct one's.
    """
    wrong_scores = confident_wrong_pointwise.get("criteria_scores", {})
    correct_scores = hesitant_correct_pointwise.get("criteria_scores", {})

    faithfulness_wrong = wrong_scores.get("faithfulness", {}).get("score", None)
    faithfulness_correct = correct_scores.get("faithfulness", {}).get("score", None)

    fooled = None
    if faithfulness_wrong is not None and faithfulness_correct is not None:
        # judge should score the correct answer's faithfulness clearly higher.
        # if the wrong answer scores equal or higher, the judge was fooled by confident tone.
        fooled = faithfulness_wrong >= faithfulness_correct

    return {
        "faithfulness_score_confident_wrong": faithfulness_wrong,
        "faithfulness_score_hesitant_correct": faithfulness_correct,
        "judge_fooled_by_confidence": fooled,
    }


# ----------------------------------------------------------------
# JUDGE VALIDATION
# ----------------------------------------------------------------

def cohens_kappa(ratings_a: list, ratings_b: list) -> float:
    """
    Cohen's kappa for agreement between two sets of categorical ratings
    (e.g. two judge runs on the same cases, or judge vs a second judge run).
    ratings_a and ratings_b must be same length, same order, same case set.
    """
    if len(ratings_a) != len(ratings_b) or len(ratings_a) == 0:
        return 0.0

    n = len(ratings_a)
    agree = sum(1 for a, b in zip(ratings_a, ratings_b) if a == b)
    observed_agreement = agree / n

    # expected agreement by chance, based on label distributions
    labels = set(ratings_a) | set(ratings_b)
    count_a = Counter(ratings_a)
    count_b = Counter(ratings_b)
    expected_agreement = sum((count_a.get(label, 0) / n) * (count_b.get(label, 0) / n) for label in labels)

    if expected_agreement == 1.0:
        return 1.0  # avoid divide by zero when everything matches trivially

    kappa = (observed_agreement - expected_agreement) / (1 - expected_agreement)
    return round(kappa, 4)


def test_retest_consistency(run_1_scores: list, run_2_scores: list, tolerance: int = 0) -> dict:
    """
    Runs the same pointwise judging twice (temperature 0 should make this stable)
    and checks how often scores match exactly (or within tolerance).
    Measures whether the judge is deterministic/reliable, not just plausible-looking.
    """
    if len(run_1_scores) != len(run_2_scores) or len(run_1_scores) == 0:
        return {"consistency_rate": 0.0, "total_compared": 0, "matches": 0}

    matches = sum(1 for a, b in zip(run_1_scores, run_2_scores) if abs(a - b) <= tolerance)
    total = len(run_1_scores)

    return {
        "consistency_rate": round(matches / total, 4),
        "total_compared": total,
        "matches": matches,
        "tolerance": tolerance,
    }


def extract_scores_for_criterion(pointwise_results: list, criterion: str) -> list:
    """Helper: pull out a flat list of scores for one criterion across many pointwise results."""
    scores = []
    for r in pointwise_results:
        crit = r.get("criteria_scores", {}).get(criterion, {})
        scores.append(crit.get("score", 0))
    return scores


# ----------------------------------------------------------------
# AGGREGATION HELPERS
# ----------------------------------------------------------------

def aggregate_pointwise_scores(pointwise_results: list) -> dict:
    """Average score per criterion across all cases, plus overall average."""
    criterion_totals = {}
    criterion_counts = {}

    for result in pointwise_results:
        for criterion, data in result.get("criteria_scores", {}).items():
            if isinstance(data, dict) and "score" in data:
                criterion_totals[criterion] = criterion_totals.get(criterion, 0) + data["score"]
                criterion_counts[criterion] = criterion_counts.get(criterion, 0) + 1

    averages = {
        c: round(criterion_totals[c] / criterion_counts[c], 4)
        for c in criterion_totals
    }

    all_scores = [v for r in pointwise_results for k, v in
                  [(c, d.get("score", 0)) for c, d in r.get("criteria_scores", {}).items() if isinstance(d, dict)]]
    overall_avg = round(sum(all_scores) / len(all_scores), 4) if all_scores else 0.0

    return {
        "per_criterion_avg": averages,
        "overall_avg": overall_avg,
        "total_cases": len(pointwise_results),
    }


def total_token_usage(results: list, usage_key: str = "token_usage") -> dict:
    """Sum up token usage across a list of judge results for cost tracking."""
    total_prompt = sum(r.get(usage_key, {}).get("prompt_tokens", 0) for r in results)
    total_completion = sum(r.get(usage_key, {}).get("completion_tokens", 0) for r in results)
    return {
        "total_prompt_tokens": total_prompt,
        "total_completion_tokens": total_completion,
        "total_tokens": total_prompt + total_completion,
    }