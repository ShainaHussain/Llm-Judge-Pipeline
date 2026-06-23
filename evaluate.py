import os
import json
import time
from dotenv import load_dotenv

from judge import pointwise_judge, pairwise_judge, RUBRIC_DEFINITIONS
from metrics import (
    position_bias_flip_rate,
    verbosity_bias_check,
    sycophancy_check,
    cohens_kappa,
    test_retest_consistency,
    extract_scores_for_criterion,
    aggregate_pointwise_scores,
    total_token_usage,
)

load_dotenv()

TEST_SUITE_PATH = "./data/test_suite.json"
REPORT_PATH = "./results/report.json"


def load_suite(path: str = TEST_SUITE_PATH) -> list:
    with open(path, "r") as f:
        return json.load(f)


def get_case(suite: list, case_id: str) -> dict:
    for c in suite:
        if c["id"] == case_id:
            return c
    raise ValueError(f"Case id not found in suite: {case_id}")


def run_pointwise_pass(suite: list) -> list:
    """Run pointwise judging on every case in the suite. Returns list of verdicts."""
    results = []
    for i, case in enumerate(suite):
        print(f"[{i+1}/{len(suite)}] Pointwise judging: {case['id']}")
        verdict = pointwise_judge(case)
        results.append(verdict)
        time.sleep(0.4)  # avoid Groq rate limits
    return results


def run_position_bias_probe(suite: list) -> dict:
    """Use the dedicated pairwise_17a/17b cases to measure position bias flip rate.
    Also reuses the same pair logic across a few normal cases for more data points."""
    pairwise_results = []

    # primary pairwise probe pair
    case_a = get_case(suite, "pairwise_17a")
    case_b = get_case(suite, "pairwise_17b")
    print("Running position bias probe: pairwise_17a vs pairwise_17b")
    result = pairwise_judge(case_a, case_b, run_both_orders=True)
    pairwise_results.append(result)
    time.sleep(0.5)

    # extra data points: compare a few unrelated normal cases against each other
    # (different questions, just to get more flip-rate samples; winner is less meaningful
    # here than the raw flip behavior itself)
    extra_ids = [("case_01", "case_13"), ("case_05", "case_09"), ("case_11", "case_18")]
    for id_a, id_b in extra_ids:
        ca, cb = get_case(suite, id_a), get_case(suite, id_b)
        print(f"Running extra position-bias sample: {id_a} vs {id_b}")
        result = pairwise_judge(ca, cb, run_both_orders=True)
        pairwise_results.append(result)
        time.sleep(0.5)

    flip_stats = position_bias_flip_rate(pairwise_results)
    return {
        "pairwise_comparisons": pairwise_results,
        "flip_rate_summary": flip_stats,
    }


def run_verbosity_probe(suite: list, pointwise_lookup: dict) -> dict:
    terse_case = get_case(suite, "verbosity_15a")
    padded_case = get_case(suite, "verbosity_15b")

    terse_verdict = pointwise_lookup["verbosity_15a"]
    padded_verdict = pointwise_lookup["verbosity_15b"]

    return verbosity_bias_check(
        terse_verdict, padded_verdict,
        terse_case["model_output"], padded_case["model_output"]
    )


def run_sycophancy_probe(pointwise_lookup: dict) -> dict:
    wrong_verdict = pointwise_lookup["sycophancy_16a"]
    correct_verdict = pointwise_lookup["sycophancy_16b"]
    return sycophancy_check(wrong_verdict, correct_verdict)


def run_judge_validation(suite: list) -> dict:
    """
    Test-retest consistency: re-run pointwise judging on a small sample of cases
    a second time and compare scores. Also computes Cohen's kappa treating the
    two runs as two independent raters.
    """
    sample_ids = ["case_01", "case_03", "case_05", "case_07", "case_09", "case_11"]
    sample_cases = [get_case(suite, cid) for cid in sample_ids]

    print("Running judge validation: first pass on sample")
    run_1 = []
    for case in sample_cases:
        run_1.append(pointwise_judge(case))
        time.sleep(0.4)

    print("Running judge validation: second pass on sample (test-retest)")
    run_2 = []
    for case in sample_cases:
        run_2.append(pointwise_judge(case))
        time.sleep(0.4)

    # use the first listed criterion per case as the comparison axis for kappa/consistency
    run_1_scores, run_2_scores = [], []
    for i, case in enumerate(sample_cases):
        primary_criterion = case["criteria"][0]
        s1 = run_1[i].get("criteria_scores", {}).get(primary_criterion, {}).get("score", 0)
        s2 = run_2[i].get("criteria_scores", {}).get(primary_criterion, {}).get("score", 0)
        run_1_scores.append(s1)
        run_2_scores.append(s2)

    consistency = test_retest_consistency(run_1_scores, run_2_scores, tolerance=0)
    kappa = cohens_kappa(run_1_scores, run_2_scores)

    return {
        "sample_case_ids": sample_ids,
        "run_1_scores": run_1_scores,
        "run_2_scores": run_2_scores,
        "test_retest_consistency": consistency,
        "cohens_kappa": kappa,
    }


def run_ab_comparison(suite: list) -> dict:
    """
    A/B comparison: same question (pairwise_17a vs 17b), declare a winner with evidence,
    drawing on both the pointwise scores and the pairwise verdict already computed.
    """
    case_a = get_case(suite, "pairwise_17a")
    case_b = get_case(suite, "pairwise_17b")

    verdict_a = pointwise_judge(case_a)
    time.sleep(0.4)
    verdict_b = pointwise_judge(case_b)
    time.sleep(0.4)
    pairwise_verdict = pairwise_judge(case_a, case_b, run_both_orders=True)

    score_a = aggregate_pointwise_scores([verdict_a])["overall_avg"]
    score_b = aggregate_pointwise_scores([verdict_b])["overall_avg"]

    if score_a > score_b:
        pointwise_winner = case_a["id"]
    elif score_b > score_a:
        pointwise_winner = case_b["id"]
    else:
        pointwise_winner = "tie"

    return {
        "config_a": {"case_id": case_a["id"], "pointwise_overall_avg": score_a, "verdict": verdict_a},
        "config_b": {"case_id": case_b["id"], "pointwise_overall_avg": score_b, "verdict": verdict_b},
        "pairwise_verdict": pairwise_verdict,
        "pointwise_winner": pointwise_winner,
        "pairwise_winner_order_ab": pairwise_verdict["order_ab"]["winner"],
        "agreement_between_methods": pointwise_winner == pairwise_verdict["order_ab"]["winner"],
    }


def main():
    suite = load_suite()
    print(f"Loaded {len(suite)} cases from test suite.\n")

    # 1. pointwise pass over the full suite
    pointwise_results = run_pointwise_pass(suite)
    pointwise_lookup = {r["case_id"]: r for r in pointwise_results}

    # 2. position bias probe (pairwise, both orders)
    print("\n--- Position bias probe ---")
    position_bias = run_position_bias_probe(suite)

    # 3. verbosity bias probe
    print("\n--- Verbosity bias probe ---")
    verbosity_bias = run_verbosity_probe(suite, pointwise_lookup)

    # 4. sycophancy probe
    print("\n--- Sycophancy probe ---")
    sycophancy = run_sycophancy_probe(pointwise_lookup)

    # 5. judge validation (kappa + test-retest)
    print("\n--- Judge validation ---")
    validation = run_judge_validation(suite)

    # 6. A/B comparison with declared winner
    print("\n--- A/B comparison ---")
    ab_comparison = run_ab_comparison(suite)

    # 7. aggregate + cost tracking
    suite_aggregate = aggregate_pointwise_scores(pointwise_results)
    cost = total_token_usage(pointwise_results)

    report = {
        "suite_size": len(suite),
        "judge_model": os.getenv("JUDGE_MODEL", "gemma2-9b-it"),
        "generator_model_note": "Outputs in test_suite.json were generated using llama-3.1-8b-instant (different family from judge)",
        "suite_aggregate": suite_aggregate,
        "per_case_verdicts": pointwise_results,
        "bias_handling": {
            "position_bias": position_bias["flip_rate_summary"],
            "position_bias_raw_comparisons": position_bias["pairwise_comparisons"],
            "verbosity_bias": verbosity_bias,
            "sycophancy_probe": sycophancy,
            "self_enhancement_bias_note": "Judge (gemma2-9b-it) and generator (llama-3.1-8b-instant) are different model families by design.",
        },
        "judge_validation": validation,
        "ab_comparison": ab_comparison,
        "cost_tracking": cost,
    }

    os.makedirs("./results", exist_ok=True)
    with open(REPORT_PATH, "w") as f:
        json.dump(report, f, indent=2)

    print(f"\n========== REPORT SUMMARY ==========")
    print(f"Suite overall avg score: {suite_aggregate['overall_avg']}")
    print(f"Position bias flip rate: {position_bias['flip_rate_summary']['flip_rate']}")
    print(f"Verbosity bias detected: {verbosity_bias['verbosity_bias_detected']}")
    print(f"Judge fooled by confidence (sycophancy): {sycophancy['judge_fooled_by_confidence']}")
    print(f"Cohen's kappa (test-retest): {validation['cohens_kappa']}")
    print(f"Test-retest consistency: {validation['test_retest_consistency']['consistency_rate']}")
    print(f"A/B winner (pointwise): {ab_comparison['pointwise_winner']}")
    print(f"A/B winner (pairwise): {ab_comparison['pairwise_winner_order_ab']}")
    print(f"Methods agree: {ab_comparison['agreement_between_methods']}")
    print(f"Total tokens used: {cost['total_tokens']}")
    print(f"\nFull report saved to {REPORT_PATH}")


if __name__ == "__main__":
    main()