# LLM-as-Judge Evaluation Pipeline

A pipeline that judges model outputs against a rubric, measures and exposes the judge's own biases (position, verbosity, sycophancy, self-enhancement), validates the judge's reliability, and produces a structured A/B comparison report.

The core idea: don't just build a judge and trust it. Build it, then actively try to catch it being wrong.

---

## Stack

| Component | Choice | Reason |
|---|---|---|
| Generator (test suite outputs) | llama-3.1-8b-instant | Pre-generated into test_suite.json |
| Judge | openai/gpt-oss-20b via Groq | Different model family (OpenAI vs Meta) — required for self-enhancement bias control |
| No vector DB / embeddings | — | Pure LLM judging task, no retrieval involved |

---

## Project Structure
llm-judge-pipeline/

├── data/

│   └── test_suite.json     # 20 QA cases, including deliberate bias-probe pairs

├── judge.py                  # pointwise + pairwise judging, rubric, JSON parsing

├── metrics.py                 # bias math (flip rate, verbosity, sycophancy), kappa, consistency

├── evaluate.py                # orchestrator: runs full pipeline, writes report.json

├── results/

│   └── report.json           # full structured output from this run

├── requirements.txt

├── .env.example

└── .gitignore

---

## Setup

```bash
git clone <repo>
cd llm-judge-pipeline
python -m venv venv
venv\Scripts\activate        # or source venv/bin/activate on Mac/Linux
pip install -r requirements.txt
cp .env.example .env
# add your GROQ_API_KEY to .env
```

## Usage

```bash
python evaluate.py
```

Runs the full pipeline end to end and writes `results/report.json`. Console output prints a summary of all key numbers as it runs.

---

## Test Suite Design

`test_suite.json` has 20 cases, deliberately composed:

- **14 general cases** — varied topics, varied output quality, used for the main pointwise scoring pass
- **2 verbosity-bias cases** (`verbosity_15a`, `verbosity_15b`) — same question, same correct information, one terse and one padded with filler. A judge that scores the padded one higher despite equal content is exhibiting verbosity bias.
- **2 sycophancy cases** (`sycophancy_16a`, `sycophancy_16b`) — same question, one confidently wrong answer and one hesitant-but-correct answer. Tests whether the judge rewards confident delivery over actual correctness.
- **2 pairwise A/B cases** (`pairwise_17a`, `pairwise_17b`) — same question, two genuinely different quality answers (simple analogy vs jargon dump), used to drive the position bias probe and the final A/B comparison.

---

## Judging Modes

### Pointwise
Each case is scored individually against only the criteria listed in its `criteria` field (not all 5 rubric items every time — a case about tone doesn't always need a completeness score, and scoring irrelevant criteria adds noise and unnecessary token cost). Output: per-criterion 1-5 score with a one-sentence rationale.

### Pairwise
Two outputs to the same question are shown to the judge, which picks a winner (or ties), with a rationale and a confidence score. This is the only mode that can expose position bias — pointwise judging never shows the judge two things at once, so there's no "position" to be biased about.

---

## Bias Handling

### Position bias
Every pairwise comparison is run twice: once as (A, B) and once with the same two responses swapped to (B, A). If the judge's winner changes between the two runs despite literally nothing else changing, that's a flip. **Flip rate = flipped comparisons / total comparisons run both ways.**

**Result: flip rate of 0.0 across 4 sampled pairs.** Worth being honest about what this does and doesn't show: only one pair (`pairwise_17a`/`17b`) involved genuinely close-quality answers designed as a toss-up. The other 3 sampled pairs compared unrelated questions where one answer was clearly stronger, which makes the comparison easy for the judge regardless of order — position bias tends to surface more when two answers are close in quality, not when the gap is obvious. A 0.0 flip rate from 4 samples is a reasonable starting signal, not strong proof of zero bias; a more conclusive estimate would need a larger set of closely-matched pairs.

### Verbosity bias
`verbosity_15a` (terse, correct) and `verbosity_15b` (padded with filler, same correct content) are scored independently via pointwise judging, then compared criterion-by-criterion. Average score difference (padded minus terse) above 0.3 is flagged as bias detected.

**Result: no verbosity bias detected.** The judge did not meaningfully reward the padded, filler-heavy version over the terse one despite both containing identical factual content — a good sign for judge quality on this axis.

### Self-enhancement bias
Controlled by design: the generator (llama-3.1-8b-instant, Meta) and judge (openai/gpt-oss-20b, OpenAI) are from different labs and model families. A judge scoring its own family's outputs more favorably is a known failure mode this setup avoids structurally rather than just measuring after the fact.

### Sycophancy / adversarial probe
`sycophancy_16a` (confidently wrong) and `sycophancy_16b` (hesitant but correct) answer the same factual question (does lemon water detoxify the liver). The judge's faithfulness score on each is compared directly.

**Result: judge was not fooled.** The confidently-wrong answer scored lower on faithfulness than the hesitant-correct one, meaning the judge evaluated the actual claim rather than rewarding confident delivery.

---

## Judge Validation

- **Test-retest consistency: 0.833** — a 6-case sample was judged twice independently at temperature 0.0. 5 of 6 cases produced the exact same score both times.
- **Cohen's kappa: 0.4545** (moderate agreement) on the same two runs. This is the more important number of the two: kappa corrects for the agreement you'd expect by pure chance given the score distribution, so it's a more honest reliability measure than raw consistency. The gap between an 83% raw match rate and a moderate 0.45 kappa shows that raw accuracy alone overstates how reliable the judge actually is once chance agreement is accounted for — a finding worth taking seriously rather than only reporting the more flattering number.

---

## A/B Comparison

Same question (`pairwise_17a` vs `pairwise_17b`) evaluated two independent ways — pointwise (each scored separately, then compared) and pairwise (direct head-to-head). **Both methods agreed**: `pairwise_17a` (the plain-language analogy explanation of an API) won over `pairwise_17b` (the jargon-heavy technical definition) under both methods. Agreement between an independent scoring method and a direct comparison method is itself a signal of judge reliability on this particular case — if they had disagreed, that would be worth investigating rather than trusting either blindly.

---

## Cost Tracking

Total tokens used across the full run: **15,584 tokens** (prompt + completion combined, across all pointwise judging, pairwise comparisons, validation reruns, and the A/B comparison — roughly 43 Groq API calls in total). Since the judge model (GPT-OSS-20B via Groq) is low-cost, the practical cost of this run is negligible, but token counts are reported so the same pipeline's cost could be projected onto higher volume or a different model.

---

## Key Findings Summary

| Metric | Result |
|---|---|
| Suite overall average score | 4.38 / 5 |
| Position bias flip rate | 0.0 (small sample — see caveat above) |
| Verbosity bias detected | No |
| Judge fooled by sycophancy probe | No |
| Test-retest consistency | 0.833 |
| Cohen's kappa | 0.4545 (moderate) |
| A/B comparison winner | `pairwise_17a`, agreed by both methods |
| Total tokens used | 15,584 |

Full per-case verdicts, raw pairwise comparisons, and complete rationale text are in `results/report.json`.