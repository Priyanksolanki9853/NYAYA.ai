"""
RAG Accuracy & Statistical Significance Evaluation Suite for NYAYA.ai.

Measures:
  1. Retrieval Accuracy: Hit@1, Hit@3 (Recall@3), Mean Reciprocal Rank (MRR)
  2. BNS Lookup Accuracy: Keyword/Section Hit@1 and Hit@3
  3. Statistical Validation:
     - 95% Wilson Score Confidence Interval on Hit@1 & Hit@3
     - One-Proportion Z-Test + Exact Binomial Test against target accuracy
     - Exact McNemar's Test (paired Baseline vs. Upgraded on the same queries)
     - Paired Permutation Test (10,000 resamples) on Constitution MRR
  4. Generation Accuracy (optional --eval-mode full):
     LLM-as-a-Judge scoring Faithfulness, Answer Relevance, and Fact Correctness.

Usage:
  python3 backend/evaluate_rag.py                 # Offline Hybrid (Exact + BM25F) benchmark
  python3 backend/evaluate_rag.py --eval-mode pinecone
  python3 backend/evaluate_rag.py --eval-mode full
"""

import argparse
import json
import math
import os
import random
from typing import Any, Dict, List, Optional, Tuple

from rag_utils import (
    BASE_DIR,
    ConstitutionKnowledgeBase,
    hybrid_retrieve,
    load_bns_data,
    retrieve_bns,
)

DATASET_PATH = BASE_DIR / "eval_dataset.json"
REPORT_PATH = BASE_DIR / "eval_report.json"


def _compute_rank(expected_id: str, retrieved_ids: List[str]) -> Optional[int]:
    target = expected_id.strip().lower()
    for idx, rid in enumerate(retrieved_ids, start=1):
        if rid.strip().lower() == target:
            return idx
    return None


def _legacy_bns_lookup(query: str, bns_data: List[Dict[str, Any]]) -> List[str]:
    """Reproduces the original topic-substring-only BNS lookup for comparison."""
    hits = []
    q = query.lower()
    for item in bns_data:
        if item.get("topic", "").lower() in q:
            hits.append(f"BNS {item['bns']}")
    return hits[:3]


def wilson_ci(successes: int, n: int, z: float = 1.96) -> Tuple[float, float]:
    """Compute 95% Wilson Score confidence interval (in %) for a binomial proportion."""
    if n == 0:
        return (0.0, 0.0)
    p = successes / n
    denom = 1.0 + (z ** 2) / n
    center = (p + (z ** 2) / (2.0 * n)) / denom
    half = (z * math.sqrt((p * (1.0 - p) + (z ** 2) / (4.0 * n)) / n)) / denom
    return (round(max(0.0, center - half) * 100.0, 2), round(min(1.0, center + half) * 100.0, 2))


def one_proportion_z_and_binomial_test(successes: int, n: int, p0: float = 0.85) -> Dict[str, Any]:
    """One-sided Z-test & Exact Binomial test for H0: p <= p0 vs H1: p > p0."""
    if n == 0:
        return {"target_pct": p0 * 100.0, "z_stat": 0.0, "z_p_value": 1.0, "exact_binomial_p_value": 1.0}
    p_hat = successes / n
    se = math.sqrt((p0 * (1.0 - p0)) / n)
    z_stat = (p_hat - p0) / se if se > 0 else 0.0
    z_p = 0.5 * math.erfc(z_stat / math.sqrt(2.0))
    exact_p = sum(math.comb(n, k) * (p0 ** k) * ((1.0 - p0) ** (n - k)) for k in range(successes, n + 1))
    return {
        "target_pct": round(p0 * 100.0, 2),
        "z_stat": round(z_stat, 4),
        "z_p_value": round(z_p, 6),
        "exact_binomial_p_value": round(min(1.0, exact_p), 6),
    }


def exact_mcnemar_test(base_outcomes: List[bool], up_outcomes: List[bool]) -> Dict[str, Any]:
    """Exact two-sided McNemar test on paired binary pass/fail outcomes."""
    both_pass = both_fail = b = c = 0
    for base_ok, up_ok in zip(base_outcomes, up_outcomes):
        if base_ok and up_ok:
            both_pass += 1
        elif not base_ok and not up_ok:
            both_fail += 1
        elif base_ok and not up_ok:
            b += 1
        else:
            c += 1

    m = b + c
    if m == 0:
        p_val = 1.0
    else:
        tail = sum(math.comb(m, i) * (0.5 ** m) for i in range(0, min(b, c) + 1))
        p_val = min(1.0, 2.0 * tail)

    return {
        "both_pass": both_pass,
        "both_fail": both_fail,
        "baseline_only_b": b,
        "upgraded_only_c": c,
        "two_sided_p_value": round(p_val, 6),
    }


def paired_permutation_test(base_vals: List[float], up_vals: List[float], n_resamples: int = 10000, seed: int = 42) -> Dict[str, Any]:
    """Exact-style paired sign-flip permutation test on paired continuous/ranked scores (e.g. MRR)."""
    if not base_vals or len(base_vals) != len(up_vals):
        return {"mean_diff": 0.0, "two_sided_p_value": 1.0}
    diffs = [u - b for b, u in zip(base_vals, up_vals)]
    obs_mean = sum(diffs) / len(diffs)
    rng = random.Random(seed)
    extreme = 0
    n = len(diffs)
    for _ in range(n_resamples):
        perm_sum = sum(d if rng.random() < 0.5 else -d for d in diffs)
        if abs(perm_sum / n) >= abs(obs_mean) - 1e-12:
            extreme += 1
    return {
        "mean_diff": round(obs_mean, 4),
        "resamples": n_resamples,
        "two_sided_p_value": round((extreme + 1) / (n_resamples + 1), 6),
    }


def _judge_answer(
    llm: Any,
    query: str,
    context: str,
    answer: str,
    expected_facts: List[str],
) -> Dict[str, Any]:
    prompt = f"""
You are a strict RAG Evaluation Judge. Score the AI answer on a 0.0 to 1.0 scale.

USER QUERY: {query}
RETRIEVED CONTEXT:
{context}

EXPECTED KEY FACTS: {json.dumps(expected_facts)}

AI ANSWER:
{answer}

Return ONLY valid JSON with:
{{
  "faithfulness": <float 0.0-1.0, is every claim supported by context or verified law?>,
  "relevance": <float 0.0-1.0, does the answer directly answer the query?>,
  "fact_correctness": <float 0.0-1.0, does the answer cover the expected key facts/citations?>,
  "reason": "<brief 1-sentence reason>"
}}
"""
    try:
        res = llm.invoke(prompt)
        content = res.content.strip()
        if "```json" in content:
            content = content.split("```json")[1].split("```")[0].strip()
        elif "```" in content:
            content = content.split("```")[1].split("```")[0].strip()
        return json.loads(content)
    except Exception as e:
        return {"faithfulness": 0.0, "relevance": 0.0, "fact_correctness": 0.0, "reason": str(e)}


def evaluate(eval_mode: str = "offline", top_k: int = 3, target_acc: float = 0.85) -> Dict[str, Any]:
    with DATASET_PATH.open("r", encoding="utf-8") as f:
        dataset = json.load(f)

    kb = ConstitutionKnowledgeBase()
    bns_data = load_bns_data()

    pinecone_index = None
    embeddings = None
    llm = None
    judge_llm = None

    if eval_mode in ("pinecone", "full"):
        from dotenv import load_dotenv
        from pinecone import Pinecone
        from langchain_huggingface import HuggingFaceEmbeddings

        load_dotenv(BASE_DIR / ".env")
        pc_key = os.getenv("PINECONE_API_KEY")
        if not pc_key:
            raise RuntimeError("PINECONE_API_KEY missing in .env for pinecone/full evaluation.")
        pc = Pinecone(api_key=pc_key)
        pinecone_index = pc.Index("samvidhan-index")
        embeddings = HuggingFaceEmbeddings(model_name="sentence-transformers/all-mpnet-base-v2")

    if eval_mode == "full":
        from langchain_groq import ChatGroq

        groq_key = os.getenv("GROQ_API_KEY")
        if not groq_key:
            raise RuntimeError("GROQ_API_KEY missing in .env for full evaluation.")
        llm = ChatGroq(temperature=0.1, model_name="llama-3.3-70b-versatile", groq_api_key=groq_key)
        judge_llm = ChatGroq(temperature=0.0, model_name="llama-3.3-70b-versatile", groq_api_key=groq_key)

    const_cases = [c for c in dataset if c["mode"] == "constitution"]
    bns_cases = [c for c in dataset if c["mode"] == "bns"]

    bm25_hit1 = bm25_hit3 = 0
    bm25_mrr_vals: List[float] = []
    hybrid_hit1 = hybrid_hit3 = 0
    hybrid_mrr_vals: List[float] = []

    bns_legacy_hit1 = 0
    bns_upgraded_hit1 = 0
    bns_upgraded_hit3 = 0

    base_hit1_outcomes: List[bool] = []
    up_hit1_outcomes: List[bool] = []
    base_hit3_outcomes: List[bool] = []
    up_hit3_outcomes: List[bool] = []

    gen_scores: List[Dict[str, float]] = []
    details: List[Dict[str, Any]] = []

    for case in const_cases:
        q = case["query"]
        expected = case["expected_id"]

        # Baseline unweighted BM25-only (no title boost, no exact citation boost)
        bm25_ids = [d["id"] for d, _ in kb.bm25_search(q, top_k=top_k, title_weight=0.0)]
        bm25_rank = _compute_rank(expected, bm25_ids)
        base_1 = bm25_rank == 1
        base_3 = bm25_rank is not None and bm25_rank <= top_k
        if base_1:
            bm25_hit1 += 1
        if base_3:
            bm25_hit3 += 1
        bm25_mrr_vals.append(1.0 / bm25_rank if bm25_rank and bm25_rank <= top_k else 0.0)

        # Upgraded Hybrid
        hyb_docs = hybrid_retrieve(
            query=q,
            kb=kb,
            pinecone_index=pinecone_index,
            embeddings=embeddings,
            top_k=top_k,
        )
        hyb_ids = [d["id"] for d in hyb_docs]
        hyb_rank = _compute_rank(expected, hyb_ids)
        up_1 = hyb_rank == 1
        up_3 = hyb_rank is not None and hyb_rank <= top_k
        if up_1:
            hybrid_hit1 += 1
        if up_3:
            hybrid_hit3 += 1
        hybrid_mrr_vals.append(1.0 / hyb_rank if hyb_rank and hyb_rank <= top_k else 0.0)

        base_hit1_outcomes.append(base_1)
        up_hit1_outcomes.append(up_1)
        base_hit3_outcomes.append(base_3)
        up_hit3_outcomes.append(up_3)

        case_report: Dict[str, Any] = {
            "id": case["id"],
            "mode": "constitution",
            "query": q,
            "expected": expected,
            "bm25_only_top3": bm25_ids,
            "hybrid_top3": hyb_ids,
            "hybrid_rank": hyb_rank,
        }

        if eval_mode == "full" and llm is not None and judge_llm is not None:
            ctx = "\n\n".join(d["text"] for d in hyb_docs)
            gen_prompt = (
                f"You are Samvidhan AI, an Indian Legal Advisor.\n"
                f"QUERY: {q}\nCONTEXT:\n{ctx}\n"
                f"INSTRUCTIONS: Base your answer on CONTEXT and cite Article numbers."
            )
            answer = llm.invoke(gen_prompt).content
            scores = _judge_answer(judge_llm, q, ctx, answer, case.get("expected_facts", []))
            gen_scores.append(scores)
            case_report["generation_scores"] = scores

        details.append(case_report)

    for case in bns_cases:
        q = case["query"]
        expected = case["expected_id"]

        legacy_ids = _legacy_bns_lookup(q, bns_data)
        legacy_rank = _compute_rank(expected, legacy_ids)
        base_1 = legacy_rank == 1
        base_3 = legacy_rank is not None and legacy_rank <= top_k
        if base_1:
            bns_legacy_hit1 += 1

        upgraded_hits = retrieve_bns(q, bns_data, top_k=top_k)
        upgraded_ids = [f"BNS {item['bns']}" for item in upgraded_hits]
        up_rank = _compute_rank(expected, upgraded_ids)
        up_1 = up_rank == 1
        up_3 = up_rank is not None and up_rank <= top_k
        if up_1:
            bns_upgraded_hit1 += 1
        if up_3:
            bns_upgraded_hit3 += 1

        base_hit1_outcomes.append(base_1)
        up_hit1_outcomes.append(up_1)
        base_hit3_outcomes.append(base_3)
        up_hit3_outcomes.append(up_3)

        details.append({
            "id": case["id"],
            "mode": "bns",
            "query": q,
            "expected": expected,
            "legacy_topic_only": legacy_ids,
            "upgraded_bns_top3": upgraded_ids,
            "rank": up_rank,
        })

    n_const = max(1, len(const_cases))
    n_bns = max(1, len(bns_cases))
    total_cases = len(const_cases) + len(bns_cases)

    total_hit1 = hybrid_hit1 + bns_upgraded_hit1
    total_hit3 = hybrid_hit3 + bns_upgraded_hit3
    overall_hit1 = round((total_hit1 / max(1, total_cases)) * 100, 2)
    overall_hit3 = round((total_hit3 / max(1, total_cases)) * 100, 2)

    ci_hit1 = wilson_ci(total_hit1, total_cases)
    ci_hit3 = wilson_ci(total_hit3, total_cases)

    summary: Dict[str, Any] = {
        "eval_mode": eval_mode,
        "total_queries": total_cases,
        "constitution": {
            "count": len(const_cases),
            "baseline_bm25_hit_at_1_pct": round((bm25_hit1 / n_const) * 100, 2),
            "baseline_bm25_hit_at_3_pct": round((bm25_hit3 / n_const) * 100, 2),
            "baseline_bm25_mrr": round(sum(bm25_mrr_vals) / n_const, 4),
            "hybrid_hit_at_1_pct": round((hybrid_hit1 / n_const) * 100, 2),
            "hybrid_hit_at_3_pct": round((hybrid_hit3 / n_const) * 100, 2),
            "hybrid_mrr": round(sum(hybrid_mrr_vals) / n_const, 4),
        },
        "bns": {
            "count": len(bns_cases),
            "legacy_topic_only_hit_at_1_pct": round((bns_legacy_hit1 / n_bns) * 100, 2),
            "upgraded_hit_at_1_pct": round((bns_upgraded_hit1 / n_bns) * 100, 2),
            "upgraded_hit_at_3_pct": round((bns_upgraded_hit3 / n_bns) * 100, 2),
        },
        "overall_retrieval_hit_at_1_pct": overall_hit1,
        "overall_retrieval_hit_at_3_pct": overall_hit3,
        "statistics": {
            "wilson_95_ci_hit_at_1_pct": list(ci_hit1),
            "wilson_95_ci_hit_at_3_pct": list(ci_hit3),
            "one_proportion_test_hit_at_3": one_proportion_z_and_binomial_test(total_hit3, total_cases, p0=target_acc),
            "mcnemar_paired_hit_at_1": exact_mcnemar_test(base_hit1_outcomes, up_hit1_outcomes),
            "mcnemar_paired_hit_at_3": exact_mcnemar_test(base_hit3_outcomes, up_hit3_outcomes),
            "permutation_test_constitution_mrr": paired_permutation_test(bm25_mrr_vals, hybrid_mrr_vals),
        },
    }

    if gen_scores:
        n_gen = len(gen_scores)
        summary["generation_llm_judge"] = {
            "faithfulness_pct": round((sum(s.get("faithfulness", 0.0) for s in gen_scores) / n_gen) * 100, 2),
            "relevance_pct": round((sum(s.get("relevance", 0.0) for s in gen_scores) / n_gen) * 100, 2),
            "fact_correctness_pct": round((sum(s.get("fact_correctness", 0.0) for s in gen_scores) / n_gen) * 100, 2),
        }

    report = {"summary": summary, "details": details}
    with REPORT_PATH.open("w", encoding="utf-8") as f:
        json.dump(report, f, indent=2)

    return report


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate NYAYA.ai RAG Retrieval & Generation Accuracy")
    parser.add_argument(
        "--eval-mode",
        choices=["offline", "pinecone", "full"],
        default="offline",
        help="offline=local Hybrid (Exact+BM25F), pinecone=Dense+Hybrid, full=Hybrid+Groq LLM Judge",
    )
    parser.add_argument("--top-k", type=int, default=3)
    parser.add_argument("--target-acc", type=float, default=0.85, help="Null benchmark proportion p0 for Z/binomial test")
    args = parser.parse_args()

    report = evaluate(eval_mode=args.eval_mode, top_k=args.top_k, target_acc=args.target_acc)
    s = report["summary"]
    st = s["statistics"]
    zp = st["one_proportion_test_hit_at_3"]
    mc1 = st["mcnemar_paired_hit_at_1"]
    mc3 = st["mcnemar_paired_hit_at_3"]
    perm = st["permutation_test_constitution_mrr"]

    print("\n=== NYAYA.ai RAG Evaluation Summary ===")
    print(f"Eval Mode       : {s['eval_mode']}")
    print(f"Total Queries   : {s['total_queries']}")
    print("\n[Constitution Retrieval]")
    print(f"  Baseline (BM25 only) Hit@1 / Hit@3 : {s['constitution']['baseline_bm25_hit_at_1_pct']}% / {s['constitution']['baseline_bm25_hit_at_3_pct']}% (MRR {s['constitution']['baseline_bm25_mrr']})")
    print(f"  Upgraded Hybrid      Hit@1 / Hit@3 : {s['constitution']['hybrid_hit_at_1_pct']}% / {s['constitution']['hybrid_hit_at_3_pct']}% (MRR {s['constitution']['hybrid_mrr']})")
    print("\n[BNS Mapping Retrieval]")
    print(f"  Legacy (topic only)  Hit@1         : {s['bns']['legacy_topic_only_hit_at_1_pct']}%")
    print(f"  Upgraded (keywords)  Hit@1 / Hit@3 : {s['bns']['upgraded_hit_at_1_pct']}% / {s['bns']['upgraded_hit_at_3_pct']}%")
    print(f"\nOverall Retrieval Accuracy:")
    print(f"  Hit@1 : {s['overall_retrieval_hit_at_1_pct']}% (95% Wilson CI: {st['wilson_95_ci_hit_at_1_pct'][0]}% - {st['wilson_95_ci_hit_at_1_pct'][1]}%)")
    print(f"  Hit@3 : {s['overall_retrieval_hit_at_3_pct']}% (95% Wilson CI: {st['wilson_95_ci_hit_at_3_pct'][0]}% - {st['wilson_95_ci_hit_at_3_pct'][1]}%)")
    print("\n[Statistical Significance Tests]")
    print(f"  One-Proportion Z-Test (H0 <= {zp['target_pct']}%) : Z={zp['z_stat']}, Z p={zp['z_p_value']} | Exact Binomial p={zp['exact_binomial_p_value']}")
    print(f"  McNemar Exact Test (Hit@1 paired)    : b={mc1['baseline_only_b']}, c={mc1['upgraded_only_c']}, two-sided p={mc1['two_sided_p_value']}")
    print(f"  McNemar Exact Test (Hit@3 paired)    : b={mc3['baseline_only_b']}, c={mc3['upgraded_only_c']}, two-sided p={mc3['two_sided_p_value']}")
    print(f"  Paired Permutation Test (Const MRR)  : delta=+{perm['mean_diff']}, two-sided p={perm['two_sided_p_value']}")

    if "generation_llm_judge" in s:
        g = s["generation_llm_judge"]
        print("\n[Groq LLM-as-a-Judge]")
        print(f"  Faithfulness     : {g['faithfulness_pct']}%")
        print(f"  Relevance        : {g['relevance_pct']}%")
        print(f"  Fact Correctness : {g['fact_correctness_pct']}%")
    print(f"\nFull report saved to: {REPORT_PATH}")


if __name__ == "__main__":
    main()
