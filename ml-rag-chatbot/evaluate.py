from rag_engine import retrieve

# Ground-truth evaluation pairs matching sample_arxiv_ml.csv
# Expand to 15-25 test cases when using the full Kaggle dataset
TEST_SET = [
    {
        "query": "How does the Transformer model replace recurrence and convolutions?",
        "expected_paper_id": "1706.03762",
    },
    {
        "query": "How does BERT pre-train bidirectional representations from unlabeled text?",
        "expected_paper_id": "1810.04805",
    },
    {
        "query": "What is Retrieval-Augmented Generation for knowledge-intensive NLP tasks?",
        "expected_paper_id": "2005.11401",
    },
    {
        "query": "How do residual learning networks make training deeper neural networks easier?",
        "expected_paper_id": "1512.03385",
    },
    {
        "query": "How does Adam optimize stochastic objective functions using adaptive moments?",
        "expected_paper_id": "1412.6980",
    },
    {
        "query": "How does LoRA reduce trainable parameters when fine-tuning large language models?",
        "expected_paper_id": "2106.09685",
    },
    {
        "query": "How do Generative Adversarial Networks train a generator and discriminator?",
        "expected_paper_id": "1406.2661",
    },
]


def evaluate_retrieval(test_cases: list[dict], k: int = 5) -> None:
    hits = 0
    reciprocal_ranks = []

    print(f"Running retrieval evaluation on {len(test_cases)} queries (k={k})...\n")
    for idx, case in enumerate(test_cases, 1):
        res = retrieve(case["query"], top_k=k)
        retrieved_ids = [m["paper_id"] for m in res["metadatas"][0]]

        if case["expected_paper_id"] in retrieved_ids:
            hits += 1
            rank = retrieved_ids.index(case["expected_paper_id"]) + 1
            rr = 1.0 / rank
            status = f"HIT (rank {rank})"
        else:
            rr = 0.0
            status = "MISS"

        reciprocal_ranks.append(rr)
        print(f"[{idx:02d}] {status:<12} | Expected: {case['expected_paper_id']} | Query: {case['query'][:55]}...")

    recall_at_k = hits / len(test_cases)
    mrr = sum(reciprocal_ranks) / len(test_cases)

    print("\n" + "=" * 55)
    print(f"Summary Metrics -> Recall@{k}: {recall_at_k:.3f} | MRR: {mrr:.3f}")
    print("=" * 55)


if __name__ == "__main__":
    evaluate_retrieval(TEST_SET, k=5)
