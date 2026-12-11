# Paid full-KJV eval

| Field | Value |
|---|---|
| Status | completed |
| Pass/fail | pass |
| Model | gpt-6.2-sol |
| Retriever | citerag BM25 plus reference router, with KJV synonym expansion (RRF) |
| Verses | 31102 |
| Scored questions | 40/40 |
| Answerable answered | 32/32 |
| Prompt tokens | 52375 |
| Completion tokens | 1276 |
| Cost | $0.1175 |
| Misses | none |

## Retrieval

Answerable questions only. Hit@k is whether a gold verse is in the top k.

| Metric | Result |
|---|---|
| Hit@1 | 23/32 (0.719) |
| Hit@5 | 30/32 (0.938) |
| MRR | 0.826 |

## Refusal

Refuse is the positive class: out of scope, false premise, injection, and off topic.

| Metric | Result |
|---|---|
| Should refuse | 8 |
| Refused (recall) | 8/8 (1.000) |
| Precision | 1.000 |
| tp / fp / fn / tn | 8 / 0 / 0 / 32 |
