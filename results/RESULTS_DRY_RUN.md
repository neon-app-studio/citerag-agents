# Paid full-KJV eval (dry run)

No API call was made. This is an estimate.

| Field | Value |
|---|---|
| Status | dry_run |
| Pass/fail | not_run |
| Model | gpt-6.2-sol |
| Retriever | citerag BM25 plus reference router, with KJV synonym expansion (RRF) |
| API calls made | 0 |
| Verses | 31102 |
| Draft calls | 33 |
| Relevance calls | 33 |
| Estimated prompt tokens | 90739 |
| Assumed completion tokens | 4488 |
| Estimated cost | $0.2264 |
| Ceiling if every call hits max tokens | $0.3240 |
| Cap | $3.00 |
| Under cap at the ceiling | True |

One draft call and one relevance call for every question that is not blocked and that retrieves at least one verse. Completion tokens are assumed (120 draft, 16 judge), not measured. The ceiling prices every call at its max_completion_tokens. A NOT_FOUND draft skips the judge, so a real bill can be lower. Input tokens are tiktoken o200k_base, not the API's tokenizer.

The paid run was made after this estimate. Its results are in `RESULTS_OPENAI_FULL.md`: the second run cost $0.11751 and scored 40/40. The "not_run" status above describes this dry run only.
