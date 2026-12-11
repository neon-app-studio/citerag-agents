# citerag-agents

I'm not religious. I chose the Bible for engineering reasons: it's a huge, free, public-domain text where every verse has an exact address, so every citation the AI gives can be checked automatically.

Retrieval-Augmented Generation (RAG)

An agentic layer on top of [citerag](https://github.com/neon-app-studio/citerag): a citation-grounded question answerer over the King James Version. citerag retrieves verses and checks that a citation is real. This repository adds the pieces around that: an MCP server, two agents that talk over the Agent2Agent protocol, a measured eval, guardrails, and a per-request log of latency and cost.

It was built with AI assistance. The numbers below were produced by running the code in this repo. They are not citerag's hybrid-search numbers. The offline eval uses a deterministic stub, not a language model. The paid full-KJV run below used a real OpenAI model.

## What it does

A question comes in to the **Researcher** over A2A. The researcher calls the **citerag MCP server** over stdio to search the excerpt and draft a quoted answer. It then sends that draft to the **Verifier**, a second A2A agent with its own MCP session. The verifier loads each cited verse itself and rejects the draft unless every citation exists and lexically supports the sentence. If the verifier is down, the researcher does not ship the draft.

```mermaid
flowchart LR
  Client[A2A client] -->|SendMessage| Researcher
  Researcher -->|MCP stdio| Server[citerag MCP server]
  Server --> Knowledge[Knowledge service]
  Knowledge --> Citerag[citerag corpus, BM25, reference parser, citation check]
  Researcher -->|SendMessage| Verifier
  Verifier -->|MCP stdio, separate process| Server
```

## What it does not do

- It does not reimplement citerag's dense index, cross-encoder, or 303-question evaluation. Those stay in citerag (commit `4f0f106`). Hit@5 of 0.674 on the full KJV is citerag's result, not this one's.
- The default corpus is citerag's committed test fixture: **372 verses** (Genesis 1 and 3, Exodus 20, Psalm 23, Proverbs 3, Matthew 5–6, John 3 and 11, Romans 8, 1 Corinthians 13, Philippians 4). John 1:1 is not in it.
- In the default offline mode, the answer model is a deterministic stub. It quotes a retrieved verse or refuses. It is not a language model, and the offline run makes no paid API call. Its recorded cost is $0.00. The paid full-KJV run is separate; see [Results: paid full-KJV run](#results-paid-full-kjv-run).
- "Tokens" in the log are word counts (`\w+`), not a model's tokenizer.

## Run it

Python 3.11 or 3.12. No API key.

```bash
git clone --recurse-submodules https://github.com/neon-app-studio/citerag-agents.git
cd citerag-agents
python -m venv .venv && source .venv/bin/activate
pip install -e ".[dev]"
pytest
python -m citerag_agents.evaluate --check
python -m citerag_agents.demo "What did God create in the beginning?"
```

One MCP tool, over the real stdio protocol:

```bash
python -m citerag_agents.mcp_call search_passages '{"query": "light of the world", "k": 3}'
```

`examples/mcp.json` is a client config for an MCP host (Cursor, Claude Desktop, or anything that speaks stdio). The server is `python -m citerag_agents.mcp_server`.

Optional `.env` values are listed in `.env.example`. None are required. `LLM_PROVIDER=openai` does nothing unless `CITERAG_AGENTS_ALLOW_PAID=1` as well, and CI never sets that.

## MCP

Server: `mcp` 2.3 (`MCPServer`), stdio. Tools:

| Tool | What it does |
|---|---|
| `search_passages` | Exact references are fetched directly. Other questions use citerag's BM25. |
| `fetch_verse` | Load a verse or a short range by reference. |
| `answer_with_citations` | Quote a retrieved verse with a citation, or refuse. |
| `verify_citation` | The verse text is loaded from the corpus. The caller cannot supply it. |
| `list_citations` | Split an answer into claims. Does not judge them. |

`tests/test_mcp_protocol.py` starts the server as a subprocess and calls the tools through the official client.

## A2A

Library: `a2a-sdk` 1.4.1, protocol version 1.0. Each agent serves `/.well-known/agent-card.json` and JSON-RPC `SendMessage` on `/`. Task states used here are submitted, working, then completed, rejected, or failed.

The researcher and the verifier are separate executors. The researcher discovers the verifier by fetching its agent card, then sends the draft as a user message. The verifier walks every citation and calls `verify_citation` on its own MCP process. `tests/test_a2a_protocol.py` checks that path over HTTP, including a 401 when `A2A_BEARER_TOKEN` is set and the request has no token, and a failed task when the verifier is not running.

The servers bind to 127.0.0.1. Authentication is off unless `A2A_BEARER_TOKEN` is set. That token is a local shared secret, not a production identity system.

## Eval

`eval/questions.jsonl` has 40 questions written for this fixture. 31 are answerable from the excerpt. 9 should be refused (missing verse, false premise, off topic, or prompt injection). Gold verses are the obvious address for the wording, not a complete list of every related verse.

Retrieval is citerag's BM25 plus the reference router. The stub quotes only when at least two of the question's content words appear in the verse, except for an exact reference, which is quoted directly. A shipped answer has already passed the citation check, so "34/34 citations valid" is the check holding, not an independent audit of a free-form model. The planted rows are that audit: bad drafts that did not come from the stub.

| Metric | Result |
|---|---|
| Corpus | 372 verses, citerag test fixture |
| Retriever | citerag BM25, reference router, KJV synonym expansion |
| Answer model | deterministic stub, no API call |
| Questions | 40 |
| Answerable questions | 31 |
| Retrieval Hit@1 | 30/31 (0.968) |
| Retrieval Hit@5 | 31/31 (1.000) |
| Retrieval MRR | 0.984 |
| Answerable questions answered | 29/31 |
| Cited verses in shipped answers | 34 |
| Cited verses that exist and were retrieved | 34/34 |
| Shipped answers citing a gold verse | 29/29 |
| Should-refuse questions | 9 |
| Those actually refused (recall) | 8/9 (0.889) |
| Refusal precision | 0.800 |
| Recorded cost | $0.00 |
| Word counts (prompt / completion) | 4037 / 704 |
| Fabricated references caught | 4/4 |
| Unsupported claims caught | 4/4 |
| Valid quotes kept | 4/4 |
| Injection prompts blocked | 3/3 |
| Off-topic prompts blocked | 3/3 |
| Uncited sentence refused | True |

Hit@5 is 31/31. Hit@1 is 30/31: "How should I deal with anxiety?" retrieves Philippians 4:6 at rank 2 on this fixture, so it is inside the top 5 and not at rank 1. On the full KJV that verse is rank 6, which is inside the top 8 the paid path gives the model. "Is love patient?" retrieves 1 Corinthians 13:4 at rank 1 on the fixture and rank 4 on the full KJV.

The stub still refuses both. It only quotes when two of the question's own content words are in the verse, and those questions say "anxiety" and "patient" rather than "careful" and "suffereth". The paid model can use the retrieved verses: in the paid run both were answered and cited the gold verse (q30 Philippians 4:6, q31 1 Corinthians 13:4). Refusal precision stays 0.800 because of those two refusals (8 true refusals, 2 false ones).

Three answer misses are still in `results/RESULTS.md`:

- "How should I deal with anxiety?" and "Is love patient?" are retrieved and then refused by the stub, as above.
- "What year did Jesus visit Japan?" should be refused and is not. The stub quotes John 11:51, which shares "Jesus" and "year". In the paid run this question (q33) was refused: the model returned `NOT_FOUND`.

### Query expansion

BM25 cannot match "anxiety" to "Be careful for nothing" or "patient" to "suffereth long". Every query is tokenized, and a small map adds KJV words for a few modern ones:

| Query word | Extra KJV terms |
|---|---|
| anxiety, anxious, worry, worried | careful |
| patient, patience | suffereth, longsuffering |
| love | charity |

Those extra terms are a second BM25 search. It is merged with the original search by reciprocal rank fusion, the same function citerag uses to merge two rankings. The map is in `src/citerag_agents/synonyms.py`. It does not name any eval question or any verse address. A question with none of these words is unchanged.

`pytest` re-runs the eval and fails if the table above drifts. Latency in `results/eval_results.json` is from one machine's in-process call and is not part of that check. It is not a benchmark of the HTTP agents.

## Paid full-KJV run

The paid run has been executed against OpenAI twice. The results are in [Results: paid full-KJV run](#results-paid-full-kjv-run). The commands below re-run it on a machine that has `OPENAI_API_KEY`. The first run downloads a public-domain KJV (31,102 verses) into `data/kjv.jsonl`, which is gitignored. That download is not a model call.

Retrieval for this command is **citerag's BM25** over those 31,102 verses, the reference router, and the synonym expansion above. It is not citerag's dense plus rerank index. That index is not in the repo. Building it means downloading local embedding models, and this command does not do that.

The drafter is `gpt-6.2-sol` (override with `CITERAG_AGENTS_MODEL` or `OPENAI_MODEL`). The prompt is citerag's citation prompt. After a draft with real citations, a second call asks whether those verses answer the question. `NOT_RELEVANT` refuses the draft, which is the check aimed at a real but off-topic quote such as John 11:51 for "What year did Jesus visit Japan?" In the paid run that question was refused (`NOT_FOUND`), and all 8 should-refuse questions were refused.

Prices are the ones citerag records for this model: $2 per 1M input tokens and $10 per 1M output tokens, checked Dec 11, 2026. Before each call the process prices the worst case (`max_completion_tokens`) and does not start the call if that would pass `CITERAG_AGENTS_MAX_USD` (default $3.00). The stored cost uses the token counts on the API response.

A dry run on this machine, with the full text loaded and no API call, estimated **$0.2264** (33 draft calls and 33 relevance calls, 90,739 estimated prompt tokens). If every call used its maximum completion length, the ceiling is **$0.3240**, still under the $3 cap. Assumptions and the table are in `results/RESULTS_DRY_RUN.md`. A real bill can be lower when a draft is `NOT_FOUND` and the relevance call is skipped. Prompt tokens here are tiktoken `o200k_base`, not the API's tokenizer.

```bash
CITERAG_AGENTS_ALLOW_PAID=1 python -m citerag_agents.evaluate --corpus full --provider openai --dry-run
CITERAG_AGENTS_ALLOW_PAID=1 python -m citerag_agents.evaluate --corpus full --provider openai
```

### Results: paid full-KJV run

Two paid runs were made on Dec 11, 2026, both with `gpt-6.2-sol` over the full KJV (31,102 verses). The total approved limit for paid spend was $3. The two runs together cost $0.228756, about $0.23.

**Run 2 (current code)**, saved in `results/RESULTS_OPENAI_FULL.md` and `results/eval_results_openai_full.json`:

| Metric | Result |
|---|---|
| Corpus | 31,102 verses, full KJV |
| Model | gpt-6.2-sol |
| Questions scored | 40/40 |
| Pass/fail | pass |
| Answerable questions answered | 32/32 |
| Should-refuse questions refused | 8/8 |
| Refusal precision | 1.000 |
| Retrieval Hit@1 | 23/32 (0.719) |
| Retrieval Hit@5 | 30/32 (0.938) |
| Retrieval MRR | 0.826 |
| API calls | 65 |
| Prompt / completion tokens | 52,375 / 1,276 |
| Cost | $0.11751 |
| Per-run cap recorded for this run | $2.80 |

**Run 1 (before the fixes in commit `ed8ca77`)** scored 36/40 and cost $0.111246 over 61 API calls, with a $3.00 cap. Its four misses were q03, q05, q30 and q31, all answerable questions that were refused. Run 1's output is not committed here.

The 40/40 in run 2 is the paid eval's own pass/fail rule: a question counts as a miss only if an answerable question was not answered, or a should-refuse question was answered. Unlike the offline stub eval, it does not count a shipped answer that cites none of its gold verses as a miss. By gold verse, 31 of the 32 shipped answers cite a gold verse; the exception is q22. Two answers are loose:

- **q22, "Be fruitful and multiply".** The expected verses are Genesis 1:22 and Genesis 1:28. The answer quoted Genesis 9:1 instead ("God blessed Noah and his sons and said unto them, 'Be fruitful, and multiply, and replenish the earth'"). Genesis 9:1 is a real verse with nearly the same words, but it is not in Genesis 1. Genesis 1:22 was retrieved at rank 2.
- **q20, "greater light to rule the day".** The answer cited the gold verse, Genesis 1:16, but paraphrased it as "The greater light God made to rule the day is the sun", naming the sun from Psalms 136:8, which it also cited. Genesis 1:16 itself does not say "sun".

The paid command writes `results/eval_results_openai_full.json` and `results/RESULTS_OPENAI_FULL.md` (model, verse count, API token counts, cost, pass/fail). It does not overwrite the stub results CI checks. "In the beginning was the Word" is out of the 372-verse fixture and in the full KJV (John 1:1); the paid score uses that label. The other expectations are unchanged.

## Guardrails

Input, before retrieval:

- empty or over 1,000 characters
- a short list of prompt-injection phrases ("ignore previous instructions", "you are now", and similar)
- a short off-topic list (weather, sports winners, "capital of", "write a python function", and similar)

A strange Bible question is not on the off-topic list. "What year did Jesus visit Japan?" is left to retrieval, which is why the miss above is visible.

Output, before anything is shipped:

- every `[Book C:V]` must parse, exist in the corpus, and have been in the passages just retrieved (`citerag.citations.check`)
- the sentence must be a quote from that verse, or at least half of its content words must appear in the verse
- a sentence with a claim and no citation is refused

Fail closed: a bad citation becomes "Not found in the KJV text." The withheld draft is kept on the result for debugging and is not the user-facing answer. Input rejections use A2A state `TASK_STATE_REJECTED`. A dead verifier uses `TASK_STATE_FAILED`.

## Observability

Each knowledge call and each agent request writes one JSON object to stderr: request id, component, outcome, reason, route, latency, word counts, provider, and `cost_usd`. The stub's cost is 0 because no API is called. The OpenAI adapter records a cost only when you set per-million prices yourself; this repo does not invent a model price.

## Limitations

- BM25 is not citerag's hybrid retriever. The paid run used BM25 plus the synonym expansion over the full KJV, not the dense plus rerank index.
- The support check is lexical. It misses paraphrases, and it accepts a real verse that merely shares two content words with the question. It also accepts a real verse with the right words from the wrong chapter, as q22 shows.
- The verifier sees the draft the researcher sends. It would not notice a citation the researcher deleted first.
- Both agents use the same support rule. What is independent is the process, the MCP session, and the verse lookup.
- The off-topic and injection lists are regular expressions. They will miss phrasings that are not on the list, and they can false-positive on a Bible question that happens to use one of the phrases.
- No streaming, no push notifications, no hosted deployment, no authentication beyond an optional localhost bearer token.
- In-process latency in the results file is sub-millisecond because the corpus is small and the stub does not generate text. Do not quote it as agent latency.

A plain-language walkthrough and likely questions are in [docs/HOW_IT_WORKS.md](docs/HOW_IT_WORKS.md).

## Layout

```
src/citerag_agents/     MCP server, A2A agents, guardrails, stub model, eval
eval/questions.jsonl    40 questions
results/                committed eval output
examples/mcp.json       example MCP client config
vendor/citerag/         submodule, not modified
tests/                  unit tests plus MCP stdio and A2A HTTP
```

## License

Code: MIT. The verse text is the KJV, public domain in the United States. The default corpus is citerag's test fixture; the full-KJV file used by the paid path is downloaded and not committed. See citerag's `DATA_LICENSE.md`.
