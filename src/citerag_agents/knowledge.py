"""Verse lookup over citerag's corpus, BM25 index, reference parser and citation checker.

This is not citerag's dense + rerank retriever. Search is citerag's BM25
(`citerag.index.BM25`) plus the same reference router idea as citerag's pipeline:
a question that names John 3:16 fetches that verse directly.
"""

from __future__ import annotations

from dataclasses import dataclass

from citerag.chunking import verse_chunks
from citerag.corpus import load_jsonl
from citerag.index import BM25
from citerag.refs import RefParser
from citerag.retrieve import rrf

from . import guardrails
from .config import NOT_FOUND_TEXT, SEARCH_K_MAX, corpus_path
from .llm import NOT_FOUND, Completion, build_model_messages, load_llm
from .observe import Timer, log_event, new_request_id
from .synonyms import expansion_terms
from .textutil import word_count


def build_prompt(question: str, passages: list[dict], mode: str) -> list[dict]:
    body = "\n".join(f"[{passage['label']}] {passage['text']}" for passage in passages)
    user = f"Mode: {mode}\nPassages:\n{body}\n\nQuestion: {question}"
    system = (
        "Quote only the passages below. End each quoted sentence with its "
        "[Book C:V] citation. If they do not answer the question, reply NOT_FOUND."
    )
    return [{"role": "system", "content": system}, {"role": "user", "content": user}]


@dataclass
class _Hit:
    uid: str
    label: str
    text: str
    text_index: str
    score: float
    origin: str  # reference | bm25

    def public(self) -> dict:
        return {
            "uid": self.uid,
            "label": self.label,
            "text": self.text,
            "score": round(self.score, 4),
            "origin": self.origin,
        }


class Knowledge:
    def __init__(self, corpus, chunks, bm25: BM25, llm=None) -> None:
        self.corpus = corpus
        self.chunks = chunks
        self.bm25 = bm25
        self.parser = RefParser(corpus.books)
        self.llm = llm if llm is not None else load_llm()
        self._by_cid = {chunk.cid: chunk for chunk in chunks}

    @classmethod
    def load(cls, path=None, llm=None) -> Knowledge:
        source = path or corpus_path()
        if not source.is_file():
            raise RuntimeError(f"Corpus file not found: {source}")
        corpus = load_jsonl(source, "KJV")
        chunks = verse_chunks(corpus)
        return cls(corpus, chunks, BM25(chunks), llm)

    def _bm25_ranked(self, query: str) -> list[tuple[str, float]]:
        pool = sorted(self.bm25.top(query, len(self.chunks)), key=lambda item: (-item[1], item[0]))
        ranked = []
        for cid, score in pool:
            ranked.append((self._by_cid[cid].uids[0], score))
        return ranked

    def search(self, query: str, k: int = 5) -> dict:
        """Reference hits first, then BM25. k is the maximum number of passages."""
        if k < 1 or k > SEARCH_K_MAX:
            return {"ok": False, "reason": "invalid_k", "route": "none", "passages": [], "missing": []}
        refs = [ref for ref in self.parser.find(query) if ref.v_start is not None]
        hits: list[_Hit] = []
        seen: set[str] = set()
        missing: list[str] = []
        route = "bm25"
        if refs:
            route = "reference"
            for ref in refs:
                for uid in ref.uids():
                    unit = self.corpus.by_uid.get(uid)
                    if unit is None:
                        missing.append(ref.label(self.corpus.books))
                    elif uid not in seen:
                        seen.add(uid)
                        hits.append(_Hit(uid, unit.label, unit.text, unit.text_index, 100.0, "reference"))
            if not hits:
                return {
                    "ok": True,
                    "reason": "reference_not_in_text",
                    "route": "reference_missing",
                    "passages": [],
                    "missing": list(dict.fromkeys(missing)),
                }
        # All positive BM25 rows, then (-score, chunk id). citerag's BM25.top uses
        # argpartition, whose tie order is not stable across machines.
        # Synonym terms are a second ranking, fused with reciprocal rank fusion,
        # so they can surface a paraphrase without replacing a direct match.
        extra = expansion_terms(query)
        base = self._bm25_ranked(query)
        if extra:
            expanded = self._bm25_ranked(" ".join(extra))
            ranked = rrf([[uid for uid, _ in base], [uid for uid, _ in expanded]])
        else:
            ranked = base
        for uid, score in ranked:
            if uid in seen:
                continue
            unit = self.corpus.by_uid[uid]
            seen.add(uid)
            hits.append(_Hit(uid, unit.label, unit.text, unit.text_index, score, "bm25"))
            if len(hits) >= k:
                break
        if not hits:
            route = "none"
        return {
            "ok": True,
            "reason": "ok",
            "route": route if any(hit.origin == "reference" for hit in hits) else route,
            "passages": [hit.public() for hit in hits[:k]],
            "missing": [],
        }

    def fetch(self, reference: str) -> dict:
        ref = self.parser.parse(reference.strip())
        if ref is None or ref.v_start is None:
            # A uid such as "JHN 3:16" parses. A bare book name does not, on purpose.
            return {"ok": False, "reason": "unparsed", "reference": reference, "verses": [], "missing": []}
        verses = []
        missing = []
        for uid in ref.uids():
            unit = self.corpus.by_uid.get(uid)
            if unit is None:
                missing.append(uid)
            else:
                verses.append({"uid": unit.uid, "label": unit.label, "text": unit.text})
        return {
            "ok": bool(verses) and not missing,
            "reason": "ok" if verses and not missing else "not_in_corpus",
            "reference": reference,
            "verses": verses,
            "missing": missing,
        }

    def list_citations(self, answer: str) -> dict:
        listed = guardrails.list_citations(answer, self.parser)
        citations = []
        for item in listed["citations"]:
            unit = self.corpus.by_uid.get(item["uid"])
            label = unit.label if unit else item["uid"]
            citations.append({**item, "reference": label, "label": label})
        return {**listed, "citations": citations}

    def verify_citation(self, reference: str, claim: str) -> dict:
        fetched = self.fetch(reference)
        if not fetched["verses"]:
            return {
                "ok": False,
                "exists": False,
                "supports": False,
                "reference": reference,
                "reason": fetched["reason"],
                "verses": [],
                "support": [],
            }
        support = []
        for verse in fetched["verses"]:
            verdict = guardrails.supports_claim(claim, self.corpus.by_uid[verse["uid"]].text_index)
            support.append({"uid": verse["uid"], "label": verse["label"], **verdict})
        ok = all(item["supports"] for item in support)
        return {
            "ok": ok,
            "exists": True,
            "supports": ok,
            "reference": reference,
            "reason": "supported" if ok else "unsupported",
            "verses": fetched["verses"],
            "support": support,
        }

    def expand(self, passages: list[dict], neighbors: int = 2) -> list[dict]:
        """Each hit plus nearby verses in the same chapter. Order follows the hits."""
        seen: set[str] = set()
        out: list[dict] = []
        for passage in passages:
            unit = self.corpus.by_uid.get(passage["uid"])
            if unit is None:
                continue
            chapter = self.corpus.chapters[(unit.book, unit.chapter)]
            for neighbor in chapter:
                if neighbor.verse < unit.verse - neighbors or neighbor.verse > unit.verse + neighbors:
                    continue
                if neighbor.uid in seen:
                    continue
                seen.add(neighbor.uid)
                out.append(
                    {
                        "uid": neighbor.uid,
                        "label": neighbor.label,
                        "text": neighbor.text,
                        "score": passage["score"],
                        "origin": passage["origin"],
                    }
                )
        return out

    def judge_relevance(self, question: str, answer: str) -> dict:
        """LLM check used by the verifier. The stub skips it. Verse text comes from the corpus."""
        if getattr(self.llm, "provider", "stub") != "openai":
            return {
                "ok": True,
                "relevant": True,
                "reason": "skipped",
                "usage": {
                    "prompt_tokens": 0,
                    "completion_tokens": 0,
                    "token_method": "none",
                    "provider": "stub",
                    "model": "stub-quote-v1",
                    "cost_usd": 0.0,
                },
            }
        verses = []
        for item in self.list_citations(answer)["citations"]:
            unit = self.corpus.by_uid.get(item["uid"])
            if unit is not None:
                verses.append({"uid": unit.uid, "label": unit.label, "text": unit.text})
        if not verses:
            return {"ok": False, "relevant": False, "reason": "no_citation", "usage": None}
        relevant, completion = self.llm.judge(question, answer, verses)
        return {
            "ok": relevant,
            "relevant": relevant,
            "reason": "relevant" if relevant else "not_relevant",
            "usage": completion.as_dict(),
        }

    def verify_answer(self, answer: str, context_uids: list[str] | None = None) -> dict:
        """Check every citation against the corpus. context_uids limits 'was it retrieved?'."""
        listed = self.list_citations(answer)
        if context_uids is None:
            context_uids = list(self.corpus.by_uid)
        report = guardrails.citation_report(answer, self.parser, self.corpus.by_uid, context_uids)
        checks = []
        for item in listed["citations"]:
            verdict = self.verify_citation(item["reference"], item["claim"])
            checks.append(
                {
                    "reference": item["reference"],
                    "uid": item["uid"],
                    "claim": item["claim"],
                    "exists": verdict["exists"],
                    "supports": verdict["supports"],
                    "reason": verdict["reason"],
                    "overlap": (verdict["support"][0]["overlap"] if verdict["support"] else 0.0),
                }
            )
        self._support_across_cited_verses(checks)
        problems = []
        if listed["unparsed"]:
            problems.append("unparsed_citation")
        if listed["uncited_sentences"]:
            problems.append("uncited_sentence")
        if report["not_in_corpus"] or any(not item["exists"] for item in checks):
            problems.append("not_in_corpus")
        if context_uids is not None and report["not_retrieved"]:
            # When the caller passes the retrieved set, a real but unretrieved verse fails.
            problems.append("not_retrieved")
        if any(item["exists"] and not item["supports"] for item in checks):
            problems.append("unsupported")
        if not checks and not listed["uncited_sentences"]:
            problems.append("no_citation")
        ok = not problems
        return {
            "ok": ok,
            "reason": "verified" if ok else problems[0],
            "problems": problems,
            "checks": checks,
            "uncited_sentences": listed["uncited_sentences"],
            "unparsed": listed["unparsed"],
            "citation_report": report,
        }

    def _support_across_cited_verses(self, checks: list[dict]) -> None:
        """A quote that spans two cited verses can fail a per-verse overlap check.

        If the claim is supported by the cited verses joined together, keep the
        citations. A claim that matches none of them still fails.
        """
        groups: dict[str, list[dict]] = {}
        for check in checks:
            groups.setdefault(check["claim"], []).append(check)
        for claim, group in groups.items():
            if not claim or all(check["supports"] for check in group):
                continue
            texts = []
            for check in group:
                unit = self.corpus.by_uid.get(check["uid"])
                if unit is not None:
                    texts.append(unit.text_index)
            combined = guardrails.supports_claim(claim, " ".join(texts))
            if not combined["supports"]:
                continue
            for check in group:
                if check["exists"]:
                    check["supports"] = True
                    check["reason"] = "supported"
                    check["overlap"] = combined["overlap"]

    def answer(self, question: str) -> dict:
        timer = Timer()
        request_id = new_request_id()
        screened = guardrails.screen_input(question)
        if screened is not None:
            return self._finish(request_id, question, screened["outcome"], screened["reason"], screened["answer"], timer, None, "blocked", [])

        paid = getattr(self.llm, "provider", "stub") == "openai"
        found = self.search(question, k=8 if paid else 5)
        passages = found["passages"]
        if found["route"] == "reference_missing":
            labels = ", ".join(found["missing"])
            return self._finish(
                request_id, question, "refused", "reference_not_in_text",
                f"{labels} is not in the KJV text.", timer, None, found["route"], passages,
            )
        if not passages:
            return self._finish(
                request_id, question, "refused", "not_found", NOT_FOUND_TEXT, timer, None, found["route"], passages,
            )

        if paid:
            shown = self.expand(passages)
            messages = build_model_messages(question, shown)
        else:
            mode = "quote" if found["route"] == "reference" else "grounded"
            # In quote mode, only the directly addressed verses are given to the stub,
            # so a named reference is not replaced by a keyword neighbour.
            shown = [passage for passage in passages if passage["origin"] == "reference"] or passages
            messages = build_prompt(question, shown, mode)
        completion: Completion = self.llm.complete(messages)
        if completion.text.strip().upper().startswith(NOT_FOUND):
            return self._finish(
                request_id, question, "refused", "not_found", NOT_FOUND_TEXT, timer, completion, found["route"], shown,
            )

        context_uids = [passage["uid"] for passage in shown]
        review = self.verify_answer(completion.text, context_uids)
        structural = [problem for problem in review["problems"] if problem != "unsupported"]
        # The stub has no other support check, so a weak lexical overlap refuses.
        # A paid draft is refused here only when a citation is missing or was not
        # retrieved. Relevance is a separate verifier call, so a real but off-topic
        # quote can still be rejected after this returns.
        if structural or (not paid and not review["ok"]):
            reason = structural[0] if structural else review["reason"]
            return self._finish(
                request_id, question, "refused", reason, NOT_FOUND_TEXT, timer, completion,
                found["route"], shown, review=review, withheld=completion.text,
            )
        return self._finish(
            request_id, question, "answered", "answered", completion.text, timer, completion,
            found["route"], shown, review=review,
        )

    def _finish(
        self, request_id, question, outcome, reason, answer, timer, completion, route, passages,
        review=None, withheld=None,
    ) -> dict:
        if completion is None:
            completion_view = {
                "prompt_tokens": word_count(question),
                "completion_tokens": word_count(answer),
                "token_method": "word_count",
                "provider": getattr(self.llm, "provider", "stub"),
                "model": getattr(self.llm, "model", "stub-quote-v1"),
                "cost_usd": 0.0 if getattr(self.llm, "provider", "stub") == "stub" else None,
            }
        else:
            completion_view = completion.as_dict()
        latency_ms = timer.ms()
        if withheld is not None:
            draft = withheld
        elif completion is not None:
            draft = completion.text
        else:
            draft = ""
        result = {
            "ok": outcome == "answered",
            "request_id": request_id,
            "question": question,
            "outcome": outcome,
            "reason": reason,
            "answer": answer,
            "draft": draft,
            "route": route,
            "passages": passages,
            "review": review,
            "withheld": withheld,
            "usage": completion_view,
            "latency_ms": latency_ms,
        }
        log_event(
            "knowledge",
            request_id=request_id,
            component="knowledge",
            outcome=outcome,
            reason=reason,
            route=route,
            latency_ms=latency_ms,
            prompt_tokens=completion_view["prompt_tokens"],
            completion_tokens=completion_view["completion_tokens"],
            token_method=completion_view["token_method"],
            cost_usd=completion_view["cost_usd"],
            provider=completion_view["provider"],
            model=completion_view["model"],
        )
        return result


_SERVICE: Knowledge | None = None


def get_service() -> Knowledge:
    global _SERVICE
    if _SERVICE is None:
        _SERVICE = Knowledge.load()
    return _SERVICE


def reset_service() -> None:
    global _SERVICE
    _SERVICE = None
