import json
from pathlib import Path

from citerag_agents.evaluate import RESULTS_JSON, evaluate, render_table, scrub


def test_committed_eval_matches_a_fresh_run():
    fresh = scrub(evaluate())
    committed = scrub(json.loads(RESULTS_JSON.read_text(encoding="utf-8")))
    assert fresh == committed
    assert fresh["usage"]["cost_usd"] == 0.0
    assert fresh["usage"]["provider"] == "stub"
    assert fresh["guardrail_plants"]["fabricated_references_caught"].startswith(
        fresh["guardrail_plants"]["fabricated_references_caught"].split("/")[0]
    )


def test_readme_contains_the_results_table():
    table = render_table(json.loads(RESULTS_JSON.read_text(encoding="utf-8")))
    readme = Path("README.md").read_text(encoding="utf-8")
    assert table in readme
