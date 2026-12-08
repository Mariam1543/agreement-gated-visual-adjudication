"""Offline tests of the verify-then-vote Adjudicator (no GPU, no server)."""
import math
import sys
import types

from conftest import PKG_ROOT

sys.path.insert(0, str(PKG_ROOT / "scripts"))
import report_verify_vote as R  # noqa: E402
import verify_then_vote as V  # noqa: E402


def rec(preds, scores, analyses=None, located="[3, 5, 9]"):
    r = {"pgnav_all_located_pages": located}
    for i, (p, s) in enumerate(zip(preds, scores), 1):
        r[f"doclens_cand{i}_prediction"] = p
        r[f"doclens_cand{i}_score"] = s
        r[f"doclens_cand{i}_analysis"] = (analyses or [""] * len(preds))[i - 1]
    return r


def test_groups_majority_first_and_shares():
    gs = V.groups_of(V.candidates(rec(["B", "A", "a.", "A", "Error"], [0, 1, 1, 1, 0])))
    assert [g["norm"] for g in gs] == ["a", "b"]
    assert gs[0]["votes"] == 3 and math.isclose(gs[0]["share"], 0.75)


def test_cited_pages_ranked_and_restricted_to_located():
    an = ["On page 9 and page 5 ...", "page 9 shows", "pages 5, 9 and 42", "image 3"]
    r = rec(["x", "y", "x", "y"], [0] * 4, an)
    assert V.cited_pages(r, V.candidates(r), 3) == [9, 5, 3]          # 42 is not a located page
    assert V.cited_pages(rec(["x"], [0], located="[]"), [], 2, [1, 2, 3]) == [1, 2]  # DocLens fallback


def test_p_yes_renormalised():
    t = [types.SimpleNamespace(token="Yes", logprob=math.log(0.6)),
         types.SimpleNamespace(token=" No", logprob=math.log(0.2)),
         types.SimpleNamespace(token="Maybe", logprob=math.log(0.2))]
    assert math.isclose(V.p_yes(t), 0.75)
    assert V.p_yes([types.SimpleNamespace(token="Maybe", logprob=0.0)]) is None


def test_selection_rule_between_verifier_and_majority():
    r = {"verified": True, "groups": [{"share": 0.75, "p_yes": 0.3, "score": 0.0},
                                      {"share": 0.25, "p_yes": 0.9, "score": 1.0}]}
    assert R.choose(r, 0.0) == 1            # verifier only
    assert R.choose(r, math.inf) == 0       # majority vote
    assert R.choose(r, 1.0) == 0            # log .3 + log .75 > log .9 + log .25
    assert R.choose({"verified": False, "groups": r["groups"]}, 0.0) == 0   # gate: unanimous


def test_mcnemar_exact():
    f, g, p = R.mcnemar([1, 1, 1, 0], [0, 0, 0, 0])
    assert (f, g) == (3, 0) and math.isclose(p, 0.25)
