from experiment.quality_metrics import classify_budget, score_answers


def test_ratio_budget_three_way_ci():
    assert classify_budget(1.00, 1.04, 1.05, "upper") == "pass"
    assert classify_budget(1.06, 1.08, 1.05, "upper") == "fail"
    assert classify_budget(1.02, 1.08, 1.05, "upper") == "inconclusive"


def test_alias_max_score():
    assert score_answers("Ada", ["Grace", "Ada"])["exact_match"] == 1.0


def test_failed_qa_is_zero_not_missing():
    assert score_answers("", ["Ada"]) == {"exact_match": 0.0, "token_f1": 0.0}
