from experiment.generation_metrics import compute_generation_metrics


def test_one_token_has_null_tpot():
    result = compute_generation_metrics(0, 10_000_000, 10_000_000, 12_000_000, 1)
    assert result["ttft_ms"] == 10.0
    assert result["end_to_end_ms"] == 12.0
    assert result["tpot_ms"] is None


def test_empty_samples_are_null():
    result = compute_generation_metrics(0, None, None, 0, 0)
    assert result["ttft_ms"] is None
    assert result["generation_tokens_per_s"] is None
