import numpy as np

from tweet_clustering.summarize import build_prompt, parse_summary, sample_for_summary


def test_prompt_asks_for_prose_not_a_tweet():
    prompt = build_prompt(["one  tweet\nwith newline", "two"])
    assert "- one tweet with newline" in prompt
    assert "no hashtags" in prompt.lower()
    assert "single short tweet" not in prompt.lower()


def test_parse_summary_splits_label():
    s = parse_summary(
        "Users here complain about the recession.\nPrices are up.\n\nLabel: Recession grocery costs"
    )
    assert s.label == "Recession grocery costs"
    assert s.summary == "Users here complain about the recession. Prices are up."


def test_parse_summary_without_label():
    assert parse_summary("Just prose.").label == ""


def test_sample_takes_central_then_random_without_repeats():
    ranked = np.arange(100)
    sample = sample_for_summary(ranked, n_central=10, n_random=10, seed=0)
    assert sample[:10].tolist() == list(range(10))
    assert len(set(sample.tolist())) == 20
