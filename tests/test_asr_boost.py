from src.core.asr import boost_enabled, build_boost_strategy

# ============================
# Tests
# ============================


def test_boost_needs_phrases_and_positive_alpha():
    assert not boost_enabled([], 3.0)
    assert not boost_enabled(["เมเปิ้ล"], 0)
    assert boost_enabled(["เมเปิ้ล"], 3.0)


def test_boost_strategy_carries_phrases_and_alpha():
    strategy = build_boost_strategy(["Maple"], 2.5)
    assert strategy["greedy"]["boosting_tree"]["key_phrases_list"] == ["Maple"]
    assert strategy["greedy"]["boosting_tree_alpha"] == 2.5
