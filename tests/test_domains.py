"""Second domain: separate paths, unchanged laptop paths, tolerant parsing of empty opinion spans."""

import pytest

from models.baseline import RuleBasedABSA
from src.domains import DOMAINS, domain_config
from src.preprocessing import parse_line
from train import load_config


def test_laptop_paths_are_the_original_ones():
    cfg = domain_config("laptop")
    assert cfg["paths"]["results"] == "results"
    assert cfg["paths"]["checkpoints"] == "checkpoints"
    assert cfg["data"]["files"]["test"] == "laptop_quad_test.tsv"


def test_domains_never_share_outputs_or_files():
    a, b = (domain_config(d) for d in DOMAINS)
    for key in ("results", "predictions", "checkpoints", "figures"):
        assert a["paths"][key] != b["paths"][key]
    assert not set(a["data"]["files"].values()) & set(b["data"]["files"].values())
    assert a["data"]["revision"] == b["data"]["revision"]
    assert a["evaluation"] == b["evaluation"]


def test_unknown_domain_is_rejected():
    with pytest.raises(ValueError):
        domain_config("hotel")


def test_restaurant_transformer_only_changes_the_number_of_epochs():
    ref = load_config("configs/transformer.yaml", [])
    new = load_config("configs/restaurant/transformer.yaml", [])
    assert {k for k in ref if ref[k] != new[k]} == {"epochs"}


def test_empty_opinion_span_keeps_the_aspect_but_empty_aspect_is_an_error():
    s = parse_line("the soup is cheap\t1,2 FOOD#PRICES 2 3,3", "x")
    assert s.triples == [(1, 2, "FOOD#PRICES", "positive")]
    assert s.quads[0].implicit_opinion
    with pytest.raises(ValueError):
        parse_line("the soup is cheap\t1,1 FOOD#PRICES 2 3,4", "x")


def test_rules_default_category_comes_from_the_training_domain():
    train = [
        parse_line("we will return\t-1,-1 RESTAURANT#GENERAL 2 -1,-1", "a"),
        parse_line("we loved it\t-1,-1 RESTAURANT#GENERAL 2 1,2", "b"),
        parse_line("too expensive\t-1,-1 RESTAURANT#PRICES 0 1,2", "c"),
    ]
    model = RuleBasedABSA().fit(train)
    assert model.default_category == "RESTAURANT#GENERAL"
    assert "RESTAURANT#GENERAL" not in model.triggers.values()
