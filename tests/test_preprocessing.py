"""Tests for ACOS parsing, span conventions, projection and BIO encoding."""

import pytest

from src.preprocessing import (
    bio_tags,
    bio_to_spans,
    candidate_labels,
    explicit_spans,
    label_space,
    overlapping_span_pairs,
    parse_line,
)

LINE = (
    "second one that they delivered was clearly faulty , very slow and speakers were muffled .\t"
    "-1,-1 SHIPPING#GENERAL 0 7,8\t-1,-1 SHIPPING#GENERAL 0 10,11\t12,13 MULTIMEDIA_DEVICES#GENERAL 0 14,15"
)


def test_parse_line_fields_and_sentiment_mapping():
    s = parse_line(LINE, "x-0")
    assert len(s.quads) == 3
    assert s.quads[0].sentiment == "negative"
    assert s.quads[0].implicit_aspect and not s.quads[0].implicit_opinion
    # exclusive end: span 12,13 is the single word "speakers"
    assert s.tokens[12:13] == ["speakers"]


def test_implicit_marker_and_dedup_projection():
    s = parse_line(LINE, "x-0")
    # two implicit SHIPPING#GENERAL negative quads collapse to one triple
    assert s.triples == [(-1, -1, "SHIPPING#GENERAL", "negative"), (12, 13, "MULTIMEDIA_DEVICES#GENERAL", "negative")]


def test_distinct_categories_same_span_are_preserved():
    s = parse_line("the screen is bright but small\t1,2 DISPLAY#QUALITY 2 3,4\t1,2 DISPLAY#DESIGN_FEATURES 0 5,6", "x")
    assert len(s.triples) == 2
    assert candidate_labels(s) == {(1, 2): ["DISPLAY#QUALITY|positive", "DISPLAY#DESIGN_FEATURES|negative"]}


def test_multiple_aspects_in_one_sentence():
    s = parse_line("great keyboard and screen\t1,2 KEYBOARD#GENERAL 2 0,1\t3,4 DISPLAY#GENERAL 2 0,1", "x")
    assert explicit_spans(s.triples) == [(1, 2), (3, 4)]


def test_out_of_bounds_span_raises():
    with pytest.raises(ValueError):
        parse_line("a b\t1,5 LAPTOP#GENERAL 2 -1,-1", "x")


def test_malformed_quad_and_bad_sentiment_raise():
    with pytest.raises(ValueError):
        parse_line("a b\t0,1 LAPTOP#GENERAL", "x")
    with pytest.raises(ValueError):
        parse_line("a b\t0,1 LAPTOP#GENERAL 7 -1,-1", "x")


def test_bio_roundtrip_and_overlap():
    tags = bio_tags(6, [(1, 3), (4, 5)])
    assert tags == ["O", "B", "I", "O", "B", "O"]
    assert bio_to_spans(tags) == [(1, 3), (4, 5)]
    # overlapping spans: the longer one at the same start wins, the nested one is skipped
    assert bio_tags(4, [(1, 3), (2, 3)]) == ["O", "B", "I", "O"]
    assert overlapping_span_pairs([(1, 3), (2, 3)]) == [((1, 3), (2, 3))]
    # stray I opens a span; span ending at sentence end is closed
    assert bio_to_spans(["I", "I", "O", "B"]) == [(0, 2), (3, 4)]


def test_label_space_from_training_only():
    s = parse_line(LINE, "x")
    assert label_space([s]) == ["MULTIMEDIA_DEVICES#GENERAL|negative", "SHIPPING#GENERAL|negative"]
