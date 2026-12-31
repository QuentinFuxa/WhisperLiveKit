"""Delays of each word, from what a real-time run showed."""
import json
from pathlib import Path

import pytest

from whisperlivekit.benchmark.datasets import load_manifest
from whisperlivekit.benchmark.word_delay import units, word_delays

ENDS = [0.5, 1.0, 1.5]


def test_a_word_counts_from_the_moment_it_no_longer_changes():
    shown, committed, rewritten = word_delays("the red house", ENDS, [
        (0.7, "", "The"),
        (1.2, "", "The read"),  # Wrong at first,
        (1.6, "The", "The red ho"),  # then right, with a word still growing.
        (2.0, "The red", "The red house."),
        (3.0, "The red house.", "The red house."),
    ])
    assert shown == pytest.approx([0.2, 0.6, 0.5])
    assert committed == pytest.approx([1.1, 1.0, 1.5])
    assert rewritten == pytest.approx(1 / 3)


def test_only_recognized_words_have_a_delay():
    shown, committed, _ = word_delays("the red house", ENDS, [(2.0, "the bread house", "the bread house now")])
    assert shown == pytest.approx([1.5, 0.5])  # "the" and "house".
    assert committed == pytest.approx([1.5, 0.5])
    shown, committed, rewritten = word_delays("the red house", ENDS, [(1.0, "", "the")])
    assert shown == pytest.approx([0.5]) and committed == []  # Never committed.
    assert word_delays("the red house", ENDS, []) == ([], [], None)
    with pytest.raises(ValueError, match="2 word times for 3"):
        word_delays("the red house", ENDS[:2], [(1.0, "", "the")])


def test_characters_are_the_words_of_chinese():
    assert word_delays("你好。", [0.4, 0.8], [(1.0, "你", "你好")], by_character=True)[0] == pytest.approx([0.6, 0.2])


def test_the_corpus_times_every_reference_word():
    path = Path(__file__).parents[1] / "benchmarks/corpora/fleurs-90.json"
    assert json.loads(path.with_suffix(".words.json").read_text())["aligner"]
    for sample in load_manifest(path):
        assert len(sample.word_ends) == len(units(sample.reference, sample.language == "zh")), sample.name
        assert sample.word_ends == sorted(sample.word_ends), sample.name
        assert 0 < sample.word_ends[-1] <= sample.duration + 0.1, sample.name
