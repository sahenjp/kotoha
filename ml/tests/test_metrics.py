"""Unit tests for ml/bench/metrics.py."""

from __future__ import annotations

import pytest

from bench.metrics import (
    aggregate_metrics,
    char_edit_distance,
    item_cer,
    percentile,
    score_item,
)


class TestCharEditDistance:
    def test_identical_strings_are_zero(self) -> None:
        assert char_edit_distance("今日はいい天気です", "今日はいい天気です") == 0

    def test_both_empty(self) -> None:
        assert char_edit_distance("", "") == 0

    def test_empty_versus_text(self) -> None:
        assert char_edit_distance("", "の依頼が来るように") == 9
        assert char_edit_distance("abc", "") == 3

    def test_single_substitution(self) -> None:
        assert char_edit_distance("abbc", "acbc") == 1

    def test_insertion_and_deletion(self) -> None:
        assert char_edit_distance("kitten", "kittens") == 1
        assert char_edit_distance("kittens", "kitten") == 1

    def test_classic_mixed_case(self) -> None:
        assert char_edit_distance("kitten", "sitting") == 3
        assert char_edit_distance("sitting", "kitten") == 3

    def test_is_symmetric(self) -> None:
        left = "の依頼が来るように"
        right = "の依頼がくるように"
        assert char_edit_distance(left, right) == char_edit_distance(right, left) == 1

    def test_japanese_width_and_same_length(self) -> None:
        # Full-width digits vs kanji numerals: three characters differ.
        assert char_edit_distance("３００点", "三〇〇点") == 3

    def test_completely_different_scripts(self) -> None:
        assert char_edit_distance("かきくけこ", "サシスセソ") == 5

    def test_swapped_argument_order_uses_shorter_row(self) -> None:
        # Long/short pair exercises the internal row-swapping path.
        long_text = "あ" * 50
        assert char_edit_distance(long_text, "あ") == 49


class TestScoreItem:
    def test_exact_match_first_reference(self) -> None:
        exact, distance, ref_len = score_item(
            "の依頼が来るように", ["の依頼が来るように", "の依頼がくるように"]
        )
        assert exact is True
        assert distance == 0
        assert ref_len == len("の依頼が来るように")

    def test_exact_match_against_later_reference(self) -> None:
        exact, distance, ref_len = score_item(
            "骨董品300点が盗難", ["骨董品３００点が盗難", "骨董品300点が盗難"]
        )
        assert exact is True
        assert distance == 0
        assert ref_len == len("骨董品300点が盗難")

    def test_partial_match_uses_closest_reference(self) -> None:
        exact, distance, ref_len = score_item(
            "の依頼が来たように", ["の依頼が来るように", "の依頼がきたように"]
        )
        assert exact is False
        assert distance == 1
        assert ref_len == len("の依頼が来るように")

    def test_distance_is_minimum_over_references(self) -> None:
        _, distance, _ = score_item("typo", ["typo", "types"])
        assert distance == 0
        _, distance, _ = score_item("typq", ["typo", "typos"])
        assert distance == 1

    def test_empty_prediction_scores_full_length(self) -> None:
        exact, distance, ref_len = score_item("", ["機械を修理する"])
        assert exact is False
        assert distance == 7
        assert ref_len == 7

    def test_requires_at_least_one_reference(self) -> None:
        with pytest.raises(ValueError):
            score_item("anything", [])

    def test_tie_breaking_is_deterministic(self) -> None:
        # Two single-char references both one edit away from "c"; first wins.
        _, distance, ref_len = score_item("c", ["a", "b"])
        assert distance == 1
        assert ref_len == 1


class TestItemCer:
    def test_zero_distance(self) -> None:
        assert item_cer(0, 10) == 0.0

    def test_ratio(self) -> None:
        assert item_cer(3, 6) == 0.5

    def test_empty_reference_is_pessimistic(self) -> None:
        assert item_cer(5, 0) == 1.0

    def test_can_exceed_one(self) -> None:
        assert item_cer(4, 2) == 2.0


class TestPercentile:
    def test_single_value(self) -> None:
        assert percentile([12.5], 50) == 12.5
        assert percentile([12.5], 95) == 12.5

    def test_median_of_odd_count(self) -> None:
        assert percentile([1, 2, 3, 4, 5], 50) == 3

    def test_interpolates_between_neighbours(self) -> None:
        assert percentile([0, 10], 50) == 5
        assert percentile([0, 10], 95) == 9.5

    def test_bounds(self) -> None:
        values = [4, 1, 9, 2]
        assert percentile(values, 0) == 1
        assert percentile(values, 100) == 9

    def test_rejects_empty_and_out_of_range(self) -> None:
        with pytest.raises(ValueError):
            percentile([], 50)
        with pytest.raises(ValueError):
            percentile([1], 101)


class TestAggregateMetrics:
    @staticmethod
    def make(exact: bool, distance: int, ref_len: int, latency_ms: float) -> dict:
        return {
            "exact_match": exact,
            "edit_distance": distance,
            "ref_len": ref_len,
            "latency_ms": latency_ms,
        }

    def test_empty_input(self) -> None:
        result = aggregate_metrics([])
        assert result["count"] == 0
        assert result["acc_at_1"] is None
        assert result["cer"] is None
        assert result["p50_ms"] is None
        assert result["p95_ms"] is None
        assert result["mean_ms"] is None
        assert result["ms_per_char"] is None

    def test_accuracy_and_micro_cer(self) -> None:
        results = [
            self.make(True, 0, 4, 10.0),
            self.make(False, 2, 6, 30.0),
            self.make(True, 0, 10, 20.0),
        ]
        agg = aggregate_metrics(results)
        assert agg["count"] == 3
        assert agg["acc_at_1"] == pytest.approx(2 / 3)
        # Micro-averaged: 2 edits over 20 reference characters.
        assert agg["cer"] == pytest.approx(0.1)
        assert agg["mean_ms"] == pytest.approx(20.0)
        assert agg["p50_ms"] == pytest.approx(20.0)
        assert agg["p95_ms"] == pytest.approx(29.0)
        assert agg["ms_per_char"] == pytest.approx(60.0 / 20.0)

    def test_micro_cer_differs_from_macro_cer(self) -> None:
        # One short item with a big relative error must not dominate.
        results = [
            self.make(True, 0, 100, 1.0),
            self.make(False, 1, 2, 1.0),
        ]
        agg = aggregate_metrics(results)
        assert agg["cer"] == pytest.approx(1 / 102)
        assert agg["acc_at_1"] == pytest.approx(0.5)

    def test_accepts_object_attributes(self) -> None:
        class Row:
            exact_match = True
            edit_distance = 0
            ref_len = 5
            latency_ms = 8.0

        agg = aggregate_metrics([Row()])
        assert agg["count"] == 1
        assert agg["acc_at_1"] == 1.0
        assert agg["cer"] == 0.0
        assert agg["ms_per_char"] == pytest.approx(1.6)

    def test_zero_reference_length_guard(self) -> None:
        agg = aggregate_metrics([self.make(False, 0, 0, 5.0)])
        assert agg["cer"] is None
        assert agg["ms_per_char"] is None
        assert agg["mean_ms"] == pytest.approx(5.0)
