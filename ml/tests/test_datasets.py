"""Tests for suite loading and for the committed kotoha_hard corpus."""

from __future__ import annotations

import json
import re
from collections import Counter
from pathlib import Path

import pytest

from bench import datasets
from bench.datasets import (
    CATEGORY_ORDER,
    HARD_SUITE_PATH,
    BenchItem,
    load_ajimee,
    load_kotoha_hard,
    load_suite,
    resolve_ajimee_path,
)

REQUIRED_FIELDS = {
    "id",
    "category",
    "context_text",
    "history",
    "app_domain",
    "input",
    "expected_output",
}
EXPECTED_DISTRIBUTION = {
    "homophone_context": 20,
    "code_mix": 15,
    "history_retention": 10,
    "history_interference": 5,
    "app_domain": 10,
}
PURE_KATAKANA = re.compile(r"^[\u30a1-\u30f4\u30fc\u30fb\u3001\u3002\uff01\uff1f]+$")


@pytest.fixture(scope="module")
def raw_hard() -> list[dict]:
    return json.loads(Path(HARD_SUITE_PATH).read_text(encoding="utf-8"))


class TestCommittedHardSuite:
    def test_file_is_json_array(self) -> None:
        raw = json.loads(Path(HARD_SUITE_PATH).read_text(encoding="utf-8"))
        assert isinstance(raw, list)

    def test_item_count(self, raw_hard: list[dict]) -> None:
        assert len(raw_hard) == 60

    def test_category_distribution(self, raw_hard: list[dict]) -> None:
        assert dict(Counter(item["category"] for item in raw_hard)) == {
            key: EXPECTED_DISTRIBUTION[key] for key in EXPECTED_DISTRIBUTION
        }

    def test_ids_are_unique(self, raw_hard: list[dict]) -> None:
        ids = [item["id"] for item in raw_hard]
        assert len(ids) == len(set(ids))

    def test_schema_is_exact(self, raw_hard: list[dict]) -> None:
        for item in raw_hard:
            assert set(item) == REQUIRED_FIELDS, item["id"]

    def test_inputs_are_katakana_readings(self, raw_hard: list[dict]) -> None:
        offenders = [
            (item["id"], item["input"])
            for item in raw_hard
            if not PURE_KATAKANA.match(item["input"])
        ]
        assert offenders == []

    def test_expected_outputs_are_non_empty_and_distinct(self, raw_hard: list[dict]) -> None:
        for item in raw_hard:
            expected = item["expected_output"]
            assert isinstance(expected, list) and expected, item["id"]
            assert all(isinstance(text, str) and text for text in expected), item["id"]
            assert len(set(expected)) == len(expected), item["id"]

    def test_homophone_items_carry_context(self, raw_hard: list[dict]) -> None:
        for item in raw_hard:
            if item["category"] == "homophone_context":
                assert item["context_text"], item["id"]

    def test_history_categories_carry_history(self, raw_hard: list[dict]) -> None:
        for item in raw_hard:
            if item["category"].startswith("history_"):
                assert item["history"], item["id"]
                for pair in item["history"]:
                    assert set(pair) == {"reading", "surface"}, item["id"]
                    assert PURE_KATAKANA.match(pair["reading"]), (item["id"], pair)

    def test_app_domain_items_use_known_domains(self, raw_hard: list[dict]) -> None:
        for item in raw_hard:
            if item["category"] == "app_domain":
                assert item["app_domain"] in {"code", "chat", "mail"}, item["id"]

    def test_interference_reuses_a_retention_correction(self, raw_hard: list[dict]) -> None:
        retained = {
            pair["reading"]
            for item in raw_hard
            if item["category"] == "history_retention"
            for pair in item["history"]
        }
        interfering = {
            pair["reading"]
            for item in raw_hard
            if item["category"] == "history_interference"
            for pair in item["history"]
        }
        assert interfering <= retained


class TestLoaders:
    def test_load_hard_returns_items_with_subgroups(self) -> None:
        items = load_kotoha_hard()
        assert len(items) == 60
        assert {item.suite for item in items} == {"kotoha_hard"}
        assert {item.category for item in items} == set(CATEGORY_ORDER)
        assert all(item.subgroup == item.category for item in items)

    def test_load_hard_preserves_history_shape(self) -> None:
        items = {item.id: item for item in load_kotoha_hard()}
        assert items["kh-hist-001"].history == ({"reading": "カナエ", "surface": "佳苗"},)
        assert items["kh-hom-001"].history == ()

    def test_load_ajimee_shape(self, tmp_path: Path) -> None:
        fixture = [
            {
                "index": "1",
                "context_text": "喫茶店で",
                "input": "コーヒー",
                "expected_output": ["珈琲"],
                "original_text": "喫茶店で珈琲",
            },
            {
                "index": "2",
                "context_text": "",
                "input": "レンシュウ",
                "expected_output": ["練習", "練習用"],
                "original_text": "練習",
            },
        ]
        path = tmp_path / "evaluation_items.json"
        path.write_text(json.dumps(fixture, ensure_ascii=False), encoding="utf-8")
        items = load_ajimee(path)
        assert [item.id for item in items] == ["1", "2"]
        assert items[0].subgroup == "ajimee_with_ctx"
        assert items[1].subgroup == "ajimee_no_ctx"
        assert items[1].expected_output == ("練習", "練習用")

    def test_load_suite_all(self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
        fixture = [
            {
                "index": "1",
                "context_text": "",
                "input": "レンシュウ",
                "expected_output": ["練習"],
                "original_text": "練習",
            }
        ]
        path = tmp_path / "evaluation_items.json"
        path.write_text(json.dumps(fixture, ensure_ascii=False), encoding="utf-8")
        monkeypatch.setenv("AJIMEE_BENCH_PATH", str(path))
        items = load_suite("all")
        assert {item.suite for item in items} == {"ajimee", "kotoha_hard"}
        assert len(items) == 61

    def test_unknown_suite_is_rejected(self) -> None:
        with pytest.raises(ValueError):
            load_suite("nope")

    def test_missing_ajimee_path_is_reported(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.delenv("AJIMEE_BENCH_PATH", raising=False)
        monkeypatch.setattr(datasets, "REPO_ROOT", tmp_path)
        with pytest.raises(FileNotFoundError):
            resolve_ajimee_path("/nonexistent/evaluation_items.json")

    def test_bench_item_rejects_empty_references(self) -> None:
        with pytest.raises(ValueError):
            BenchItem(id="x", context_text="", input="ア", expected_output=(), suite="ajimee")
