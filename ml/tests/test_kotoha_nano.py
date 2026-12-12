"""CPU tests for the compact dual-encoder n-best reranker."""

import gzip
import io
import json
import sys
import tempfile
import unittest
from argparse import Namespace
from contextlib import redirect_stdout
from pathlib import Path
from typing import ClassVar
from unittest.mock import patch

REPO_ROOT = Path(__file__).resolve().parents[2]
ML_ROOT = Path(__file__).resolve().parents[1]
for _path in (str(REPO_ROOT), str(ML_ROOT)):
    if _path not in sys.path:
        sys.path.insert(0, _path)

try:
    import torch
except ImportError:
    torch = None
    nano = None
else:
    from ml.train import kotoha_nano as nano


CPU = torch.device("cpu") if torch is not None else None


def small_model(vocab_size: int = len(nano.BASE_TOKENS) if nano else 262):
    return nano.KotohaNanoReranker(
        vocab_size=vocab_size,
        d_model=64,
        nhead=4,
        context_layers=2,
        candidate_layers=1,
        dim_feedforward=128,
    )


@unittest.skipIf(torch is None, "torch is not installed")
class KotohaNanoTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.previous_threads = torch.get_num_threads()
        torch.set_num_threads(1)

    @classmethod
    def tearDownClass(cls):
        torch.set_num_threads(cls.previous_threads)

    def test_utf8_fallback_and_oracle_positive_selection(self):
        rows = [
            nano.Example("はし", "橋", "川を", ("橋", "箸")),
            nano.Example("はし", "箸", "食事で", ("橋", "箸")),
        ]
        vocab = nano.Vocabulary.fit(rows * 2)
        self.assertIn("は", vocab.ids)
        encoded = vocab.encode("はし😀", "川を", rows[0].candidates)
        self.assertGreater(len(encoded.context), len(vocab.encode("はし", "川を", rows[0].candidates).context))

        duplicate = nano.Example("よみ", "abc", "", ("ａｂｃ", "abc", "別"), (3000.0, 1000.0, 0.0))
        self.assertEqual(nano.positive_mask(duplicate), (False, True, False))
        multiple = nano.Example("よみ", ("abc", "選択"), "", ("abc", "選択", "別"), (0.0, 1000.0, 2000.0))
        self.assertEqual(nano.positive_mask(multiple), (True, True, False))
        self.assertEqual(nano.training_positives(nano.Example("よみ", "ａｂｃ", "", ("abc",))), (True,))

        surfaces, costs = nano.candidate_entries([
            {"surface": "橋", "cost": 120},
            "橋",
            {"text": "箸"},
        ])
        self.assertEqual((surfaces, costs), (("橋", "箸"), (120.0, 1000.0)))

    def test_default_model_is_inside_parameter_budget(self):
        parameters = sum(weight.numel() for weight in nano.KotohaNanoReranker().parameters())
        self.assertEqual(parameters, 21_674_498)
        self.assertGreaterEqual(parameters, 18_000_000)
        self.assertLessEqual(parameters, 22_000_000)

    def test_forward_padding_does_not_change_logits(self):
        torch.manual_seed(11)
        rows = [
            nano.Example("はし", "橋", "", ("橋", "箸")),
            nano.Example("はしをわたる", "橋を渡る", "川沿いを歩いて", ("橋を渡る", "箸を渡る", "端を渡る")),
        ]
        vocab = nano.Vocabulary.fit(rows * 2)
        model = small_model(len(vocab.tokens)).eval()
        encoded = [vocab.encode(row.input, row.left_context, row.candidates, row.normalized_costs()) for row in rows]
        single = nano.Batch.pack(encoded[:1], CPU)
        both = nano.Batch.pack(encoded, CPU)
        with torch.inference_mode():
            single_scores = model(single)
            both_scores = model(both)
        self.assertTrue(torch.allclose(single_scores, both_scores[:2], atol=1e-6))
        self.assertTrue(both.dense(both_scores)[0, 2:].isneginf().all())

        empty = nano.Batch.pack([nano.Encoded(encoded[0].context, (), ())], CPU)
        with torch.inference_mode():
            self.assertEqual(model(empty).numel(), 0)

    def test_lattice_prior_breaks_neural_ties_by_cost(self):
        vocab = nano.Vocabulary.fit([nano.Example("はし", "橋", "", ("橋", "箸"))] * 2)
        model = small_model(len(vocab.tokens)).eval()
        with torch.no_grad():
            model.head[-1].weight.zero_()
            model.head[-1].bias.zero_()
            model.lattice_prior.fill_(0.7)
        encoded = vocab.encode("はし", "", ("橋", "箸"), (0.0, 1000.0))
        batch = nano.Batch.pack([encoded], CPU)
        with torch.inference_mode():
            scores = model(batch)
        self.assertGreater(scores[0].item(), scores[1].item())
        self.assertAlmostEqual(scores[0].item() - scores[1].item(), 0.7, places=5)

    def test_validate_counts_unreachable_gold_and_reports_oracle(self):
        class PreferSecond(torch.nn.Module):
            def forward(self, batch):
                return batch.slots.remainder(batch.nbest).eq(1).float() * 2

        vocab = nano.Vocabulary(nano.BASE_TOKENS)
        rows = [
            nano.Example("はし", "箸", "", ("橋", "箸")),
            nano.Example("あめ", "雨", "", ("飴",)),
            nano.Example("ひび", "日々", "", ()),
        ]
        metrics = nano.validate(PreferSecond(), vocab, rows, CPU, 8)
        self.assertEqual(metrics["count"], 3)
        self.assertEqual(metrics["oracle_acc_at_n"], 1 / 3)
        self.assertEqual(metrics["oracle_acc_at_32"], 1 / 3)
        self.assertEqual(metrics["acc_at_1"], 1 / 3)
        self.assertEqual(metrics["lattice_acc_at_1"], 0)

    def test_prepare_filters_sources_and_reuses_cost_cache(self):
        class FakeLattice:
            requests: ClassVar[list] = []

            def __init__(self, _binary, _dictionary, nbest=nano.NBEST):
                self.nbest = nbest

            def __enter__(self):
                return self

            def __exit__(self, *_exc):
                pass

            def convert(self, reading, context):
                self.requests.append((reading, context, self.nbest))
                return ("別の候補", "漏洩候補") if reading == "ろうえい" else ("長い本", "長い翻")

        with tempfile.TemporaryDirectory() as directory, patch.object(nano, "Lattice", FakeLattice):
            root = Path(directory)
            source = root / "train.jsonl"
            rows = [
                {"input": "しょうがい", "output": "非公開の出題文章です"},
                {"input": "ろうえい", "output": "漏洩検出用"},
                {"input": "ながいほん", "output": "長い本", "left_context": "図書館で"},
                {"input": "ナガイホン", "output": "長い本", "left_context": "図書館で"},
            ]
            source.write_text("".join(json.dumps(row, ensure_ascii=False) + "\n" for row in rows), encoding="utf-8")
            binary, dictionary = root / "cli", root / "dict"
            binary.touch()
            dictionary.touch()
            args = Namespace(
                train_data=[source], binary=binary, dict=dictionary, max_rows=8,
                cache_dir=None, out_dir=root, nbest=32,
            )
            banned = {"非公開の出題文章です", "漏洩候補"}
            prepared = nano.prepare(args, banned)
            again = nano.prepare(args, banned)
            self.assertEqual(prepared, again)
            self.assertEqual(len(prepared), 1)
            self.assertEqual(prepared[0].candidates, ("長い本", "長い翻"))
            self.assertEqual(prepared[0].costs, (0.0, 1000.0))
            self.assertEqual(FakeLattice.requests, [("ろうえい", "", 32), ("ながいほん", "図書館で", 32)])
            self.assertEqual(len(list(root.glob("nano-prepared-*.jsonl.gz"))), 1)

    def test_prepared_data_loads_offline_filters_leaks_and_fails_closed(self):
        rows = [
            {"input": "ながいほん", "output": "長い本", "left_context": "図書館で", "candidates": ["長い本", "長い翻"], "costs": [0.0, 1000.0]},
            {"input": "しょうがい", "output": "非公開の出題文章です", "candidates": ["非公開の出題文章です", "別"], "costs": [0.0, 1000.0]},
            {"input": "べんきょう", "output": "勉強", "left_context": "非公開の出題文章です", "candidates": ["勉強", "別"], "costs": [0.0, 1000.0]},
            {"input": "ろうえい", "output": "漏洩検出用", "candidates": ["漏洩候補", "別"], "costs": [0.0, 1000.0]},
        ]
        with tempfile.TemporaryDirectory() as directory:
            prepared = Path(directory) / "nano-prepared-test.jsonl.gz"
            with gzip.open(prepared, "wt", encoding="utf-8") as handle:
                for row in rows:
                    handle.write(json.dumps(row, ensure_ascii=False) + "\n")
            args = Namespace(prepared_data=prepared, nbest=32, max_rows=10)
            examples = nano.prepare(args, {"非公開の出題文章です", "漏洩候補"})
            self.assertEqual(len(examples), 1)
            self.assertEqual(examples[0].candidates, ("長い本", "長い翻"))
            self.assertEqual(examples[0].costs, (0.0, 1000.0))

            malformed = Path(directory) / "malformed.jsonl.gz"
            with gzip.open(malformed, "wt", encoding="utf-8") as handle:
                handle.write(json.dumps({"input": "よみ", "output": "出力", "candidates": ["出力", "別"], "costs": [0.0]}, ensure_ascii=False) + "\n")
            with self.assertRaisesRegex(ValueError, "malformed prepared row"):
                nano.prepare(Namespace(prepared_data=malformed, nbest=32, max_rows=10), set())

    def test_prepared_costs_follow_original_candidate_indices(self):
        row = {"input": "かな", "output": "仮名", "candidates": ["金", "金", "", "仮名", "カナ"],
               "costs": [0, 1000, 2000, 3000, 4000]}
        example = nano.prepared_example(row, Path("prepared.jsonl"), 1, 2)
        self.assertEqual(example.candidates, ("金", "仮名"))
        self.assertEqual(example.costs, (0.0, 3000.0))
        for invalid in ([0, 1000], [0, 1000, 2000, False, 4000]):
            with self.assertRaisesRegex(ValueError, "prepared.jsonl:1: malformed prepared row"):
                nano.prepared_example(dict(row, costs=invalid), Path("prepared.jsonl"), 1, 2)

    def test_prepared_rows_deduplicate_without_losing_context(self):
        row = {"input": "はし", "output": "橋", "candidates": ["橋", "箸"]}
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "rows.jsonl"
            rows = [row, row, dict(row, left_context="川の上の")]
            path.write_text("".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8")
            examples = nano.load_prepared(path, 2, 2, set())
            self.assertEqual([example.left_context for example in examples], ["", "川の上の"])

    def test_prepared_data_rejects_source_generation_flags(self):
        base = ["prog", "train", "--prepared-data", "prepared.jsonl.gz", "--out-dir", "out"]
        for incompatible in (("--train-data", "train.jsonl"), ("--cache-dir", "cache")):
            with self.subTest(incompatible=incompatible), patch.object(sys, "argv", base + list(incompatible)), patch("sys.stderr", io.StringIO()):
                with self.assertRaises(SystemExit):
                    nano.main()

    def test_checkpoint_round_trip_and_jsonl_inference_without_subprocess(self):
        rows = [nano.Example("はし", "橋", "", ("橋", "箸"))]
        vocab = nano.Vocabulary.fit(rows * 2)
        model = small_model(len(vocab.tokens)).eval()
        with torch.no_grad():
            model.head[-1].weight.zero_()
            model.head[-1].bias.zero_()
            model.lattice_prior.fill_(0.7)
        with tempfile.TemporaryDirectory() as directory:
            checkpoint = Path(directory) / "best.pt"
            torch.save({
                "version": nano.CHECKPOINT_VERSION,
                "state_dict": model.state_dict(),
                "vocab": list(vocab.tokens),
                "model_config": dict(model.config),
                "nbest": 32,
            }, checkpoint)
            args = Namespace(checkpoint=checkpoint, input="-", binary=None, dict=None, nbest=32, batch_size=4)
            source = io.StringIO('{"id":1,"input":"はし","context":"食事","candidates":["橋","箸","橋"]}\n')
            with patch("sys.stdin", source), redirect_stdout(io.StringIO()) as output:
                nano.infer(args, CPU)
            self.assertEqual(json.loads(output.getvalue()), {
                "id": 1,
                "output": "橋",
                "candidates": ["橋", "箸"],
                "lattice_output": "橋",
            })
            for key in ("costs", "candidate_costs"):
                row = {"input": "はし", "candidates": ["橋", "橋", "箸"], key: [1000, 2000, 0]}
                with patch("sys.stdin", io.StringIO(json.dumps(row))), redirect_stdout(io.StringIO()) as output:
                    nano.infer(args, CPU)
                self.assertEqual(json.loads(output.getvalue())["output"], "箸")

    def test_eval_report_contains_accuracy_cer_oracle_parameters_and_latency(self):
        class FakeLattice:
            def __init__(self, _binary, _dictionary, nbest=nano.NBEST):
                pass

            def __enter__(self):
                return self

            def __exit__(self, *_exc):
                pass

            def convert(self, _reading, _context):
                return ("abc", "選択")

        class PreferSecond(torch.nn.Module):
            def forward(self, batch):
                return batch.slots.remainder(batch.nbest).eq(1).float()

        items = [
            {"input": "せんたく", "context_text": "前の文", "expected_output": ["正答", "選択"]},
            {"input": "えーびーしー", "expected_output": ["ａｂｃ"]},
        ]
        predictor = nano.Predictor(PreferSecond(), nano.Vocabulary(nano.BASE_TOKENS), CPU, 32)
        with tempfile.TemporaryDirectory() as directory:
            corpus = Path(directory) / "evaluation_items.json"
            corpus.write_text(json.dumps(items, ensure_ascii=False), encoding="utf-8")
            args = Namespace(
                suite="ajimee", ajimee_path=corpus, checkpoint=Path("best.pt"),
                binary=Path("cli"), dict=Path("dict"), out=None, nbest=32,
            )
            with patch.object(nano, "Lattice", FakeLattice), patch.object(
                nano.Predictor, "load", return_value=predictor
            ), redirect_stdout(io.StringIO()) as stdout:
                nano.evaluate(args, CPU)
        report = json.loads(stdout.getvalue())
        overall = report["suites"]["ajimee"]["overall"]
        self.assertEqual(overall["acc_at_1"], 0.5)
        self.assertEqual(overall["lattice"]["acc_at_1"], 0)
        self.assertEqual(overall["oracle_acc_at_n"], 0.5)
        self.assertIn("cer", overall)
        self.assertIn("p50_ms", overall)
        self.assertIn("parameters", report["config"])
        self.assertEqual(report["config"]["backend"], "kotoha_nano")
        self.assertIs(report["config"]["send_metadata"], False)
        for record in report["suites"]["ajimee"]["items"]:
            self.assertIn(record["prediction"], record["lattice_candidates"])


if __name__ == "__main__":
    unittest.main()
