"""CPU tests for the scratch ranker's data, model, and inference contracts."""

from argparse import Namespace
from contextlib import redirect_stdout, redirect_stderr
import hashlib
import io
import json
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import call, patch

REPO_ROOT = Path(__file__).resolve().parents[2]
ML_ROOT = Path(__file__).resolve().parents[1]
for _path in (str(REPO_ROOT), str(ML_ROOT)):
    if _path not in sys.path:
        sys.path.insert(0, _path)

try:
    import torch
except ImportError:
    torch = None
    HARD_SUITE_PATH = None
    ranker = None
else:
    from ml.bench.datasets import HARD_SUITE_PATH
    from ml.train import scratch_ranker as ranker


CPU = torch.device("cpu") if torch is not None else None


@unittest.skipIf(torch is None, "torch is not installed")
class ScratchRankerTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.previous_threads = torch.get_num_threads()
        torch.set_num_threads(1)

    @classmethod
    def tearDownClass(cls):
        torch.set_num_threads(cls.previous_threads)

    def test_contamination_checks_width_kana_punctuation_fragments_and_boundary(self):
        banned = ranker.LeakFilter((
            "ﾊﾅ", "今日は満開の桜を見ながら遊歩道を歩きました。",
            "非常に長い文章の一部分", "秘密の長い文章です",
        ))
        self.assertTrue(banned.matches("はな"))
        self.assertTrue(banned.matches("今 日は満開の桜を、見ながら遊歩道を歩きました！"))
        self.assertTrue(banned.matches("教室から桜を見ながら遊歩道を歩きましたね"))
        self.assertTrue(banned.matches("非常に長い文章の"))
        self.assertTrue(banned.matches("日記に秘密の長い文章ですと書いた"))
        self.assertTrue(banned.rejects("ぶんしょう", "文章です", "秘密の長い"))
        self.assertFalse(banned.matches("前庭に桜を植えました"))
        self.assertFalse(banned.matches("秘密"))

    def test_contamination_checks_single_edits_in_full_sentences(self):
        banned = ranker.LeakFilter(("山奥の古い温泉宿に家族で泊まった。",))
        self.assertTrue(banned.matches("山奥の古い温泉館に家族で泊まった"))
        self.assertTrue(banned.matches("山奥の古い温泉宿には家族で泊まった"))
        self.assertTrue(banned.matches("山奥の古い温泉に家族で泊まった"))
        self.assertFalse(banned.matches("山奥の青い温泉宿に家族が泊まった"))

    def test_split_groups_by_normalized_reading_and_excludes_duplicate_targets(self):
        rows = [
            ranker.Example("ハ　ナ", "花", "", ("花", "鼻")),
            ranker.Example("はな", "鼻", "病院で", ("花", "鼻")),
            ranker.Example("べつのよみ", "花", "", ("花",)),
            ranker.Example("ほん", "本", "", ("本", "翻")),
            ranker.Example("あめ", "雨", "", ("雨", "飴")),
        ]
        dev_seed = next(seed for seed in range(20) if rows[0] in ranker.split_examples(rows, seed, 0.25)[1])
        train, valid = ranker.split_examples(rows, dev_seed, 0.25)
        self.assertEqual(valid, rows[:2])
        self.assertEqual(train, rows[3:])
        reverse_train, reverse_valid = ranker.split_examples(rows[::-1], dev_seed, 0.25)
        self.assertEqual(set(train), set(reverse_train))
        self.assertEqual(set(valid), set(reverse_valid))
        self.assertNotIn("鼻", ranker.Vocabulary.fit(train).ids)

    def test_prepare_filters_sources_and_negatives_and_reuses_cache(self):
        class FakeLattice:
            requests = []

            def __init__(self, _binary, _dictionary):
                pass

            def __enter__(self):
                return self

            def __exit__(self, *_exc):
                pass

            def convert(self, reading, context):
                self.requests.append((reading, context))
                return ("別の候補", "漏洩候補") if reading == "ろうえい" else ("長い本", "長い翻")

        with tempfile.TemporaryDirectory() as directory, patch.object(ranker, "Lattice", FakeLattice):
            root = Path(directory)
            sources = [root / "a.jsonl", root / "b.jsonl.gz"]
            payloads = [
                [{"input": "しょうがい", "output": "非公開の出題文章です"},
                 {"input": "ろうえい", "output": "漏洩検出用"}],
                [{"input": "ながいほん", "output": "長い本", "left_context": "図書館で"},
                 {"input": "ナガイホン", "output": "長い本", "left_context": "図書館で"}],
            ]
            for path, payload in zip(sources, payloads):
                with ranker.open_text(path, "wt") as handle:
                    handle.writelines(json.dumps(row) + "\n" for row in payload)
            binary, dictionary = root / "cli", root / "dict"
            binary.touch()
            dictionary.touch()
            args = Namespace(input=sources, binary=binary, dict=dictionary, max_rows=8,
                             cache_dir=None, out_dir=root)
            banned = {"非公開の出題文章です", "漏洩候補"}
            with redirect_stderr(io.StringIO()) as events:
                prepared = ranker.prepare(args, banned)
                again = ranker.prepare(args, banned)
                updated = ranker.prepare(args, banned | {"長い本"})
            self.assertEqual(prepared, again)
            self.assertEqual(updated, [])
            self.assertEqual(FakeLattice.requests, [
                ("ながいほん", "図書館で"), ("ろうえい", ""), ("ろうえい", ""),
            ])
            self.assertEqual(prepared[0].candidates, ("長い本", "長い翻"))
            self.assertEqual(len(list(root.glob("prepared-*.jsonl.gz"))), 2)
            self.assertTrue(any(event.get("reused") for event in ranker.read_jsonl(events.getvalue().splitlines())))

    def test_padding_does_not_change_logits(self):
        torch.manual_seed(11)
        rows = [
            ranker.Example("はし", "橋", "", ("橋", "箸")),
            ranker.Example("はしをわたる", "橋を渡る", "川沿いをずっと歩いて", ("橋を渡る", "箸を渡る", "端を渡る")),
        ]
        vocab = ranker.Vocabulary.fit(rows)
        model = ranker.ScratchRanker(len(vocab.chars)).eval()
        encoded = [vocab.encode(row.input, row.left_context, row.candidates) for row in rows]
        single = ranker.Batch.pack(encoded[:1], CPU)
        both = ranker.Batch.pack(encoded, CPU)
        with torch.inference_mode():
            self.assertTrue(torch.allclose(model(single), model(both)[:2], atol=1e-6))
            self.assertTrue(both.dense(model(both))[0, 2:].isneginf().all())
        max_model = ranker.ScratchRanker(ranker.MAX_VOCAB)
        self.assertLess(sum(param.numel() for param in max_model.parameters()), 1_000_000)

    def test_model_learns_conflicting_homophones_from_context(self):
        torch.manual_seed(14)
        rows = [
            ranker.Example("はし", "橋", "川の向こうへ渡るための", ("橋", "箸")),
            ranker.Example("はし", "箸", "食事に使う竹製の", ("橋", "箸")),
        ]
        vocab = ranker.Vocabulary.fit(rows * 2)
        encoded = [vocab.encode(row.input, row.left_context, row.candidates) for row in rows]
        packed = ranker.Batch.pack(encoded, CPU)
        model = ranker.ScratchRanker(len(vocab.chars))
        optimizer = torch.optim.AdamW(model.parameters(), lr=0.006)
        positives = torch.zeros((2, ranker.NBEST), dtype=torch.bool)
        positives[0, 0] = positives[1, 1] = True
        for _ in range(32):
            optimizer.zero_grad()
            logits = packed.dense(model(packed)) - ranker.rank_cost(CPU)
            ranker.list_loss(logits, positives).backward()
            optimizer.step()
        predict = ranker.Predictor(model, vocab, 1.0, CPU)
        for row in rows:
            self.assertEqual(predict.rerank(row.input, row.left_context, row.candidates)[0], row.output)

    def test_validation_counts_unreachable_gold_and_can_select_lattice_fallback(self):
        class PreferSecond(torch.nn.Module):
            def forward(self, batch):
                return batch.slots.remainder(ranker.NBEST).eq(1).float() * 2

        vocab = ranker.Vocabulary(ranker.SPECIALS)
        rows = [
            ranker.Example("はし", "箸", "", ("橋", "箸")),
            ranker.Example("あめ", "雨", "", ("飴",)),
            ranker.Example("ひび", "日々", "", ()),
        ]
        metrics = ranker.validate(PreferSecond(), vocab, rows, CPU, 8)
        self.assertEqual(metrics["count"], 3)
        self.assertEqual(metrics["oracle_acc_at_8"], 1 / 3)
        self.assertEqual(metrics["acc_at_1"], 1 / 3)
        self.assertEqual(metrics["lattice_acc_at_1"], 0)
        self.assertEqual(metrics["rank_prior"], 2)
        row = ranker.Example("はし", "橋", "", ("橋", "箸"))
        self.assertIsNone(ranker.validate(PreferSecond(), vocab, [row], CPU, 8)["rank_prior"])

    def test_official_eval_keeps_only_lattice_candidates_and_scores_exact_variants(self):
        class FakeLattice:
            def __init__(self, _binary, _dictionary):
                pass

            def __enter__(self):
                return self

            def __exit__(self, *_exc):
                pass

            def convert(self, _reading, _context):
                return ("abc", "選択")

        class PreferSecond(torch.nn.Module):
            def forward(self, batch):
                return batch.slots.remainder(ranker.NBEST).eq(1).float()

        items = [
            {"input": "せんたく", "context_text": "前の文", "expected_output": ["正答", "選択"]},
            {"input": "えーびーしー", "expected_output": ["ａｂｃ"]},
        ]
        predict = ranker.Predictor(PreferSecond(), ranker.Vocabulary(ranker.SPECIALS), 0.0, CPU)
        with tempfile.TemporaryDirectory() as directory:
            corpus = Path(directory) / "evaluation_items.json"
            corpus.write_text(json.dumps(items), encoding="utf-8")
            args = Namespace(suite="ajimee", ajimee_path=corpus, checkpoint=Path("best.pt"),
                             binary=Path("cli"), dict=Path("dict"), out=None)
            with patch.object(ranker, "Lattice", FakeLattice), patch.object(
                ranker.Predictor, "load", return_value=predict,
            ), redirect_stdout(io.StringIO()) as stdout:
                ranker.evaluate(args, CPU)
        report = json.loads(stdout.getvalue())["suites"]["ajimee"]
        self.assertEqual(report["overall"]["acc_at_1"], 0.5)
        self.assertEqual(report["overall"]["lattice"]["acc_at_1"], 0)
        self.assertEqual(report["overall"]["oracle_acc_at_8"], 0.5)
        for record in report["items"]:
            self.assertIn(record["prediction"], record["lattice_candidates"])
        self.assertEqual(ranker.training_positives(ranker.Example("よみ", "ａｂｃ", "", ("abc",))), (True,))

    def test_eval_records_loaded_parameters_corpus_hashes_and_metadata_policy(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            corpus = root / "evaluation_items.json"
            corpus.write_text('[{"input": "はし", "expected_output": ["橋"]}]\n', encoding="utf-8")
            checkpoint = root / "best.pt"
            model = ranker.ScratchRanker(len(ranker.SPECIALS))
            torch.save({
                "version": ranker.CHECKPOINT_VERSION, "state_dict": model.state_dict(),
                "vocab": list(ranker.SPECIALS), "rank_prior": None,
            }, checkpoint)
            args = Namespace(suite="all", ajimee_path=None, checkpoint=checkpoint,
                             binary=root / "cli", dict=root / "dict", out=root / "results.json")
            with patch.dict("os.environ", {"AJIMEE_BENCH_PATH": str(corpus)}), patch.object(
                ranker, "Lattice",
            ) as lattice, redirect_stdout(io.StringIO()):
                convert = lattice.return_value.__enter__.return_value.convert
                convert.return_value = ("橋", "箸")
                ranker.evaluate(args, CPU)

            report = json.loads(args.out.read_text(encoding="utf-8"))
            self.assertIs(report["config"]["send_metadata"], False)
            self.assertEqual(report["config"]["parameters"], sum(weight.numel() for weight in model.parameters()))
            for suite, path in (("ajimee", corpus), ("kotoha_hard", HARD_SUITE_PATH)):
                data = path.read_bytes()
                self.assertEqual(report["datasets"][suite], {
                    "path": str(path.resolve()), "sha256": hashlib.sha256(data).hexdigest(),
                    "items": len(json.loads(data)),
                })
            hard_items = report["suites"]["kotoha_hard"]["items"]
            self.assertTrue(any(item["history"] for item in hard_items))
            self.assertTrue(any(item["app_domain"] != "generic" for item in hard_items))
            self.assertEqual(convert.call_args_list[-len(hard_items):], [
                call(item["input"], item["context_text"]) for item in hard_items
            ])

    def test_jsonl_inference_accepts_supplied_candidates_without_subprocess(self):
        with tempfile.TemporaryDirectory() as directory:
            checkpoint = Path(directory) / "best.pt"
            model = ranker.ScratchRanker(len(ranker.SPECIALS))
            torch.save({
                "version": ranker.CHECKPOINT_VERSION, "state_dict": model.state_dict(),
                "vocab": list(ranker.SPECIALS), "rank_prior": None,
            }, checkpoint)
            args = Namespace(checkpoint=checkpoint, input="-", binary=None, dict=None)
            source = io.StringIO('{"id":1,"input":"はし","context":"食事","candidates":["橋","箸","橋"]}\n')
            with patch("sys.stdin", source), redirect_stdout(io.StringIO()) as output:
                ranker.infer(args, CPU)
            self.assertEqual(json.loads(output.getvalue()), {
                "id": 1, "output": "橋", "candidates": ["橋", "箸"], "lattice_output": "橋",
            })


if __name__ == "__main__":
    unittest.main()
