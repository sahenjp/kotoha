import argparse
from contextlib import redirect_stderr, redirect_stdout
import hashlib
import io
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import Mock, call, patch

try:
    import torch
except ImportError as error:
    raise unittest.SkipTest("scratch converter tests require PyTorch") from error

from ml.bench.datasets import load_kotoha_hard
from ml.train import scratch_converter as converter


class ScratchConverterTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        old_threads = torch.get_num_threads()
        cls.addClassCleanup(torch.set_num_threads, old_threads)
        torch.set_num_threads(1)

    def test_alignment_and_render_round_trip(self):
        for reading, surface in [
            ("カンジヲヨム。", "漢字を読む。"),
            ("トーキョーニイク、スーパー。", "東京に行く、スーパー。"),
            ("アイ", "愛する"),
            ("エーアイ、アイ", "AI、愛"),
            ("「アメ、アメ」", "「飴、雨」"),
        ]:
            with self.subTest(reading=reading):
                labels = converter.align(reading, surface)
                self.assertEqual(len(labels), len(reading))
                self.assertEqual(converter.render(reading, labels), surface)
        self.assertIsNone(converter.align("アン、", "案"))
        self.assertIsNone(converter.align("ア", "あいうえ"))
        self.assertEqual(converter.render("「。、」", [converter.BLANK] * 4), "「。、」")

    def test_split_groups_reading_and_excludes_held_out_outputs(self):
        rows = [
            converter.Example("アホウ", "阿呆"),
            converter.Example("アホウ", "あほう", "前の文"),
            converter.Example("アホー", "阿呆"),
            converter.Example("ハト", "鳩"),
            converter.Example("ネコ", "猫"),
        ]
        training, validation = converter.split(rows, seed=3, fraction=0.4)
        self.assertEqual((training, validation), converter.split(rows, seed=3, fraction=0.4))
        self.assertTrue(set(row.reading for row in training).isdisjoint(row.reading for row in validation))
        self.assertTrue(set(row.output for row in training).isdisjoint(row.output for row in validation))

    def test_forward_padding_does_not_affect_predictions(self):
        torch.manual_seed(7)
        cpu = torch.device("cpu")
        model = converter.ScratchConverter(20, 12).eval()
        short = [converter.TARGET, 8, 9, converter.END]
        long = [10, 11, converter.TARGET, 12, 13, 14, converter.END]
        with torch.inference_mode():
            single = model(*converter.pack([short], [2], cpu))
            batched = model(*converter.pack([short, long], [2, 3], cpu))
        torch.testing.assert_close(single, batched[:2], atol=1e-6, rtol=1e-5)

    def test_dictionary_candidates_use_tag_scores_rank_and_fallbacks(self):
        class FixedTagger(torch.nn.Module):
            def forward(self, tokens, positions):
                logits = torch.tensor([
                    [6, 0, -2, 1, 4, 3.5],
                    [0, 0, 4, 0, 0, 0],
                    [4, 0, 0, 0, 0, 0],
                ])
                return logits.repeat(positions.numel() // 3, 1)

        vocab = converter.Vocabulary(converter.INPUT_SPECIALS, (*converter.OUTPUT_SPECIALS, "橋", "箸", "端"))
        predictor = converter.Predictor(FixedTagger(), vocab, torch.device("cpu"))
        lattice = Mock()
        lattice.convert.side_effect = [
            ("橋、", "箸、"),     # Tag evidence outweighs Mozc's rank.
            ("嘴、", "橋、"),     # An unseen label still has a cost.
            ("端、", "箸、"),     # The rank prior outweighs a small tag score difference.
            ("箸", "橋、"),       # An impossible candidate cannot beat an aligned one.
            ("箸", "橋"),         # All impossible: keep Mozc's first candidate.
            (),                  # No candidates: use the direct tagger.
        ]
        pairs = [("はし、", "食事")] * 6
        self.assertEqual(predictor.convert(pairs, lattice), ["箸、", "橋、", "端、", "橋、", "箸", "ハ、"])
        self.assertEqual(lattice.convert.call_args_list, [call("はし、", "食事")] * 6)

    def test_train_infer_and_eval_cli(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            source = root / "train.jsonl"
            official = root / "evaluation_items.json"
            official.write_text(json.dumps([{
                "index": 1, "input": "まぼろしはいいにおいがする",
                "expected_output": ["幻はいい匂いがする"],
            }], ensure_ascii=False), encoding="utf-8")
            rows = [
                {"input": "アカ", "output": "赤", "left_context": "色は"},
                {"input": "アオ", "output": "青", "left_context": "色は"},
                {"input": "シロ", "output": "白", "left_context": "色は"},
                {"input": "シロ", "output": "城", "left_context": "山の上に"},
                {"input": "クロ", "output": "黒", "left_context": "色は"},
                {"input": "あか", "output": "赤", "left_context": "色は"},
                {"input": "ﾏﾎﾞﾛｼﾊｲｲﾆｵｲｶﾞｽﾙ", "output": "漏洩"},
                {"input": "ナントカ", "output": "別文", "left_context": "幻はいい匂いがする"},
                {"input": load_kotoha_hard()[0].input, "output": "漏洩"},
            ]
            source.write_text("".join(json.dumps(row, ensure_ascii=False) + "\n" for row in rows),
                              encoding="utf-8")
            args = argparse.Namespace(banned=None, ajimee_path=official, input=[source], max_rows=20)
            with redirect_stderr(io.StringIO()):
                retained = converter.prepare(args)
            self.assertEqual([row.output for row in retained], ["赤", "青", "白", "城", "黒"])
            train_rows, held_out = converter.split(retained, seed=3407, fraction=0.25)
            stderr = io.StringIO()
            with redirect_stderr(stderr):
                self.run_cli("train", "--input", source, "--out-dir", root,
                             "--ajimee-path", official, "--device", "cpu", "--threads", 1,
                             "--epochs", 12, "--batch-size", 4, "--val-fraction", 0.25)
            events = [json.loads(line) for line in stderr.getvalue().splitlines()]
            self.assertEqual(events[1]["train_rows"], 4)
            self.assertEqual(events[1]["validation_rows"], 1)
            self.assertLess(events[1]["parameters"], 10_000_000)
            self.assertLess(events[-2]["train_loss"], events[2]["train_loss"])
            checkpoint = root / "best.pt"
            saved = torch.load(checkpoint, weights_only=True)
            self.assertNotIn(held_out[0].output, saved["labels"])
            self.assertEqual(saved["validation"]["count"], 1)

            query = root / "query.jsonl"
            examples = [{"input": row.reading, "left_context": row.context, "id": idx}
                        for idx, row in enumerate(train_rows)]
            examples.append({"input": "", "id": len(train_rows)})
            query.write_text("".join(json.dumps(row, ensure_ascii=False) + "\n" for row in examples),
                             encoding="utf-8")
            output = self.run_cli("infer", "--checkpoint", checkpoint, "--input", query, "--batch-size", 4)
            generated = [json.loads(line) for line in output.splitlines()]
            self.assertEqual([item["id"] for item in generated], list(range(len(examples))))
            self.assertEqual([item["output"] for item in generated], [row.output for row in train_rows] + [""])

            report = json.loads(self.run_cli("eval", "--checkpoint", checkpoint, "--ajimee-path", official))
            self.assertEqual(report["config"]["device"], "cpu")
            self.assertEqual(report["config"]["nbest"], 0)
            self.assertIs(report["config"]["send_metadata"], False)
            self.assertEqual(report["config"]["parameters"], saved["parameters"])
            self.assertEqual(report["datasets"]["ajimee"]["sha256"], hashlib.sha256(official.read_bytes()).hexdigest())
            self.assertEqual(report["suites"]["ajimee"]["overall"]["count"], 1)
            self.assertEqual(report["suites"]["kotoha_hard"]["overall"]["count"], len(load_kotoha_hard()))
            self.assertIn("cer", report["suites"]["ajimee"]["overall"])

    def run_cli(self, *args):
        stdout = io.StringIO()
        with patch("sys.argv", ["scratch_converter", *map(str, args)]), redirect_stdout(stdout):
            converter.main()
        return stdout.getvalue()


if __name__ == "__main__":
    unittest.main()
