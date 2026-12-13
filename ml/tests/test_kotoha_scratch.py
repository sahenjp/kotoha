from __future__ import annotations

import ast
import json
import math
from itertools import islice
from pathlib import Path
import struct
import sys
import tempfile
import unittest
from unittest import mock

import numpy as np

ML_ROOT = Path(__file__).resolve().parents[1]
REPO_ROOT = ML_ROOT.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

try:
    import torch
except ImportError as error:
    raise unittest.SkipTest("from-scratch neural tests require PyTorch") from error

from ml.train.kotoha_bi_crf import (
    APP_TOKENS,
    BASE_TOKENS,
    EOS_ID,
    PAD_ID,
    UNK_ID,
    BiLatticeCRF,
    GGUF_MAGIC,
    GGUFTensorType,
    GGUFValueType,
    KotohaCharTokenizer,
    LiteConfig,
    deterministic_surface_hashes,
    dequantize_q8_0,
    export_lite_gguf,
    quantize_q8_0,
)
from ml.train.kotoha_charlm import (
    FusionParams,
    FwdConfig,
    KotohaCharLM,
    RevConfig,
    build_sft_example,
    collate_sft_examples,
    export_standard_gguf,
    fusion_loss,
)
from ml.train import modal_kotoha_scratch


def row(values, dtype=torch.long):
    return torch.tensor([values], dtype=dtype)


def tiny_tokenizer() -> KotohaCharTokenizer:
    return KotohaCharTokenizer.build_vocab_from_texts(
        ["アイウエ", "漢字", "hello", "前文"],
        max_vocab=320,
    )


def tiny_config(vocab_size: int) -> LiteConfig:
    return LiteConfig(
        vocab_size=vocab_size,
        d_model=32,
        n_layers=1,
        n_heads=2,
        d_ff=64,
        span_dim=24,
        trans_rank=8,
        surf_buckets=1024,
        surf_dim=32,
        pos_buckets=64,
    )


def make_four_char_dag() -> dict[str, torch.Tensor]:
    tokenizer = tiny_tokenizer()
    reading = "アイウエ"
    ids, _read_start, positions = tokenizer.encode_lite_input(reading, "前", "generic")
    length = len(reading)
    nodes = [
        (start, end)
        for start in range(length)
        for end in range(start + 1, min(length, start + 2) + 1)
    ]
    edges = [
        (src, dst)
        for src, (_start, end) in enumerate(nodes)
        for dst, (dst_start, _end) in enumerate(nodes)
        if end == dst_start
    ]
    gold_nodes = {nodes.index((0, 2)), nodes.index((2, 4))}
    gold_edge = (nodes.index((0, 2)), nodes.index((2, 4)))
    node_count = len(nodes)
    edge_count = len(edges)
    surfaces = [reading[start:end] for start, end in nodes]
    hashes = [deterministic_surface_hashes(surface, buckets=1024) for surface in surfaces]
    scalar = torch.zeros(1, node_count, 4)
    for index, (start, end) in enumerate(nodes):
        scalar[0, index, 0] = 500.0 + 100.0 * (end - start)
        scalar[0, index, 1] = float(end - start)
    return {
        "input_ids": row(ids),
        "attn_mask": row([True] * len(ids), torch.bool),
        "read_pos": row(positions),
        "node_start_char": row([start for start, _end in nodes]),
        "node_end_char": row([end for _start, end in nodes]),
        "node_valid": row([True] * node_count, torch.bool),
        "node_surf_h1": row([pair[0] for pair in hashes]),
        "node_surf_h2": row([pair[1] for pair in hashes]),
        "node_lid": row([index % 7 for index in range(node_count)]),
        "node_rid": row([index % 5 for index in range(node_count)]),
        "node_scalar_feats": scalar,
        "edge_src": row([src for src, _dst in edges]),
        "edge_dst": row([dst for _src, dst in edges]),
        "edge_valid": row([True] * edge_count, torch.bool),
        "edge_conn_cost": torch.zeros(1, edge_count),
        "gold_node_mask": row([index in gold_nodes for index in range(node_count)], torch.bool),
        "gold_edge_mask": row([edge == gold_edge for edge in edges], torch.bool),
    }


def tiny_model() -> BiLatticeCRF:
    torch.manual_seed(3407)
    return BiLatticeCRF(tiny_config(tiny_tokenizer().vocab_size))


def enumerated_paths(length: int, max_span: int = 2) -> list[list[tuple[int, int]]]:
    def extend(start: int) -> list[list[tuple[int, int]]]:
        if start == length:
            return [[]]
        paths: list[list[tuple[int, int]]] = []
        for end in range(start + 1, min(length, start + max_span) + 1):
            for tail in extend(end):
                paths.append([(start, end), *tail])
        return paths

    return extend(0)


def brute_force_logZ(output, nodes: list[tuple[int, int]], edges: list[tuple[int, int]], length: int) -> float:
    unary = output.unary[0].detach()
    trans = output.trans[0].detach()
    edge_index = {edge: index for index, edge in enumerate(edges)}
    scores = []
    for path in enumerated_paths(length):
        node_ids = [nodes.index(span) for span in path]
        score = sum(float(unary[node]) for node in node_ids)
        score += sum(
            float(trans[edge_index[(left, right)]])
            for left, right in zip(node_ids, node_ids[1:], strict=False)
        )
        scores.append(score)
    return float(torch.logsumexp(torch.tensor(scores), dim=0))


def read_gguf_string(data: bytes, offset: int) -> tuple[str, int]:
    size = struct.unpack_from("<Q", data, offset)[0]
    offset += 8
    return data[offset : offset + size].decode("utf-8"), offset + size


def skip_gguf_value(data: bytes, offset: int, value_type: int) -> int:
    scalar_sizes = {
        GGUFValueType.UINT8: 1,
        GGUFValueType.INT8: 1,
        GGUFValueType.UINT16: 2,
        GGUFValueType.INT16: 2,
        GGUFValueType.UINT32: 4,
        GGUFValueType.INT32: 4,
        GGUFValueType.FLOAT32: 4,
        GGUFValueType.BOOL: 1,
        GGUFValueType.UINT64: 8,
        GGUFValueType.INT64: 8,
        GGUFValueType.FLOAT64: 8,
    }
    if value_type in scalar_sizes:
        return offset + scalar_sizes[value_type]
    if value_type == GGUFValueType.STRING:
        size = struct.unpack_from("<Q", data, offset)[0]
        return offset + 8 + size
    if value_type == GGUFValueType.ARRAY:
        element_type, count = struct.unpack_from("<IQ", data, offset)
        offset += 12
        for _ in range(count):
            offset = skip_gguf_value(data, offset, element_type)
        return offset
    raise AssertionError(f"unknown GGUF value type {value_type}")


def parse_gguf(path: Path) -> dict:
    data = path.read_bytes()
    assert data[:4] == GGUF_MAGIC
    version = struct.unpack_from("<I", data, 4)[0]
    tensor_count, metadata_count = struct.unpack_from("<QQ", data, 8)
    offset = 24
    metadata_types = {}
    for _ in range(metadata_count):
        key, offset = read_gguf_string(data, offset)
        value_type = struct.unpack_from("<I", data, offset)[0]
        offset += 4
        metadata_types[key] = (value_type, offset)
        offset = skip_gguf_value(data, offset, value_type)
    tensors = {}
    for _ in range(tensor_count):
        name, offset = read_gguf_string(data, offset)
        dimension_count = struct.unpack_from("<I", data, offset)[0]
        offset += 4
        dims = struct.unpack_from("<" + "Q" * dimension_count, data, offset)
        offset += 8 * dimension_count
        tensor_type, tensor_offset = struct.unpack_from("<IQ", data, offset)
        offset += 12
        tensors[name] = {
            "dims": dims,
            "type": tensor_type,
            "offset": tensor_offset,
        }
    data_start = (offset + 31) // 32 * 32
    return {
        "data": data,
        "version": version,
        "tensor_count": tensor_count,
        "metadata_count": metadata_count,
        "metadata_types": metadata_types,
        "tensors": tensors,
        "header_end": offset,
        "data_start": data_start,
    }


class TokenizerAndHashTests(unittest.TestCase):
    def test_utf8_byte_fallback_roundtrip_has_zero_unk(self):
        tokenizer = tiny_tokenizer()
        text = "ア😀漢🫠"
        encoded = tokenizer.encode_text(text)
        self.assertNotIn(UNK_ID, encoded)
        self.assertEqual(tokenizer.decode_tokens(encoded), text)
        self.assertGreater(len(encoded), len(text))
        self.assertEqual(tokenizer.tokens[:5], ("[BOS]", "[SEP]", "[EOS]", "[PAD]", "[UNK]"))
        self.assertEqual(tokenizer.tokens[5:13], APP_TOKENS)
        self.assertEqual(tokenizer.tokens[13:269], tuple(f"<byte{index}>" for index in range(256)))
        self.assertEqual(len(BASE_TOKENS), 269)

    def test_lite_positions_are_exact_character_boundaries(self):
        tokenizer = tiny_tokenizer()
        reading = "ア😀イ"
        ids, read_start, positions = tokenizer.encode_lite_input(reading, "左", "browser")
        self.assertEqual(positions[0], read_start)
        self.assertEqual(len(positions), len(reading) + 1)
        cursor = read_start
        for index, char in enumerate(reading):
            self.assertEqual(positions[index], cursor)
            piece_length = 1 if char in tokenizer.token_to_id else len(char.encode("utf-8"))
            cursor += piece_length
        self.assertEqual(positions[-1], cursor)
        self.assertEqual(ids[positions[-1]], EOS_ID)
        self.assertEqual(ids[0], tokenizer.bos_id)
        self.assertEqual(ids[1], tokenizer.app_token_id("browser"))

    def test_tokenizer_json_roundtrip(self):
        tokenizer = tiny_tokenizer()
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "tokenizer.json"
            tokenizer.save(path)
            loaded = KotohaCharTokenizer.load(path)
        self.assertEqual(loaded.tokens, tokenizer.tokens)
        self.assertEqual(loaded.encode_text("ア漢😀"), tokenizer.encode_text("ア漢😀"))

    def test_deterministic_surface_hash_vectors(self):
        self.assertEqual(deterministic_surface_hashes("漢字"), (69118, 15651))
        self.assertEqual(deterministic_surface_hashes("hello"), (28799, 44706))
        self.assertEqual(deterministic_surface_hashes(""), (27596, 136372))
        self.assertEqual(deterministic_surface_hashes("漢字", buckets=97), (58, 73))


class BiLatticeCRFTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        old_threads = torch.get_num_threads()
        cls.addClassCleanup(torch.set_num_threads, old_threads)
        torch.set_num_threads(1)

    def test_forward_finite_and_loss_decreases_over_five_steps(self):
        dag = make_four_char_dag()
        model = tiny_model()
        optimizer = torch.optim.AdamW(model.parameters(), lr=2e-2)
        losses = []
        for _ in range(5):
            output = model(dag)
            optimizer.zero_grad(set_to_none=True)
            output.loss.backward()
            optimizer.step()
            losses.append(float(output.loss.detach()))
        self.assertTrue(all(math.isfinite(loss) for loss in losses))
        self.assertLess(losses[-1], losses[0], losses)
        output = model(dag)
        self.assertEqual(output.unary.shape, (1, 7))
        self.assertEqual(output.trans.shape, (1, 8))
        self.assertTrue(torch.isfinite(output.logZ).all())
        self.assertTrue(torch.isfinite(output.logZ_aug).all())
        self.assertTrue(torch.isfinite(output.score_gold).all())

    def test_logZ_matches_bruteforce_path_enumeration_exactly(self):
        dag = make_four_char_dag()
        model = tiny_model()
        output = model(dag)
        nodes = [(start, end) for start in range(4) for end in range(start + 1, min(4, start + 2) + 1)]
        edges = [
            (src, dst)
            for src, (_start, end) in enumerate(nodes)
            for dst, (dst_start, _end) in enumerate(nodes)
            if end == dst_start
        ]
        expected = brute_force_logZ(output, nodes, edges, 4)
        self.assertAlmostEqual(float(output.logZ[0].detach()), expected, places=5)

    def test_padded_batch_supports_heterogeneous_reading_lengths(self):
        def record(reading: str) -> dict:
            length = len(reading)
            nodes = []
            edges = []
            for start in range(length):
                for end in range(start + 1, min(length, start + 2) + 1):
                    nodes.append({
                        "start": start,
                        "end": end,
                        "surface": reading[start:end],
                        "lid": 1,
                        "rid": 2,
                        "cost": 500.0,
                        "gold": (start, end) == (0, length),
                    })
            for src, source in enumerate(nodes):
                for dst, target in enumerate(nodes):
                    if source["end"] == target["start"]:
                        edges.append({"src": src, "dst": dst, "cost": 0.0})
            return {"reading": reading, "output": reading, "nodes": nodes, "edges": edges}

        tokenizer = tiny_tokenizer()
        batch = modal_kotoha_scratch.collate_dag_records(
            [record("アイウエ"), record("アイ")],
            tokenizer,
        )
        self.assertTrue(torch.all(batch["input_ids"][~batch["attn_mask"]] == PAD_ID))
        model = tiny_model()
        output = model(batch)
        self.assertTrue(torch.isfinite(output.logZ).all())
        scores = model.score(batch)
        self.assertEqual(scores.read_lengths.tolist(), [4, 2])
        decoded = model.viterbi_decode(batch)
        self.assertEqual(decoded[0]["spans"][-1][1], 4)
        self.assertEqual(decoded[1]["spans"][-1][1], 2)

    def test_edge_free_single_node_lattice_has_valid_marginals(self):
        dag = make_four_char_dag()
        node_fields = (
            "node_start_char", "node_end_char", "node_valid", "node_surf_h1",
            "node_surf_h2", "node_lid", "node_rid", "gold_node_mask",
        )
        for name in node_fields:
            dag[name] = dag[name][:, :1]
        dag["node_scalar_feats"] = dag["node_scalar_feats"][:, :1, :]
        dag["node_start_char"].fill_(0)
        dag["node_end_char"].fill_(4)
        dag["node_valid"].fill_(True)
        dag["gold_node_mask"].fill_(True)
        for name in ("edge_src", "edge_dst", "edge_valid", "edge_conn_cost", "gold_edge_mask"):
            dag[name] = dag[name][:, :0]
        model = tiny_model()
        output = model(dag)
        marginals = model.forward_backward_marginals(dag)
        self.assertTrue(torch.isfinite(output.logZ).all())
        self.assertEqual(marginals.edge.shape, (1, 0))
        self.assertAlmostEqual(float(marginals.node.sum()), 1.0, places=5)

    def test_marginals_viterbi_and_pruned_kbest_are_consistent(self):
        dag = make_four_char_dag()
        model = tiny_model()
        marginals = model.forward_backward_marginals(dag, temperature=1.25)
        self.assertEqual(marginals.node.shape, (1, 7))
        self.assertEqual(marginals.edge.shape, (1, 8))
        self.assertTrue(torch.all(marginals.node >= 0))
        self.assertTrue(torch.all(marginals.edge >= 0))
        self.assertAlmostEqual(
            float(marginals.node.sum() - marginals.edge.sum()),
            1.0,
            places=4,
        )

        decoded = model.viterbi_decode(dag)[0]
        spans = decoded["spans"]
        self.assertEqual(spans[0][0], 0)
        self.assertEqual(spans[-1][1], 4)
        self.assertTrue(all(left[1] == right[0] for left, right in zip(spans, spans[1:], strict=False)))
        self.assertEqual(len(decoded["nodes"]), len(decoded["edges"]) + 1)

        kbest = model.pruned_kbest(dag, k=4, temp=1.25, threshold=-30.0)[0]
        self.assertGreaterEqual(len(kbest), 1)
        self.assertEqual(kbest[0]["nodes"], decoded["nodes"])
        self.assertLessEqual(kbest[0]["logprob"], 0.0)
        self.assertTrue(all(
            first["score"] >= second["score"]
            for first, second in zip(kbest, kbest[1:], strict=False)
        ))


class CharLMFusionTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        old_threads = torch.get_num_threads()
        cls.addClassCleanup(torch.set_num_threads, old_threads)
        torch.set_num_threads(1)

    def test_causal_sft_forward_and_backward(self):
        tokenizer = tiny_tokenizer()
        torch.manual_seed(7)
        model = KotohaCharLM(FwdConfig(
            vocab_size=tokenizer.vocab_size,
            d_model=32,
            n_layers=1,
            n_heads=2,
            d_ff=64,
        ))
        example = build_sft_example(tokenizer, "漢字", "前", "code", "fwd")
        input_ids, labels = example
        prompt_length = len(tokenizer.build_char_lm_prompt("前", "code"))
        self.assertEqual(labels[: prompt_length - 1], [-100] * (prompt_length - 1))
        self.assertNotIn(PAD_ID, input_ids)
        batched_ids, batched_labels, mask = collate_sft_examples([example])
        loss = model.sft_loss(batched_ids, batched_labels, mask)
        self.assertTrue(torch.isfinite(loss))
        loss.backward()
        self.assertIsNotNone(model.embed.weight.grad)
        reverse = build_sft_example(tokenizer, "漢字", "前", "code", "rev")
        forward_target = tokenizer.encode_text("漢字") + [EOS_ID]
        reverse_target = tokenizer.encode_text("字漢") + [EOS_ID]
        self.assertEqual(input_ids[-(len(forward_target) - 1):], forward_target[:-1])
        self.assertEqual(labels[-len(forward_target):], forward_target)
        self.assertEqual(reverse[0][-(len(reverse_target) - 1):], reverse_target[:-1])
        self.assertEqual(reverse[1][-len(reverse_target):], reverse_target)

    def test_fusion_loss_finite_and_gradient_flows(self):
        torch.manual_seed(3)
        crf = torch.tensor([[1.5, 0.2, -0.1], [0.1, 1.2, 0.0]], requires_grad=True)
        fwd = torch.tensor([[2.0, 0.1, -1.0], [-0.5, 2.0, 0.0]], requires_grad=True)
        rev = torch.tensor([[1.0, 0.3, -0.2], [0.2, 1.4, 0.0]], requires_grad=True)
        lengths = torch.tensor([[2.0, 2.0, 3.0], [2.0, 3.0, 2.0]])
        gold = torch.tensor([0, 1])
        params = FusionParams()
        loss = fusion_loss(crf, fwd, rev, lengths, gold, params)
        self.assertTrue(torch.isfinite(loss))
        loss.backward()
        self.assertIsNotNone(crf.grad)
        self.assertIsNotNone(fwd.grad)
        self.assertIsNotNone(rev.grad)
        self.assertIsNotNone(params.weights.grad)
        self.assertTrue(torch.isfinite(params.weights.grad).all())


class GGUFTests(unittest.TestCase):
    def test_q8_block_roundtrip_relative_error(self):
        rng = np.random.default_rng(3407)
        values = rng.normal(size=256).astype(np.float32)
        packed = quantize_q8_0(values)
        self.assertEqual(len(packed), 256 // 32 * 34)
        decoded = dequantize_q8_0(packed, 256)
        relative = np.linalg.norm(decoded - values) / np.linalg.norm(values)
        self.assertLess(float(relative), 0.01)

    def test_pure_writer_and_lite_export_roundtrip(self):
        tokenizer = tiny_tokenizer()
        model = tiny_model()
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "kotoha-lite.gguf"
            export_lite_gguf(model, tokenizer, path, q8_surf=True)
            parsed = parse_gguf(path)
        self.assertEqual(parsed["version"], 3)
        self.assertGreaterEqual(parsed["tensor_count"], 10)
        self.assertEqual(len(parsed["tensors"]), parsed["tensor_count"])
        self.assertEqual(parsed["data_start"] % 32, 0)
        self.assertEqual(len(parsed["data"]) % 32, 0)
        self.assertIn("general.alignment", parsed["metadata_types"])
        self.assertIn("lite.token_emb.weight", parsed["tensors"])
        self.assertIn("lite.surf_emb.weight", parsed["tensors"])
        surf = parsed["tensors"]["lite.surf_emb.weight"]
        self.assertEqual(surf["type"], GGUFTensorType.Q8_0)
        element_count = math.prod(surf["dims"])
        byte_count = element_count // 32 * 34
        start = parsed["data_start"] + surf["offset"]
        packed = parsed["data"][start : start + byte_count]
        decoded = dequantize_q8_0(packed, element_count)
        original = model.surf_emb.weight.detach().cpu().numpy().reshape(-1)
        relative = np.linalg.norm(decoded - original) / np.linalg.norm(original)
        self.assertLess(float(relative), 0.01)

    def test_standard_export_contains_all_weight_namespaces(self):
        tokenizer = tiny_tokenizer()
        lite = tiny_model()
        fwd = KotohaCharLM(FwdConfig(vocab_size=tokenizer.vocab_size, d_model=32, n_layers=1, n_heads=2, d_ff=64))
        rev = KotohaCharLM(RevConfig(vocab_size=tokenizer.vocab_size, d_model=32, n_layers=1, n_heads=2, d_ff=64))
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "kotoha-standard.gguf"
            export_standard_gguf(lite, fwd, rev, FusionParams(), tokenizer, path)
            parsed = parse_gguf(path)
        for prefix in ("lite.", "fwd.", "rev."):
            self.assertTrue(any(name.startswith(prefix) for name in parsed["tensors"]), prefix)
        self.assertIn("fusion.weights", parsed["tensors"])
        self.assertEqual(parsed["tensors"]["fusion.weights"]["type"], GGUFTensorType.F32)


def make_gold_id_schema_record() -> dict:
    return {
        "reading": "あい",
        "input": "あい",
        "output": "アイ",
        "left_context": "前",
        "app_domain": "generic",
        "gold_node_ids": [0, 1],
        "nodes": [
            {
                "start_char": 0,
                "end_char": 1,
                "surface": "ア",
                "lid": 1,
                "rid": 1,
                "word_cost": 100,
                "prefix_cost": 2,
                "suffix_cost": 3,
                "is_unknown": False,
            },
            {
                "start_char": 1,
                "end_char": 2,
                "surface": "イ",
                "lid": 1,
                "rid": 1,
                "word_cost": 200,
                "prefix_cost": 4,
                "suffix_cost": 5,
                "is_unknown": True,
            },
            {
                "start_char": 0,
                "end_char": 2,
                "surface": "A",
                "lid": 1,
                "rid": 1,
                "word_cost": 500,
                "prefix_cost": 0,
                "suffix_cost": 0,
                "is_unknown": False,
            },
        ],
        "edges": [
            {"src": 0, "dst": 1, "conn_cost": 7},
            {"src": 0, "dst": 2, "conn_cost": 11},
        ],
    }


class SchemaAndScalingTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        old_threads = torch.get_num_threads()
        cls.addClassCleanup(torch.set_num_threads, old_threads)
        torch.set_num_threads(1)

    def test_gold_node_ids_costs_and_schema_flags_collate(self):
        tokenizer = tiny_tokenizer()
        batch = modal_kotoha_scratch.collate_dag_records(
            [make_gold_id_schema_record()],
            tokenizer,
        )
        scalar = batch["node_scalar_feats"][0]
        self.assertEqual(scalar[0].tolist(), [105.0, 0.0, 1.0 / 16.0, 0.0])
        self.assertEqual(scalar[1].tolist(), [209.0, 1.0, 1.0 / 16.0, 0.0])
        self.assertEqual(scalar[2].tolist(), [500.0, 0.0, 2.0 / 16.0, 1.0])
        self.assertEqual(batch["gold_node_mask"][0].tolist(), [True, True, False])
        self.assertEqual(batch["gold_edge_mask"][0].tolist(), [True, False])
        self.assertEqual(batch["edge_conn_cost"][0].tolist(), [7.0, 11.0])
        self.assertEqual(
            modal_kotoha_scratch.lattice_reading_for_model({"reading": "あい"}),
            "アイ",
        )
        combining = "わ\u3099"
        self.assertEqual(
            modal_kotoha_scratch.lattice_reading_for_model({"reading": combining}),
            combining,
        )

    def test_run_kotoha_dag_parallel_stub_schema_and_filtering(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            log_path = root / "argv.jsonl"
            binary = root / "stub_kotoha_cli.py"
            binary.write_text(
                "#!/usr/bin/env python3\n"
                "import json, sys\n"
                f"log_path = {str(log_path)!r}\n"
                "lines = sys.stdin.read().splitlines()\n"
                "with open(log_path, 'a', encoding='utf-8') as log:\n"
                "    log.write(json.dumps({'argv': sys.argv[1:], 'stdin': lines}, ensure_ascii=False) + '\\n')\n"
                "for line in lines:\n"
                "    row = json.loads(line)\n"
                "    if row.get('input') == 'skip':\n"
                "        print(json.dumps({'reading': 'skip', 'gold_node_ids': None, 'nodes': [], 'edges': []}))\n"
                "    else:\n"
                "        print(json.dumps({\n"
                "            'reading': 'あい',\n"
                "            'gold_node_ids': [0, 1],\n"
                "            'nodes': [\n"
                "                {'start_char': 0, 'end_char': 1, 'surface': 'ア'},\n"
                "                {'start_char': 1, 'end_char': 2, 'surface': 'イ'},\n"
                "            ],\n"
                "            'edges': [{'src': 0, 'dst': 1, 'conn_cost': 0}],\n"
                "        }, ensure_ascii=False))\n",
                encoding="utf-8",
            )
            binary.chmod(0o755)
            rows = [
                {"input": "あい", "output": "アイ", "left_context": "前", "app_domain": "generic"},
                {"input": "skip", "output": " skip ", "left_context": "", "app_domain": "generic"},
            ]
            out_path = root / "dags.jsonl"
            modal_kotoha_scratch.run_kotoha_dag(
                rows,
                out_path,
                binary=str(binary),
                dict_path="unused.kdict",
                workers=2,
                chunk_size=1,
            )
            emitted = [json.loads(line) for line in out_path.read_text(encoding="utf-8").splitlines()]
            self.assertEqual(len(emitted), 1)
            self.assertEqual(emitted[0]["gold_node_ids"], [0, 1])
            self.assertIn("nodes", emitted[0])
            self.assertIn("edges", emitted[0])
            logs = [json.loads(line) for line in log_path.read_text(encoding="utf-8").splitlines()]
            self.assertEqual(len(logs), 2)
            self.assertIn("--max-nodes", logs[0]["argv"])
            self.assertIn("180", logs[0]["argv"])
            self.assertIn("--max-slack", logs[0]["argv"])
            self.assertIn("12000", logs[0]["argv"])
            requests = [json.loads(line) for entry in logs for line in entry["stdin"]]
            first_request = next(request for request in requests if request["input"] == "あい")
            self.assertEqual(first_request["targets"], ["アイ"])
            self.assertEqual(first_request["context"], "前")
            target_request = modal_kotoha_scratch._dag_request_row({"input": "x", "target": "Y"})
            self.assertNotIn("target", target_request)
            self.assertEqual(target_request["targets"], ["Y"])

    def test_run_kotoha_dag_eval_requests_exclude_gold_targets(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            binary = root / "fake-kotoha-cli"
            log_path = root / "cli-log.jsonl"
            binary.write_text(
                "#!/usr/bin/env python3\n"
                "import json, sys\n"
                f"log_path = {str(log_path)!r}\n"
                "lines = sys.stdin.read().splitlines()\n"
                "with open(log_path, 'w', encoding='utf-8') as log:\n"
                "    log.write(json.dumps({'argv': sys.argv[1:], 'stdin': lines}, ensure_ascii=False) + '\\n')\n"
                "for line in lines:\n"
                "    row = json.loads(line)\n"
                "    print(json.dumps({\n"
                "        'reading': row['input'],\n"
                "        'nodes': [\n"
                "            {'start_char': 0, 'end_char': 1, 'surface': 'ア'},\n"
                "            {'start_char': 1, 'end_char': 2, 'surface': 'イ'},\n"
                "        ],\n"
                "        'edges': [{'src': 0, 'dst': 1, 'conn_cost': 0}],\n"
                "    }, ensure_ascii=False))\n",
                encoding="utf-8",
            )
            binary.chmod(0o755)
            rows = [
                {"input": "あい", "output": "アイ", "left_context": "前", "app_domain": "generic"},
                {"input": "かな", "output": "カナ", "left_context": "", "app_domain": "chat"},
            ]
            out_path = root / "eval-dags.jsonl"
            modal_kotoha_scratch.run_kotoha_dag(
                rows,
                out_path,
                binary=str(binary),
                dict_path="unused.kdict",
                workers=1,
                chunk_size=2,
                drop_invalid=False,
                include_targets=False,
            )
            log = json.loads(log_path.read_text(encoding="utf-8").splitlines()[0])
            requests = [json.loads(line) for line in log["stdin"]]
            self.assertEqual(len(requests), 2)
            for request in requests:
                self.assertEqual(set(request), {"input", "context", "app_domain"})
                self.assertNotIn("targets", request)
                self.assertNotIn("expected", request)
                self.assertNotIn("expected_output", request)
            emitted = [json.loads(line) for line in out_path.read_text(encoding="utf-8").splitlines()]
            self.assertEqual([row["output"] for row in emitted], ["アイ", "カナ"])
            self.assertEqual(emitted[0]["app_domain"], "generic")
            self.assertEqual(emitted[1]["app_domain"], "chat")

    def test_iter_shuffled_jsonl_batches_streams_multi_epoch_deterministically(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "rows.jsonl"
            path.write_text(
                "".join(json.dumps({"id": index}) + "\n" for index in range(7)),
                encoding="utf-8",
            )

            def take_batches(count):
                return [
                    [row["id"] for row in batch]
                    for batch in islice(
                        modal_kotoha_scratch.iter_shuffled_jsonl_batches(
                            path,
                            batch_size=3,
                            buffer_size=4,
                            seed=19,
                        ),
                        count,
                    )
                ]

            first = take_batches(4)
            second = take_batches(4)
            self.assertEqual(first, second)
            self.assertTrue(all(len(batch) == 3 for batch in first))
            flat = [item for batch in first for item in batch]
            self.assertEqual(len(flat), 12)
            self.assertLess(len(set(flat)), len(flat))

            consumed = []

            def tracked_read_jsonl(_path):
                for index in range(7):
                    consumed.append(index)
                    yield {"id": index}

            with mock.patch.object(
                modal_kotoha_scratch,
                "_read_jsonl",
                side_effect=tracked_read_jsonl,
            ):
                batch = next(modal_kotoha_scratch.iter_shuffled_jsonl_batches(
                    path,
                    batch_size=3,
                    buffer_size=4,
                    seed=19,
                ))
            self.assertEqual(len(batch), 3)
            self.assertLess(len(consumed), 7)

    def test_semi_markov_logZ_casts_bf16_to_float32_with_gradients(self):
        unary = torch.tensor([[1.0, 0.5]], dtype=torch.bfloat16, requires_grad=True)
        trans = torch.zeros((1, 1), dtype=torch.bfloat16, requires_grad=True)
        node_start = torch.tensor([[0, 1]])
        node_end = torch.tensor([[1, 2]])
        node_valid = torch.ones((1, 2), dtype=torch.bool)
        edge_src = torch.tensor([[0]])
        edge_dst = torch.tensor([[1]])
        edge_valid = torch.ones((1, 1), dtype=torch.bool)
        log_z = BiLatticeCRF.semi_markov_logZ(
            unary,
            trans,
            node_start,
            node_end,
            node_valid,
            edge_src,
            edge_dst,
            edge_valid,
            2,
        )
        self.assertEqual(log_z.dtype, torch.float32)
        self.assertTrue(torch.isfinite(log_z).all())
        log_z.sum().backward()
        self.assertIsNotNone(unary.grad)
        self.assertIsNotNone(trans.grad)
        self.assertTrue(torch.isfinite(unary.grad.float()).all())
        self.assertTrue(torch.isfinite(trans.grad.float()).all())

    def test_fusion_loss_reduction_is_float32_for_bf16_inputs(self):
        shape = (2, 3)
        loss = fusion_loss(
            torch.randn(shape, dtype=torch.bfloat16),
            torch.randn(shape, dtype=torch.bfloat16),
            torch.randn(shape, dtype=torch.bfloat16),
            torch.full(shape, 2.0, dtype=torch.bfloat16),
            torch.zeros(shape[0], dtype=torch.long),
            FusionParams(),
        )
        self.assertEqual(loss.dtype, torch.float32)
        self.assertTrue(torch.isfinite(loss))

    def test_batched_charlm_logprobs_match_sequential_scores(self):
        tokenizer = tiny_tokenizer()
        torch.manual_seed(7)
        model = KotohaCharLM(FwdConfig(
            vocab_size=tokenizer.vocab_size,
            d_model=32,
            n_layers=1,
            n_heads=2,
            d_ff=64,
        ))
        surfaces = ["漢字", "ア", "hello", "漢"]
        device = torch.device("cpu")
        batched = modal_kotoha_scratch.charlm_sequence_logprobs(
            model,
            tokenizer,
            surfaces,
            "前",
            "code",
            "fwd",
            device,
        )
        sequential = torch.tensor([
            modal_kotoha_scratch.charlm_sequence_logprob(
                model, tokenizer, surface, "前", "code", "fwd", device,
            )
            for surface in surfaces
        ])
        self.assertTrue(torch.allclose(batched, sequential, atol=1e-4, rtol=0.0))

    def test_cosine_warmup_schedule_reaches_peak_and_decays_to_floor(self):
        total = 100
        self.assertAlmostEqual(modal_kotoha_scratch.cosine_warmup_lr(0, total, 2.0), 0.4)
        self.assertAlmostEqual(modal_kotoha_scratch.cosine_warmup_lr(4, total, 2.0), 2.0)
        self.assertAlmostEqual(modal_kotoha_scratch.cosine_warmup_lr(99, total, 2.0), 0.1)
        curve = [
            modal_kotoha_scratch.cosine_warmup_multiplier(step, total)
            for step in range(4, total)
        ]
        self.assertTrue(all(
            first >= second - 1e-12
            for first, second in zip(curve, curve[1:], strict=False)
        ))
        self.assertGreater(curve[1], curve[-1])

    def test_full_preset_uses_a100_scale_and_stage_batches(self):
        full = modal_kotoha_scratch.PRESETS["full"]
        self.assertEqual(full["shards"], 16)
        self.assertEqual(full["max_rows"], 500000)
        self.assertEqual(full["lite_batch"], 48)
        self.assertEqual(full["charlm_batch"], 96)
        self.assertEqual(full["fusion_batch"], 8)
        self.assertEqual(full["lite_steps"], 16000)
        self.assertEqual(full["charlm_steps"], 20000)
        self.assertEqual(full["fusion_steps"], 2000)
        self.assertEqual(full["workers"], 8)
        self.assertEqual(modal_kotoha_scratch.stage_batch_size(full, "lite"), 48)
        smoke = modal_kotoha_scratch.PRESETS["smoke"]
        self.assertEqual(modal_kotoha_scratch.stage_batch_size(smoke, "charlm"), 2)

    def test_eval_preserves_model_order_when_reference_is_second(self):
        lite = mock.Mock()
        lite.pruned_kbest.return_value = [[
            {"nodes": [2], "edges": []},
            {"nodes": [0, 1], "edges": [0]},
        ]]
        rows = modal_kotoha_scratch.extract_fusion_candidate_rows(
            [make_gold_id_schema_record()], lite, tiny_tokenizer(), torch.device("cpu"),
            include_gold=False, require_reference=False,
        )
        self.assertEqual([c["surface"] for c in rows[0]["candidates"]], ["A", "アイ"])

    def test_fusion_batch_uses_gold_ids_and_live_batched_gradients(self):
        record = make_gold_id_schema_record()
        record["nodes"][2]["surface"] = "亜"
        tokenizer = tiny_tokenizer()
        torch.manual_seed(11)
        lite_config = tiny_config(tokenizer.vocab_size)
        lite = BiLatticeCRF(lite_config)
        fwd = KotohaCharLM(FwdConfig(
            vocab_size=tokenizer.vocab_size,
            d_model=32,
            n_layers=1,
            n_heads=2,
            d_ff=64,
        ))
        rev = KotohaCharLM(RevConfig(
            vocab_size=tokenizer.vocab_size,
            d_model=32,
            n_layers=1,
            n_heads=2,
            d_ff=64,
        ))
        device = torch.device("cpu")
        rows = modal_kotoha_scratch.extract_fusion_candidate_rows(
            [record], lite, tokenizer, device, k=4,
        )
        self.assertEqual(len(rows), 1)
        self.assertEqual(rows[0]["candidates"][0]["nodes"], (0, 1))
        fusion_batch = modal_kotoha_scratch.build_fusion_batch(
            [record],
            lite,
            fwd,
            rev,
            tokenizer,
            device,
            k=4,
            candidate_rows=rows,
            grad_enabled=True,
        )
        self.assertIsNotNone(fusion_batch)
        crf, fwd_scores, rev_scores, lengths, gold = fusion_batch
        self.assertEqual(crf.shape, (1, 2))
        self.assertEqual(fwd_scores.shape, (1, 2))
        self.assertEqual(rev_scores.shape, (1, 2))
        self.assertEqual(lengths.shape, (1, 2))
        self.assertEqual(gold.tolist(), [0])
        params = FusionParams()
        loss = fusion_loss(crf, fwd_scores, rev_scores, lengths, gold, params)
        loss.backward()
        self.assertIsNotNone(fwd.lm_head.weight.grad)
        self.assertIsNotNone(rev.lm_head.weight.grad)
        self.assertIsNotNone(params.weights.grad)


class ModalContractTests(unittest.TestCase):
    def test_modal_orchestrator_has_no_persistent_volume_api(self):
        source_path = ML_ROOT / "train" / "modal_kotoha_scratch.py"
        source = source_path.read_text(encoding="utf-8")
        forbidden = "modal" + ".Volume"
        self.assertNotIn(forbidden, source)
        self.assertIn("cargo build --release --no-default-features -p kotoha-cli", source)
        for function_name in ("train_a100_80", "train_a100_40", "train_l40s"):
            self.assertIn(f'name="{function_name}"', source)
        tree = ast.parse(source)
        offenders = [
            node for node in ast.walk(tree)
            if isinstance(node, ast.Attribute)
            and node.attr == "Volume"
            and isinstance(node.value, ast.Name)
            and node.value.id == "modal"
        ]
        self.assertEqual(offenders, [])

    def test_modal_dry_run(self):
        argv = [
            "--preset", "smoke",
            "--stage", "lite",
            "--gpu", "L40S",
            "--out-dir", str(ML_ROOT / "out" / "dry-run"),
            "--dry-run",
        ]
        from io import StringIO
        stdout = sys.stdout
        stream = StringIO()
        try:
            sys.stdout = stream
            code = modal_kotoha_scratch.main(argv)
        finally:
            sys.stdout = stdout
        self.assertEqual(code, 0)
        plan = json.loads(stream.getvalue())
        self.assertEqual(plan["gpu"], "L40S")
        self.assertEqual(plan["stage"], "lite")
        self.assertEqual(plan["modal"]["persistent_storage"], "none")
        self.assertIn("--no-default-features", plan["modal"]["crate_build"])
        self.assertEqual(plan["http"]["accept_encoding"], "identity")
        self.assertIn("remote_gen", plan["modal"]["artifact_stream"])

    def test_banned_payload_is_recursive_and_containment_filter_is_strict(self):
        payload = json.dumps({
            "count": 2,
            "ajimee": ["ＹＯＭＩ"],
            "kotoha_hard": {"items": ["カタカナ"]},
        }, ensure_ascii=False).encode("utf-8")
        banned = modal_kotoha_scratch.load_banned_payload(payload)
        self.assertEqual(banned, {"yomi", "カタカナ"})
        leak = modal_kotoha_scratch.HarvestLeakFilter(banned)
        self.assertTrue(leak.is_contaminated("yomi", " unrelated"))
        self.assertTrue(leak.is_contaminated(" unrelated", "xxカタカナxx"))
        self.assertFalse(leak.is_contaminated("アイウ", " ordinary"))

    def test_artifact_stream_roundtrip_sha256(self):
        with tempfile.TemporaryDirectory() as source_dir, tempfile.TemporaryDirectory() as out_dir:
            source = Path(source_dir)
            payload = np.arange(128, dtype=np.float32).tobytes() * 3
            artifact = source / "kotoha-lite.gguf"
            artifact.write_bytes(payload)
            (source / "metrics.json").write_text(json.dumps({"ok": True}), encoding="utf-8")
            result = modal_kotoha_scratch.consume_artifact_stream(
                modal_kotoha_scratch.collect_artifacts(source),
                out_dir,
            )
            written = Path(result["files"]["kotoha_lite"])
            self.assertEqual(written.read_bytes(), payload)
            self.assertTrue(result["metrics"]["ok"])


if __name__ == "__main__":
    unittest.main()
