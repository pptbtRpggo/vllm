# SPDX-License-Identifier: Apache-2.0
import hashlib
import json
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace

from vllm.distributed.hetero_pp.edge_resource import EdgeStage
from vllm.distributed.hetero_pp.stage_ssd import PageStore


class TestEdgeResource(unittest.TestCase):
    def test_capacity_and_shape_dependent_costs(self):
        path = (
            Path(__file__).resolve().parents[3]
            / "examples/online_serving/hetero_pp/edge_pp4.json"
        )
        sha = hashlib.sha256(path.read_bytes()).hexdigest()
        model = SimpleNamespace(
            hidden_size=4096,
            intermediate_size=11008,
            vocab_size=32016,
            num_hidden_layers=32,
            num_attention_heads=32,
            num_key_value_heads=32,
            tie_word_embeddings=False,
        )
        cfg = SimpleNamespace(
            model_config=SimpleNamespace(hf_config=model, dtype="torch.float16"),
            parallel_config=SimpleNamespace(
                pipeline_parallel_size=4, tensor_parallel_size=1
            ),
            cache_config=SimpleNamespace(block_size=128),
        )
        edges = [EdgeStage.load(path, sha, r, cfg, 16 * 2**20) for r in range(4)]
        self.assertEqual([e.resident_pages for e in edges], [44, 208, 49, 44])
        with self.assertRaisesRegex(ValueError, "hash"):
            EdgeStage.load(path, "wrong", 0, cfg, 16 * 2**20)
        for edge in edges:
            compute, dram = edge.service({"r": (148, 1)})
            self.assertGreater(dram, compute)
            compute, dram = edge.service({"r": (0, 1024)})
            self.assertGreater(compute, dram)

    def test_flash_service_and_quota_reuse(self):
        class Log:
            def __init__(self):
                self.rows = []

            def write(self, line):
                self.rows.append(json.loads(line))

        with tempfile.TemporaryDirectory() as tmp:
            log = Log()
            with PageStore(
                Path(tmp),
                4096,
                409600,
                write_bps=409600,
                direct=False,
                trace=log,
                max_bytes=4096,
            ) as store:
                slot = store.put(b"k" * 4096)
                with self.assertRaisesRegex(OSError, "quota"):
                    store.put(b"x" * 4096)
                self.assertEqual(store.get(slot).result(), b"k" * 4096)
                self.assertEqual(store.put(b"j" * 4096, slot=slot), slot)
                self.assertEqual(store.get(slot).result(), b"j" * 4096)
                store.free.append(slot)
                self.assertEqual(store.put(b"z" * 4096), slot)
            services = [r for r in log.rows if r["op"] == "edge_io"]
            self.assertEqual(
                [r["direction"] for r in services],
                ["write", "read", "write", "read", "write"],
            )
            self.assertTrue(all(r["elapsed_ns"] >= 10_000_000 for r in services))
