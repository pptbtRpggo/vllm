# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
import mmap
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import torch


class TestStageSSD(unittest.TestCase):
    def test_single_io_mapping_preserves_queued_read_results(self):
        from vllm.distributed.hetero_pp.stage_ssd import PageStore

        with tempfile.TemporaryDirectory() as tmp:
            with patch.object(mmap, "mmap", wraps=mmap.mmap) as mappings:
                with PageStore(Path(tmp), 65, 0, direct=False) as store:
                    a = store.put(b"a" * 65)
                    b = store.put(b"b" * 65)
                    first = store.get(a)
                    second = store.get(b)
                    store.put(b"c" * 65, slot=a)
                    last = store.get(a)
                self.assertEqual(mappings.call_count, 1)
            self.assertEqual(first.result(), b"a" * 65)
            self.assertEqual(second.result(), b"b" * 65)
            self.assertEqual(last.result(), b"c" * 65)

    def test_pressure_restores_only_this_stages_k_and_v(self):
        from vllm.distributed.hetero_pp.stage_ssd import PageStore, StagePager

        with tempfile.TemporaryDirectory() as tmp:
            # Slot zero is reserved. Each page covers K and V of BOTH local layers.
            tensors = [torch.zeros(3, 8, dtype=torch.int32) for _ in range(4)]
            with PageStore(Path(tmp), 128, 0, direct=False) as store:
                pager = StagePager(tensors, 2, store)
                rows = pager.prepare({"a": (0, 2)}, 1).finish()
                for layer, tensor in enumerate(tensors):
                    tensor[rows["a"][0]].fill_(10 + layer)
                    tensor[rows["a"][1]].fill_(20 + layer)
                rows = pager.prepare({"b": (0, 2)}, 1).finish()
                for tensor in tensors:
                    tensor[rows["b"]].fill_(0)
                    tensor[rows["b"][0]].fill_(99)
                rows = pager.prepare({"a": (2, 0)}, 1).finish()
                for layer, tensor in enumerate(tensors):
                    self.assertEqual(tensor[rows["a"][0]].tolist(), [10 + layer] * 8)
                    self.assertEqual(tensor[rows["a"][1]].tolist(), [20 + layer] * 8)
                pager.forget({"a", "b"})
                rows = pager.prepare({"a": (0, 1)}, 1).finish()
                self.assertEqual(tensors[0][rows["a"][0]].tolist(), [0] * 8)

    def test_pressure_fails_before_mutating_live_pages(self):
        from vllm.distributed.hetero_pp.stage_ssd import PageStore, StagePager

        with tempfile.TemporaryDirectory() as tmp:
            tensor = torch.zeros((2, 4), dtype=torch.int32)
            with PageStore(Path(tmp), 16, 0, direct=False) as store:
                pager = StagePager([tensor], 1, store)
                first = pager.prepare({"x": (0, 1)}, 4).finish()["x"][0]
                tensor[first].fill_(7)
                with self.assertRaises(ValueError):
                    pager.prepare({"x": (4, 1)}, 4)
                self.assertEqual(pager.prepare({"x": (1, 1)}, 4).finish()["x"], [first])
                self.assertEqual(tensor[first, 2].item(), 7)

    def test_overlap_excludes_dma_gaps_and_clock_uncertainty(self):
        from examples.online_serving.hetero_pp.verify_stage_ssd import overlap_us

        self.assertEqual(overlap_us([(0, 20), (10, 25)], [(8, 11), (12, 15)], 0), 6)
        self.assertEqual(overlap_us([(1, 4)], [(6, 8)], 0), 0)
        self.assertEqual(overlap_us([(1, 8)], [(6, 8)], 2), 0)


if __name__ == "__main__":
    unittest.main()
