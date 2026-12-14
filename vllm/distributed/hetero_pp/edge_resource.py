# SPDX-License-Identifier: Apache-2.0
"""Service-time and storage budgets for the CodeLlama FP16 PP4 edge experiment."""

import hashlib
import json
import math
import time
from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True)
class EdgeStage:
    rank: int
    digest: str
    fp16_tflops: float
    dram_gbps: float
    resident_pages: int
    read_mib_s: int
    write_mib_s: int
    spill_bytes: int
    page_bytes: int
    hidden: int
    vocab: int
    layers: int
    linear_params: int

    @classmethod
    def load(cls, path, digest, rank, cfg, page_bytes):
        raw = Path(path).read_bytes()
        actual = hashlib.sha256(raw).hexdigest()
        if actual != digest:
            raise ValueError("edge resource profile hash mismatch")
        profile = json.loads(raw)
        model = cfg.model_config.hf_config
        hidden, inner, vocab = (
            model.hidden_size,
            model.intermediate_size,
            model.vocab_size,
        )
        if (
            profile["schema"] != 1
            or cfg.parallel_config.pipeline_parallel_size != 4
            or cfg.parallel_config.tensor_parallel_size != 1
            or (
                hidden,
                inner,
                vocab,
                model.num_hidden_layers,
                model.num_attention_heads,
                model.num_key_value_heads,
            )
            != (4096, 11008, 32016, 32, 32, 32)
            or str(cfg.model_config.dtype) != "torch.float16"
            or model.tie_word_embeddings
            or len(profile["stages"]) != 4
            or cfg.cache_config.block_size != 128
            or page_bytes != 16 * 2**20
        ):
            raise ValueError(
                "edge profile expects CodeLlama-7B FP16 TP1/PP4, eight layers per rank"
            )
        stage = profile["stages"][rank]
        layers = 8
        linear = layers * (4 * hidden**2 + 3 * hidden * inner)
        # Two per-layer norms, the embedding on rank 0, norm and LM head on rank 3.
        weights = 2 * (
            linear
            + 2 * layers * hidden
            + (vocab * hidden if rank in (0, 3) else 0)
            + (hidden if rank == 3 else 0)
        )
        if weights != stage["weight_bytes"]:
            raise ValueError("edge stage weights disagree with checkpoint layout")
        cap = (
            stage["ram_bytes"]
            - weights
            - profile["system_runtime_reserve_bytes"]
            - profile["scratch_pages"] * page_bytes
        ) // (3 * page_bytes)
        if cap <= 0 or cap != stage["kv_pages"]:
            raise ValueError("edge resident KV budget mismatch")
        for key in (
            "fp16_tflops",
            "dram_gb_s",
            "flash_read_mib_s",
            "flash_write_mib_s",
        ):
            if not (math.isfinite(stage[key]) and stage[key] > 0):
                raise ValueError(f"invalid edge limit {key}")
        spill = profile["kv_spill_quota_bytes"]
        if not page_bytes <= spill <= stage["flash_bytes"]:
            raise ValueError("invalid per-rank flash quota")
        return cls(
            rank,
            actual,
            stage["fp16_tflops"],
            stage["dram_gb_s"],
            cap,
            stage["flash_read_mib_s"],
            stage["flash_write_mib_s"],
            spill,
            page_bytes,
            hidden,
            vocab,
            layers,
            linear,
        )

    def service(self, work):
        # Optimistic roofline. Count the layer matrices once per forward and
        # at least one visit to historical KV and one write to new KV per request.
        query = sum(n for _, n in work.values())
        pairs = sum(n * start + n * (n + 1) // 2 for start, n in work.values())
        visible = sum(start + n for start, n in work.values())
        flops = 2 * self.linear_params * query + 4 * self.layers * self.hidden * pairs
        traffic = 2 * self.linear_params + visible * (self.page_bytes // 128)
        if self.rank == 0:
            traffic += 2 * self.hidden * query
        if self.rank == 3:
            head = self.hidden * self.vocab
            flops += 2 * head * len(work)
            traffic += 2 * head
        compute_ns = math.ceil(flops / (self.fp16_tflops * 1000))
        dram_ns = math.ceil(traffic / self.dram_gbps)
        return compute_ns, dram_ns

    def forward(self, original, work, trace, args, kwargs):
        import torch

        compute_ns, dram_ns = self.service(work)
        start = time.monotonic_ns()
        result = original(*args, **kwargs)
        torch.npu.current_stream().synchronize()
        deadline = start + max(compute_ns, dram_ns)
        remaining = deadline - time.monotonic_ns()
        if remaining > 0:
            time.sleep(remaining / 1e9)
        end = time.monotonic_ns()
        trace.write(
            json.dumps(
                dict(
                    op="edge_forward",
                    rank=self.rank,
                    profile=self.digest,
                    work=work,
                    begin_ns=start,
                    end_ns=end,
                    compute_ns=compute_ns,
                    dram_ns=dram_ns,
                    elapsed_ns=end - start,
                )
            )
            + "\n"
        )
        return result
