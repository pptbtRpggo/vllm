# Matched edge-resource replay

The four-stage profile models an FP16 CodeLlama-7B pipeline with eight layers per stage and 128-token KV pages. The order is Orin Nano 8 GB, Orin NX 16 GB, Atlas 200I A2 8 GB, and Orin NX 8 GB. These are reference device classes for an emulation on four Ascend NPUs. The network and kernel implementation remain those of the test bed.

Compute and DRAM rates use the original-mode [Jetson specifications](https://developer.nvidia.com/blog/?p=95089) and the [Atlas product specifications](https://www.hiascend.com/s/ascendstatic/lst/as3.0/pba20250414/apn/7/pdf_1.pdf). A common wrapper enforces a per-forward service time of at least the larger of modeled FP16 work / peak FP16 FLOP/s and modeled DRAM traffic / peak DRAM bandwidth. The trace also includes any excess real execution time. The byte model charges the layer matrices once per batch, one visit to historical KV and one write to new KV. It omits several kernel and system costs. It does not cap the physical memory controller.

The 64 GB microSD-class and 500 GB NVMe-class pairings are scenario choices. The configured sequential read/write service ceilings are 80/25 and 320/200 MiB/s. The [Samsung 64 GB PRO Endurance specification](https://www.samsung.com/ca/memory-storage/memory-card/memory-card-pro-endurance-64gb-mb-mj64ka-am/) and a [Jetson P310 storage benchmark](https://turingpi.com/jetson-orin-nano-dev-kit-vs-turing-pi-2-5/) motivate these choices. A single ordered direct-I/O queue per rank serves reads and writes. Each rank can use up to 8 GiB for spill.

RAM uses decimal GB. Subtract measured checkpoint weight bytes, an assumed 2 GiB OS/runtime reserve and eight 16 MiB scratch pages. Divide the remainder equally among a device KV pool and two host staging budgets, then round down to full pages. This conservative unified-memory budget caps resident KV pages and allocates headroom for staging. It is not a whole-process RAM limit.

Export the same profile and digest on both machines before invoking the native launcher:

```sh
export HETERO_PP_EDGE_PROFILE="$PWD/examples/online_serving/hetero_pp/edge_pp4.json"
export HETERO_PP_EDGE_SHA256="$(sha256sum "$HETERO_PP_EDGE_PROFILE" | cut -d' ' -f1)"
```

Use the same checkpoint, request trace and resource arguments for every policy:

```text
--layers 8,8,8,8 --npu-core-fractions 1,1,1,1
--kv-resident-blocks 44,208,49,44 --kv-read-mib-s 80,320,80,320
--block-size 128 --num-gpu-blocks-override 512 --max-model-len 2304
--max-num-batched-tokens 256 --max-num-seqs 6
```

Set a local KV spill directory and use the same native transport, eager execution and scheduling mode. The worker validates the local profile digest, page geometry, layer partition, and launcher rates at startup. For stage rebatching set the same six-request stage limit. Record the policy flags, the fork commit, trace and actor hashes, and generated token IDs. For each timed run retain the four rank-local edge_forward and edge_io streams. Report matched fixed-batch results separately from any upstream executable that cannot use this resource adapter.

## Qwen PP4 high-speed SSD scenario

For Qwen2.5-7B-Instruct FP16, seven layers per rank and 128 tokens per block,
the expected rank-local KV page is 1.75 MiB. Use the same settings in every
policy arm. The Qwen storage settings can be used independently of the
CodeLlama-specific forward timing profile.

```text
--layers 7,7,7,7 --npu-core-fractions 1/3,3/4,1/5,2/5
--kv-resident-blocks 269,1920,467,269 --num-gpu-blocks-override 4096
--kv-read-mib-s 512,3072,256,1024 --kv-write-mib-s 384,4096,160,768
--kv-spill-quota-gib 8 --block-size 128
```

Pass a local SSD directory with `--kv-ssd-dir`. The read and write rates
are service ceilings in MiB/s. Check actual page rates on the deployment.
