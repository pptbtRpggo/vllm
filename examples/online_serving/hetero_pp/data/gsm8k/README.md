# GSM8K official test split

`test.jsonl` is a byte-for-byte copy of the official, non-Socratic GSM8K test
split from [openai/grade-school-math](https://github.com/openai/grade-school-math).
It contains 1,319 JSONL records, with `question` and `answer` fields.
The performance launcher sends only `question`; it does not grade answers.

- Upstream commit: `3101c7d5072418e28b9008a6636bde82a006892c`
- Downloaded: 2026-11-13
- [Original data](https://raw.githubusercontent.com/openai/grade-school-math/3101c7d5072418e28b9008a6636bde82a006892c/grade_school_math/data/test.jsonl)
- Data bytes: `749738`
- Data SHA256: `3730d312f6e3440559ace48831e51066acaca737f6eabec99bccb9e4b3c39d14`
- [Original license](https://raw.githubusercontent.com/openai/grade-school-math/3101c7d5072418e28b9008a6636bde82a006892c/LICENSE)
- License SHA256: `86bbb73e855821d7c401912fd4bf82e34313e6e3b6fd6f909f2b6cc9e209a53b`

The original MIT license and copyright notice are preserved in `LICENSE`.
Do not correct spelling, normalize text, or otherwise edit the upstream data.

Paper: Cobbe et al., *Training Verifiers to Solve Math Word Problems* (2021),
[arXiv:2110.14168](https://arxiv.org/abs/2110.14168).

## Qwen2.5-7B-Instruct long questions

`qwen25_long150.jsonl` contains the 150 longest prompts from this test split
under the [Qwen2.5-7B-Instruct tokenizer and default chat template](https://huggingface.co/Qwen/Qwen2.5-7B-Instruct/tree/a09a35458c702b33eeacc393d103063234e8bc28).
Each prompt consists of the stripped `question` as one user message, rendered
with `add_generation_prompt=True`. The selected prompts span 117–217 tokens,
or 88–188 tokens for the question text alone. Ties go to the earlier source
row. The file keeps the selected rows in their original order and preserves
their original bytes. SHA256 `d12099585dcd6b36338597f4dc86e285d506f5e03358710b586a49dd37870326`.

## ShareGPT Medium for Qwen2.5-7B-Instruct

The EvalScope container copies this entire directory. To run the separate
ShareGPT sample from inside the client, use:

```bash
benchmark_gsm8k.sh --dataset-path "$HOME/tools/data/gsm8k/sharegpt_medium150.jsonl" \
  --parallel 8 16 32 64 --number 150 --warmup-num 0 --max-tokens 256
```

`sharegpt_medium150.jsonl` is a derived subset of
[shareAI/ShareGPT-Chinese-English-90k, common_en_70k.jsonl](https://huggingface.co/datasets/shareAI/ShareGPT-Chinese-English-90k/blob/3d4c1c60b786129304a952f78b27b2d74e1f87c2/sharegpt_jsonl/common_en_70k.jsonl)
([Apache License 2.0](../../../../../LICENSE)). Each row retains the source
`conversation_id` and maps the complete, trimmed single-turn `human` message
to `question` for EvalScope OpenQA. Assistant responses are omitted.

The sample uses English text and excludes selected patterns such as links,
contact details, and control characters. After deduplication and filtering
to 512–1024 input tokens with the same Qwen template as above, 552 candidates
remained. We shuffled them with Python's `random.Random(42)` and took the first
150 distinct conversation IDs with distinct normalized 100-character prefixes.
No prompt was padded or truncated. Actual input lengths range from 512 to
1023 tokens, with median 734 and mean 749.81. Allow at least 1280 tokens of
context for this template and a 256-token response.

- Source SHA256: `7a61fda234ff634d35c5bb42b8ff761f0c1b54a895fec02ef411a9a212f31797`
- Subset SHA256: `85ac39a04b73e7188597821e40ce68947d345afee550de6d3509e0c5303cf69a`
