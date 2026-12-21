# SOW mixed_v2 text workload

These two JSONL files are byte-for-byte copies of the mixed_v2 split at revision
812e5d91ee77afeed4bf81b9ce4483c09699821c of [sow-benchmark-dataset](https://github.com/MrPumpkinsss/sow-benchmark-dataset).
No additional clone is needed. The source repository may require access.
Rows retain the upstream identifiers, split, question and prompt digest.

| File | Rows | SHA-256 |
| --- | ---: | --- |
| train_600.jsonl | 600 | ed0892a24dced589001e29201679dfd188c0f31468ed07d3f020d3a6dbcdc3da |
| eval_400.jsonl | 400 | 9a244b32e99414440a7a397f6cb789aad094eb3f9e74032dbffb410d9d01ba47 |

Each split has equal counts from [ShareGPT V3](https://huggingface.co/datasets/anon8231489123/ShareGPT_Vicuna_unfiltered),
[GSM8K](https://huggingface.co/datasets/openai/gsm8k),
[CNN/DailyMail](https://huggingface.co/datasets/abisee/cnn_dailymail)
and [PubMed](https://huggingface.co/datasets/ccdv/pubmed-summarization).
Consult the corresponding sources for dataset terms.

Use the question field as a text-only user message. The token counts in the
files refer to the original reference tokenizers. EdgeShard uses the deployed
model's tokenizer and chat template. Keep the evaluation set out of profiling
and warmup.
