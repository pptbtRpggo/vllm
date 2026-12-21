# Qwen2-VL-7B-Instruct 的双卡 PP 文本负载

沿用 start_hetero_pp_docker.sh。按语言模型的 28 层切分，视觉模块不参与分层，常驻权重按所在卡计入固定显存。以下训练和评测数据都是纯文本，不涉及图片解码或视觉编码耗时。请在项目根目录执行，先确认选用的卡空闲。

```bash
entry=examples/online_serving/hetero_pp/start_hetero_pp_docker.sh
opts=(--pp-size 2 --transport hccl --model "$MODEL" --devices "$DEVICES"
      --npu-core-fractions 1/7,1/14 --max-model-len 4096
      --max-num-batched-tokens 8192 --max-num-seqs 96
      --gpu-memory-utilization 0.9 --seed 7)
bash "$entry" "${opts[@]}" --layers 14,14 --profile --profile-dataset "$TRAIN"
```

单机时 DEVICES 填两个本机物理卡号。双机时每台只填一个，分别设置本机的 MODEL 和 TRAIN，两端 opts 都追加同一组 --head 和 --peer。先启动 head，随后启动 peer。两端必须使用相同的模型、代码和配置。

TRAIN 使用含 question 字段的训练集 JSONL。采集使用模型原生聊天模板，预热 32 条，测量 64 条，每条只输出一个 token。每个拓扑各采一次，使用 recommended_hetero_plan.json 的 stages 中的 layers。正式服务保留同一配置，去掉 --profile 和 --profile-dataset，用 --layers 指定均分或推荐分层。用独立评测集在 head 压测，禁止将训练集计入正式结果。

另一个可选入口 --profile-ttft 只用于按批次回放的规划。传入 --profile-dataset 时用训练集前 100 条实测自然输出，后 32 条独立预热。--output-tokens 是输出上限，默认 1024。回放将实测的输入输出长度对按原顺序循环至 --profile-requests 指定的条数。未传数据文件时沿用合成定长方式。回放结果为预测，不能直接作为测量值。
