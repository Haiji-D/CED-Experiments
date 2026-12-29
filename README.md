# CED Experiments

Causal Encoder-Decoder 架构实验代码。源代码位于 `src/`，同名目录下的 `scripts/` 脚本提供运行参数和启动入口。

| 目录 | 用途 |
|---|---|
| NIAH_test | 长上下文检索与长度扫描 |
| layer1、layer2、layer3 | 逐层分析、历史信息与输出预览 |
| head1、head2 | 注意力头画像和干预 |
| poskv | 位置与 KV 分支实验 |
| overnight、longthink | 自然文本和长上下文推理分析 |
| hop2_api | 两跳题 API 对照 |
| bench36 | Encoder 全局 KV 来源替换、Decoder 早退和并发测速 |
| report | 根据本地实验结果生成图表和报告 |

## 在新工作区使用

1. 单独准备所需模型、推理实现和 tokenizer，按各入口中的 MODEL 设置放在仓库的 LLM 目录。部分实验依赖对应版本的 TP4 实现。
2. 脚本默认使用仓库上一级目录中的 miniconda3。按入口配置准备 deepseek_niah 或 ced_vllm035 环境。bench36 基于 vLLM 0.35.0 的特定实现，GPU 运行使用四卡。
3. 另外准备实验数据与上游结果。bench36 的数据准备代码见 src/bench36/stage.py。检查对应脚本中的路径与参数后运行。日志写入 logs，实验输出写入 exp。报告脚本依赖已生成的数据。
4. 可选的 API 对照通过环境变量 CED_API_BASE_URL 和 CED_API_KEY 配置可信 HTTPS 服务，地址以 /v1 结束。请勿将凭据提交到仓库。

完成依赖与数据准备后，可在仓库根目录检查七组配置。

```bash
bash scripts/bench36/layers.sh check
```

本仓库只提供实验代码与运行脚本。模型、环境、数据、结果、日志和研究笔记均需另行准备。
