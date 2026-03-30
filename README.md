# LESS First-Order Data Scoring

这个目录现在提供了一个从零可跑的一阶 instruction data scoring 实现，适用于你当前确认的场景：

- 输入数据统一为 `messages` 格式
- 训练侧来自多个数据源 `A/B/C`
- 每个数据源按指定数量采样
- 用测试集的聚合梯度作为导向
- 对每条训练样本计算和测试集梯度的 dot
- 同时输出样本级与数据集级分数
- 只对 `assistant` token 计算 loss，自动 mask 掉 prompt

## 方法定义

对测试集构造 masked LM loss：

- `g_test = grad(mean_test_loss)`

对每条训练样本构造 masked LM loss：

- `g_train_i = grad(loss_i)`

输出三个相关量：

- `grad_dot = <g_test, g_train_i>`
- `benefit_score = grad_dot`
- `loss_change_score = -lr * grad_dot`

其中：

- 如果你想把“大于 0”解释为对测试集更有帮助，直接看 `benefit_score`
- 如果你想对应论文里一阶近似的“validation loss change”，看 `loss_change_score`

## 数据格式

训练集和测试集都只兼容 `messages` 字段，例如：

```json
{
  "messages": [
    {"role": "system", "content": "You are a helpful assistant."},
    {"role": "user", "content": "解释牛顿第二定律。"},
    {"role": "assistant", "content": "牛顿第二定律表明，物体的加速度与合外力成正比。"}
  ]
}
```

目前 mask 规则是：

- `system` / `user` 全部 `label = -100`
- 只有 `assistant` 的 token 参与 loss

如果一条样本里有多个 `assistant` 回合，当前实现会把所有 `assistant` 回合都纳入监督。

如果 `assistant` 消息中存在 `reasoning_content` 字段，当前实现也会一并纳入渲染与监督：

- 优先交给 tokenizer 自带的 chat template 处理
- fallback 模式下会渲染为 `<think>...</think>` 再接最终 `content`

## 训练源配置

`--train-sources-path` 需要传一个 JSON 文件，格式见 [examples/train_sources.example.json](/mnt/yulan_pretrain/pretrain-linear-moe/lvzhihao/PostTrain/LESS/examples/train_sources.example.json)。

每个 source 需要：

- `name`: 数据源名字
- `path`: 文件或目录
- `sample_size`: 从该 source 抽样多少条

支持的数据文件格式：

- `.json`
- `.jsonl`
- `.parquet`

如果 `path` 是目录，会递归读取其下所有受支持文件并拼接。

## 运行示例

```bash
python score_messages_data.py \
  --model-path /media/lvzhihao/hf_models/300B_Base \
  --train-sources-path /path/to/train_sources.json \
  --test-path /path/to/test_dataset \
  --output-dir /path/to/output \
  --max-length 4096 \
  --test-batch-size 1 \
  --dtype bfloat16 \
  --device cuda \
  --gradient-storage-device cpu \
  --gradient-storage-dtype float32
```

## 输出文件

输出目录下会生成：

- `sample_scores.jsonl`: 样本级打分结果
- `dataset_scores.csv`: 数据集级聚合结果
- `run_metadata.json`: 本次运行配置和测试集统计

`sample_scores.jsonl` 每行包含：

- `source_name`
- `source_path`
- `source_local_index`
- `num_valid_labels`
- `grad_dot`
- `benefit_score`
- `loss_change_score`
- `messages`

`dataset_scores.csv` 默认给出每个 source 的：

- 样本数
- 有效监督样本数
- `sum_*`
- `mean_*`

## 关于 chat template 和 mask

实现优先使用 tokenizer 自带的 `apply_chat_template`。

如果环境里的 tokenizer 由于版本兼容问题无法正确加载，会回退到 Qwen 风格的手工模板：

```text
<|im_start|>{role}
{content}<|im_end|>
```

mask 的做法不是靠字符串匹配，而是对 `messages[:i]` / `messages[:i+1]` 分别走 chat template，再用 token 边界差分定位每个消息对应的 token span，然后只保留 `assistant` span 的 label。

## 已知限制

- 当前实现是“正确优先”的直接版，不是论文里的 ghost dot-product 高效版
- 训练样本逐条反传，速度会慢
- 测试集聚合梯度会保存一份参数同形状梯度快照；大模型下需要留意 CPU / GPU 内存
- 当前默认对全部可训练参数做 dot，没有做层选择、投影或 low-rank 压缩
- 当前仓库环境里默认 Python 没有安装 `torch`，所以我这次主要完成了实现与静态自检，完整跑通需要切到你机器上实际可用的训练环境

## 采样建议

如果是第一次跑通流程，我更建议先做一个小规模 smoke test，而不是直接每个源取 500：

- `50` / source：最快，适合先验证模板、mask、显存和输出格式
- `100` / source：通常是一个更稳妥的首轮实验规模
- `500` / source：总共 2000 条训练样本，当前“逐条 backward”的实现会明显变慢，更适合在首轮验证通过后再跑

## 后续建议

如果这版接口和结果字段符合你的预期，下一步最值得做的通常有两件事：

1. 加一个“只用最后 N 层 / 指定模块”打分选项，显著降低内存和耗时
2. 把训练样本打分从逐条 backward 升级成批量 per-sample grad 版本，提高吞吐
