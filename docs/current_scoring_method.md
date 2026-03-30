# 当前打分方法说明

本文档说明当前仓库里已经实现并跑通的数据打分方法，包括：

- 当前分数的数学定义
- 测试集梯度如何构造
- 训练样本分数如何计算
- `messages` / `reasoning_content` / prompt mask 的处理方式
- 当前实现与论文中 Ghost Product 路线的关系
- 当前的断点续传方式

对应实现文件：

- [score_messages_data.py](/mnt/yulan_pretrain/pretrain-linear-moe/lvzhihao/PostTrain/LESS/score_messages_data.py)
- [less_scoring/score.py](/mnt/yulan_pretrain/pretrain-linear-moe/lvzhihao/PostTrain/LESS/less_scoring/score.py)
- [less_scoring/messages.py](/mnt/yulan_pretrain/pretrain-linear-moe/lvzhihao/PostTrain/LESS/less_scoring/messages.py)

## 1. 方法概览

当前实现采用的是一阶打分，但主排序分数已经从“原始梯度点积”改成了“梯度余弦相似度”，以减弱长样本梯度范数更大的长度偏置。

对于一条训练样本 `x_i`，记：

- `L_test`：测试集上的聚合 masked LM loss
- `L_i`：训练样本 `x_i` 的 masked LM loss
- `g_test = ∇_θ L_test`
- `g_i = ∇_θ L_i`

首先计算原始点积：

```text
grad_dot(x_i) = <g_test, g_i>
```

然后将其归一化为余弦相似度：

```text
cosine_score(x_i) = <g_test, g_i> / (||g_test|| * ||g_i||)
```

这里的 `<·,·>` 表示在模型参数空间上的内积，也就是对所有参与打分的参数张量逐个做 element-wise 乘积后求和，再把所有张量的结果累加。

## 2. 当前输出字段的含义

当前脚本会输出三个相关字段：

- `grad_dot`
- `benefit_score`
- `loss_change_score`

其中：

```text
grad_dot = <g_test, g_i>
cosine_score = <g_test, g_i> / (||g_test|| * ||g_i||)
benefit_score = cosine_score
loss_change_score = - learning_rate * cosine_score
```

当前默认 `learning_rate = 1.0`，因此：

```text
loss_change_score = -cosine_score
```

解释上可以这样理解：

- `benefit_score > 0`
  表示这条训练样本的梯度方向与测试集梯度更同向，当前实现里把它解释为“更有利于测试集目标”
- `loss_change_score < 0`
  表示按当前归一化后的方向性分数解释，这条训练样本更倾向于让测试集目标受益

因此：

- 如果你想直接看“越大越好”的主分数，优先看 `benefit_score` 或 `cosine_score`
- 如果你还想保留原始未归一化强度信息，可以同时参考 `grad_dot`

## 3. 测试集梯度如何构造

### 3.1 测试集 loss

当前不是对每条测试样本单独存一份梯度，而是先构造一个测试集聚合 loss，再反传得到一个聚合梯度。

具体做法：

1. 测试集每条样本都转成 masked language modeling feature
2. 每条样本只对 assistant token 计算 loss
3. 对 batch loss 按有效监督 token 数加权
4. 所有测试 batch 累积后，得到整体测试集聚合梯度

等价地说，当前实现构造的是：

```text
L_test = 测试集 assistant token 上的加权平均交叉熵
g_test = ∇_θ L_test
```

### 3.2 为什么按有效 token 数加权

不同测试样本的 assistant 长度可能差很多。如果直接把每条样本的 loss 简单平均，短样本和长样本的权重会不自然地相同。

当前实现通过 `num_valid_labels` 做加权，让整体测试梯度更接近“所有有效 assistant token 上的平均 loss”的梯度。

## 4. 训练样本分数如何计算

对于每一条训练样本 `x_i`：

1. 将其 `messages` 渲染成模型输入文本
2. 做 tokenizer
3. 构造 `labels`
4. 只对 assistant 段的 token 求交叉熵
5. 反传得到样本梯度 `g_i`
6. 与测试集梯度 `g_test` 做全参数点积
7. 再除以两边的梯度范数，得到余弦相似度

即：

```text
grad_dot(x_i) = sum_p < g_test[p], g_i[p] >
cosine_score(x_i) = grad_dot(x_i) / (||g_test|| * ||g_i||)
```

这里 `p` 表示一个参数张量，例如某层的线性层权重、归一化参数等。

## 5. Prompt Mask 与 `messages` 处理

### 5.1 支持的数据格式

当前只支持 `messages` 格式的数据。

一条样本至少应包含：

```json
{
  "messages": [
    {"role": "user", "content": "..."},
    {"role": "assistant", "content": "..."}
  ]
}
```

### 5.2 mask 规则

当前监督规则是：

- `system` 不参与 loss
- `user` 不参与 loss
- 只有 `assistant` 段参与 loss

也就是：

```text
system/user -> label = -100
assistant   -> label = token_id
```

这正是你最开始要求的“mask 掉 prompt 部分”。

### 5.3 assistant 中的 `reasoning_content`

如果某条 `assistant` 消息包含：

- `reasoning_content`
- `content`

那么当前实现会把二者都视为 assistant 监督内容。

也就是说，当前监督的不是“只看最终 answer”，而是：

```text
assistant reasoning_content + assistant content
```

这对于数学推理数据很重要，因为很多样本真正的信息量主要在 reasoning 里。

### 5.4 渲染方式

实现优先使用 tokenizer 自带的 `apply_chat_template`。

如果环境中 tokenizer 无法正常使用该接口，则退回到手工 Qwen 风格模板：

```text
<|im_start|>{role}
{body}<|im_end|>
```

其中当 assistant 含 `reasoning_content` 时，fallback 渲染为：

```text
<|im_start|>assistant
<think>
reasoning_content
</think>

content<|im_end|>
```

随后通过“消息前缀 token 差分”的方式定位每条 message 对应的 token span，只把 assistant 的 span 设为可监督标签。

## 6. 数据集级分数如何得到

样本级打分完成后，当前实现会按 `source_name` 聚合，得到每个数据源的汇总结果。

当前聚合输出包括：

- `sum_grad_dot`
- `mean_grad_dot`
- `sum_cosine_score`
- `mean_cosine_score`
- `sum_benefit_score`
- `mean_benefit_score`
- `sum_loss_change_score`
- `mean_loss_change_score`

因此：

- 样本级排序看 `sample_scores.jsonl`
- 数据集级排序看 `dataset_scores.csv`

## 7. 当前实现是不是论文里的 Ghost Product

不是。

当前实现是：

- 一阶打分定义
- 直接 backward 实现
- 逐条训练样本计算梯度

也就是说，它在“打分目标”上和论文的一阶公式一致，但在“工程实现”上还不是 Ghost Dot-Product。

### 7.1 当前实现与论文一阶公式的一致处

论文一阶项可写成：

```text
φ_i^(1) ∝ - <∇L_val, ∇L_train_i>
```

当前实现做的就是：

```text
grad_dot_i = <g_test, g_i>
loss_change_score_i = - grad_dot_i
```

所以从一阶近似的含义上，它和论文路线是一致的。

### 7.2 与 Ghost Product 的差别

Ghost Product 的目标是：

- 不显式物化每条样本的大梯度向量
- 在更少 backward / 更低显存代价下拿到所需的 dot product

而当前实现依然是：

- 每条训练样本一次真实 backward
- 测试集先构造一份聚合梯度快照
- 再逐条与训练样本梯度做点积

## 8. 断点续传

当前实现已经支持断点续传，默认开启。

对应参数：

- 默认行为：自动 resume
- 如需禁用：`--no-resume`

### 8.1 续传依据

训练样本的唯一标识当前使用：

```text
(source_name, source_local_index)
```

其中：

- `source_name` 来自 `train_sources.json`
- `source_local_index` 是该 source 在“固定 seed + 固定 sample 逻辑”下采样后的局部序号

因此，只要下面这些条件不变，重启后就会继续同一批样本：

- `train_sources_path` 不变
- 每个 source 的 `sample_size` 不变
- `seed` 不变
- 底层数据文件内容不变

### 8.2 运行中会持续落盘哪些文件

当前在 rank0 上，每完成 1 条训练样本，就会立即更新：

- `sample_scores.jsonl`
- `dataset_scores.csv`
- `run_metadata.json`

其中：

- `sample_scores.jsonl` 是真正的断点续传主状态文件
- `dataset_scores.csv` 是按当前已完成样本做的实时汇总
- `run_metadata.json` 记录当前已完成数量、剩余数量、是否从已有结果恢复

### 8.3 中断后的行为

如果任务被 kill、掉卡、机器重启，重新用同样的命令启动后，脚本会：

1. 读取已有 `sample_scores.jsonl`
2. 建立已完成样本集合
3. 重新按原顺序枚举采样样本
4. 跳过已经打完分的样本
5. 只继续计算剩余样本

因此，正常情况下最多只会损失“正在计算中的当前那一条”，不会再出现“已经算到 300/400，但输出目录还是空的”的情况。

因此当前版本的特点是：

- 优点：定义清楚、容易验证，并且通过余弦归一化减弱了长度/梯度范数偏置
- 缺点：速度慢、显存开销大，尤其在长序列与全参数打分时更明显

## 8. 当前为了跑长序列做了哪些工程处理

在单卡下，`16384 + 全量参数 + backward` 对这个模型会 OOM。

为了把长序列跑通，当前实现已经支持：

- `gradient checkpointing`
- `tensor parallel`
- `torchrun` 分布式启动
- 多 rank 下对 `grad_dot` 做 `all_reduce`

已经验证跑通的配置是：

- 2 卡 tensor parallel
- `max_length = 16384`
- 全量参数
- `gradient_checkpointing = true`

## 9. 当前实现的边界

当前版本仍有几个明确边界：

1. 还没有实现论文里的 Ghost Dot-Product
2. 对训练样本仍然是逐条 backward
3. 长序列速度会明显受样本长度分布影响
4. 多卡 TP 不是任意卡数都可用

在当前模型上，我们已经验证：

- 4 卡 TP 会因为 head / projection 切分形状不匹配而失败
- 2 卡 TP 是可用的

## 10. 一句话总结

当前打分方法可以概括为：

```text
用测试集 assistant token 的聚合 loss 求梯度 g_test，
再对每条训练样本 assistant token 的 loss 求梯度 g_i，
先计算全量参数上的点积 <g_test, g_i>，
再将其归一化成余弦相似度 cos(g_test, g_i) 作为主分数，
并按 source 聚合成数据集分数。
```

如果要继续提升效率，下一步最自然的方向是：

- 实现 Ghost Product / per-sample dot-product 加速
- 或进一步优化多卡并行与长序列吞吐
