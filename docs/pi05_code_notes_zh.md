# openpi 代码理解笔记（聚焦 pi0.5 / PyTorch / LIBERO）

这份文档总结了对 openpi 代码结构和几个关键实现点的理解，重点覆盖：

- `pi0.5` 在仓库中的位置
- PyTorch 版本模型的主路径
- VLM、action expert、attention 设计
- flow matching 的训练与推理
- LIBERO 适配层在系统中的作用


## 1. 仓库里 `pi0.5` 在哪里

`pi0.5` 不是一套完全独立的新代码，而是在 `pi0` 的骨架上通过配置切出来的一条分支。

关键入口：

- [src/openpi/models/pi0_config.py](../src/openpi/models/pi0_config.py)
- [src/openpi/models/pi0.py](../src/openpi/models/pi0.py)
- [src/openpi/models_pytorch/pi0_pytorch.py](../src/openpi/models_pytorch/pi0_pytorch.py)
- [src/openpi/training/config.py](../src/openpi/training/config.py)

最重要的开关是：

```python
Pi0Config(pi05=True)
```

这个开关会影响：

- `model_type` 从 `PI0` 变成 `PI05`
- token 长度默认值
- `discrete_state_input`
- suffix 中 timestep 的注入方式
- action expert 是否启用 adaRMS


## 2. PyTorch 路径里最核心的几个文件

### `src/openpi/models_pytorch/pi0_pytorch.py`

这是 `pi0 / pi0.5` 的 PyTorch 主实现，负责：

- observation 预处理后的主前向
- prefix / suffix embeddings 的构造
- flow matching loss
- 推理时从噪声迭代采样动作

高层流程是：

1. `_preprocess_observation`
2. `embed_prefix`
3. `embed_suffix`
4. 联合 transformer
5. `action_out_proj`
6. 训练时算 loss，推理时做 Euler 积分


### `src/openpi/models_pytorch/gemma_pytorch.py`

这是 PyTorch 版的“联合 transformer 主干”，把两部分拼在一起：

- `paligemma`：处理视觉语言 prefix
- `gemma_expert`：处理动作 suffix

这个文件最关键的事情是：

- prefix token 用 VLM 权重
- suffix token 用 action expert 权重
- 但两边会在每一层共享同一次 attention


### `src/openpi/models_pytorch/preprocessing_pytorch.py`

这是 PyTorch 版 observation 预处理。

主要负责：

- 检查图像 key 是否齐全
- 兼容 `[B, C, H, W]` 和 `[B, H, W, C]`
- resize / pad 到 `224 x 224`
- 训练时做 PyTorch 版本数据增强
- 补 image mask

它不是模型算法本身，而是为了 PyTorch / `torch.compile` 路径做的输入适配层。


### `src/openpi/models_pytorch/transformers_replace/`

这是一份对 Hugging Face `transformers` 的本地替换实现。

主要目的：

- 给 Gemma 增加 `adaRMS` / `adarms_cond`
- 支持 openpi 所需的 gradient checkpointing 行为
- 让 Gemma / PaliGemma / SigLIP 的 PyTorch 实现更适配 openpi 的 prefix/suffix 组合方式

其中最关键的是：

- [src/openpi/models_pytorch/transformers_replace/models/gemma/modeling_gemma.py](../src/openpi/models_pytorch/transformers_replace/models/gemma/modeling_gemma.py)

这里实现了带条件输入的 `GemmaRMSNorm`，这是 `pi0.5` 在 PyTorch 侧实现 timestep 条件注入的基础。


## 3. VLM 和 action expert 分别在哪里

在 [src/openpi/models_pytorch/gemma_pytorch.py](../src/openpi/models_pytorch/gemma_pytorch.py) 里：

```python
self.paligemma = PaliGemmaForConditionalGeneration(...)
self.gemma_expert = GemmaForCausalLM(...)
```

可以直接理解成：

- `paligemma` = VLM 分支
- `gemma_expert` = 动作 expert 分支

更具体一点：

- `embed_image()`：图像走 `paligemma`
- `embed_language_tokens()`：文本 token 走 `paligemma`
- suffix 的 hidden states 走 `gemma_expert`


## 4. prefix / suffix 是怎么分工的

在 [src/openpi/models_pytorch/pi0_pytorch.py](../src/openpi/models_pytorch/pi0_pytorch.py) 里：

- `embed_prefix()` 构造 prefix
- `embed_suffix()` 构造 suffix

### prefix 包含什么

prefix 主要包含：

- 图像 embeddings
- prompt 的 token embeddings

它们对应的是条件信息，也就是：

- 看到了什么
- 要做什么


### suffix 包含什么

suffix 主要包含：

- 状态（`pi0` 中是显式 state token）
- 带噪动作 `x_t`
- timestep 条件

这部分是动作 expert 需要处理的“要生成什么”的部分。


## 5. `pi0` 和 `pi0.5` 在 suffix 上的关键差异

在 [src/openpi/models_pytorch/pi0_pytorch.py](../src/openpi/models_pytorch/pi0_pytorch.py) 的 `embed_suffix()` 里，这个差异最明显。

### `pi0`

- 使用显式 `state token`
- 把 `timestep` 和 `action embedding` 拼起来
- 再通过 MLP 混合

也就是：

```text
state token + [action_emb, time_emb] -> MLP
```


### `pi0.5`

- 不走这里的显式 state token 路径
- action token 仍来自 `action_in_proj(noisy_actions)`
- timestep 先过 `time_mlp`
- 再通过 `adarms_cond` 注入 action expert

也就是：

```text
action_emb + adarms_cond(time_emb)
```

这是 `pi0.5` 在 PyTorch 代码里最关键的结构变化。


## 6. VLM 和 action expert 是怎么配合的

最关键的逻辑在 [src/openpi/models_pytorch/gemma_pytorch.py](../src/openpi/models_pytorch/gemma_pytorch.py) 的 `forward()` 里。

它有三种运行方式：

1. 只跑 prefix
2. 只跑 suffix
3. prefix 和 suffix 一起跑

真正重要的是第三种。

这里不是：

- 先完整跑完 VLM
- 再把结果单向交给 action expert

而是：

- prefix token 走 VLM 那套层参数
- suffix token 走 action expert 那套层参数
- 但 attention 在同一层里统一计算

换句话说：

**两边不是串行流水线，而是“分权重、共享注意力”的并行协同结构。**


## 7. attention 设计体现在哪里

### 7.1 mask 设计

在 [src/openpi/models_pytorch/pi0_pytorch.py](../src/openpi/models_pytorch/pi0_pytorch.py)：

- `make_att_2d_masks()`：根据 pad mask 和 block mask 构造 attention mask
- `embed_prefix()`：prefix 形成全可见块
- `embed_suffix()`：suffix 形成 causal block

因此整体效果是：

- prefix 内部双向可见
- suffix 内部是因果结构
- suffix 可以条件在 prefix 上


### 7.2 各自 q/k/v，再统一 attention

最核心的实现是在 [src/openpi/models_pytorch/gemma_pytorch.py](../src/openpi/models_pytorch/gemma_pytorch.py) 的 `compute_layer_complete()` 里。

每层都做下面几件事：

1. prefix 用自己的层参数做 `q_proj/k_proj/v_proj`
2. suffix 用自己的层参数做 `q_proj/k_proj/v_proj`
3. 把两边算出来的 `Q/K/V` 拼起来
4. 对拼接后的 `Q/K/V` 做一次统一 attention
5. 再按 token 段切回 prefix 和 suffix
6. 各自走自己的 `o_proj / norm / mlp`

也就是说，公式

```text
Softmax(QK^T / sqrt(d)) V
```

里真正参与计算的 `Q/K/V` 是：

- prefix 的 `Q/K/V`
- suffix 的 `Q/K/V`

在 token 维拼接之后形成的“联合 Q/K/V”。

再具体一点：

- prefix token 的 `Q/K/V` 来自 VLM 那一层自己的 `q_proj / k_proj / v_proj`
- suffix token 的 `Q/K/V` 来自 action expert 那一层自己的 `q_proj / k_proj / v_proj`
- 两边都投到兼容的 attention 维度后，再拼接成统一的 `Q/K/V`

所以这里不是“prefix 和 suffix 共用同一套投影权重”，而是：

**各自用自己的投影层，投到同一个 attention 空间，再一起做 attention。**


## 8. 动作头是怎么处理的

动作头主要在 [src/openpi/models_pytorch/pi0_pytorch.py](../src/openpi/models_pytorch/pi0_pytorch.py) 里。

有两个关键投影：

```python
self.action_in_proj = nn.Linear(config.action_dim, action_expert_config.width)
self.action_out_proj = nn.Linear(action_expert_config.width, config.action_dim)
```

含义是：

- `action_in_proj`：把动作空间投到 transformer hidden space
- `action_out_proj`：把 transformer 输出投回动作空间

所以动作相关张量流是：

```text
x_t [B, H, A]
-> action_in_proj
-> hidden states [B, H, D]
-> transformer
-> hidden states [B, H, D]
-> action_out_proj
-> v_t [B, H, A]
```

这里：

- `A` = action dimension
- `D` = action expert hidden dimension
- `H` = action horizon


## 9. flow matching 在这里是怎么做的

训练逻辑在 [src/openpi/models_pytorch/pi0_pytorch.py](../src/openpi/models_pytorch/pi0_pytorch.py) 的 `forward()`。

### 9.1 构造带噪动作

先采样：

- `noise`
- `time`

然后构造：

```python
x_t = time * noise + (1 - time) * actions
u_t = noise - actions
```

这里 `x_t` 是动作和噪声之间的线性插值点。


### 9.2 为什么 `noise - action` 是速度场

因为这里显式定义了一条线性路径：

```text
x_t = t * noise + (1 - t) * action
```

对 `t` 求导：

```text
dx_t / dt = noise - action
```

所以在这条路径上，真实速度就是：

```text
u_t = noise - action
```

模型训练时要学的是预测这个速度场。


### 9.3 loss 在哪里

最后模型预测：

```python
v_t = action_out_proj(...)
```

然后做：

```python
F.mse_loss(u_t, v_t, reduction="none")
```

也就是说，训练目标是：

**让预测速度 `v_t` 接近目标速度 `u_t`。**


## 10. 预测完速度以后，动作是怎么得到的

训练时不会直接把 `v_t` 变成最终动作，训练只是学速度场。

真正把速度场变成动作，是在推理阶段的 [src/openpi/models_pytorch/pi0_pytorch.py](../src/openpi/models_pytorch/pi0_pytorch.py) `sample_actions()` 中完成的。

### 推理流程

1. 从纯噪声开始：

```python
x_t = noise
time = 1.0
```

2. 每一步调用 `denoise_step()` 预测当前速度 `v_t`

3. 用 Euler 积分更新：

```python
x_t = x_t + dt * v_t
```

其中：

```python
dt = -1.0 / num_steps
```

也就是说，时间从 `1 -> 0` 反向积分。

最后循环结束时的 `x_t`，就是动作序列。

所以可以直接把这部分理解成：

- 训练：学“往哪走”
- 推理：真的沿着这个方向一步步走回动作


## 11. prefix cache 在推理里是怎么工作的

推理时图像和语言条件不变，但动作 `x_t` 每一步都会更新。

因此 `sample_actions()` 会先只跑一次 prefix：

1. 图像和 prompt 经过 `embed_prefix()`
2. 只用 prefix 做一次 forward
3. 得到各层的 `past_key_values`

这里缓存的是 prefix token 在每一层 attention 中对应的 key/value，也就是常说的 KV cache。

后面的每一步 `denoise_step()` 都只重新计算 suffix：

- suffix 会随着 `x_t` 改变而变化
- prefix 不再重复编码
- 但 suffix 做 attention 时仍然可以访问 prefix 的 KV cache

所以推理时的真实逻辑更接近：

```text
先缓存固定条件 prefix
再反复更新 suffix，并始终对这份固定 prefix 做条件注意力
```

这就是“prefix 跑一次，suffix 反复利用 cache 去做动作去噪”的含义。


## 12. “VLM 自回归” 在这里具体体现在哪里

严格说，这里不是在做标准语言模型式的 token 生成，但它借用了类似的 causal attention 和 KV cache 思路。

在 [src/openpi/models_pytorch/pi0_pytorch.py](../src/openpi/models_pytorch/pi0_pytorch.py) `sample_actions()` 中：

1. 先对 prefix 单独跑一次 forward
2. 得到 `past_key_values`
3. 之后每次 `denoise_step()` 只处理 suffix，并复用 prefix cache

这体现的是：

- prefix 条件不变
- 没必要每一步重复算图像和语言的 KV

所以这里更准确地说是：

**复用了类自回归模型里的 KV cache 机制，但最终目标不是生成文本，而是做动作 flow 的迭代去噪。**


## 13. `libero_policy.py` 在整个系统里做什么

[src/openpi/policies/libero_policy.py](../src/openpi/policies/libero_policy.py) 不是模型，它是 LIBERO 和 openpi 模型之间的适配层。

它主要做两件事：

### `LiberoInputs`

把 LIBERO 的原始 observation 转成 openpi 的统一输入格式：

- `observation/image` -> `base_0_rgb`
- `observation/wrist_image` -> `left_wrist_0_rgb`
- `right_wrist_0_rgb` 不存在时补零图
- `observation/state` -> `state`
- `prompt` -> `prompt`


### `LiberoOutputs`

把模型内部的动作输出裁回 LIBERO 实际需要的 7 维动作：

```python
return {"actions": np.asarray(data["actions"][:, :7])}
```

所以这个文件的职责不是“微调算法”，而是：

**把 LIBERO 的数据格式接到 openpi 模型上，再把模型输出接回 LIBERO 环境。**


## 14. `pi05_libero` 微调链路怎么串起来

`pi05_libero` 的配置在 [src/openpi/training/config.py](../src/openpi/training/config.py)。

关键点包括：

- 模型：`Pi0Config(pi05=True, action_horizon=10, discrete_state_input=False)`
- 数据：`LeRobotLiberoDataConfig(...)`
- 初始权重：`pi05_base`
- 优化器和训练超参：在 config 中定义

整条链路可以概括成：

1. LIBERO 原始数据
2. `LiberoInputs` 转成 openpi 标准 schema
3. data transforms / normalize / tokenize / pad
4. 加载 `pi05_base`
5. 跑 `pi0.5` 模型前向
6. 用 flow matching 的 `MSE(u_t, v_t)` 继续训练

所以这里的微调本质上是：

**在 LIBERO 数据上继续训练 `pi0.5` 的连续动作 flow-matching 能力。**


## 15. 一句话总结

如果把我们讨论的这些内容压成一句话：

openpi 的 `pi0.5` PyTorch 实现，是一个由视觉语言前缀（VLM）和动作后缀（action expert）组成的联合 transformer；两边保留不同权重，但在每层 attention 中共享信息，模型通过 flow matching 学习从噪声流回连续动作，而 `libero_policy.py` 则负责把 LIBERO 数据格式接到这套统一模型接口上。
