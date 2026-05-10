# A sample implementation of Transformer

[TOC]

以下是一个decoder only transformer 的实现框架，并基于 TinyStories 数据集演示训练流程。

---

## 1.  Decoder-only Transformer 层

```python
import torch
import torch.nn as nn
import torch.nn.functional as F

class CausalSelfAttention(nn.Module):
    """因果自注意力（带掩码）"""
    def __init__(self, d_model, num_heads, dropout=0.1):
        super().__init__()
        assert d_model % num_heads == 0
        self.d_model = d_model
        self.num_heads = num_heads
        self.d_k = d_model // num_heads

        # 线性投影（合并 Q/K/V 为一个矩阵以提高效率）
        self.qkv = nn.Linear(d_model, 3 * d_model, bias=False)
        self.out_proj = nn.Linear(d_model, d_model, bias=False)
        self.dropout = nn.Dropout(dropout)

        # 因果掩码（后续在 forward 中动态生成）
        self.register_buffer("mask", None)   # 将在第一次调用时创建

    def forward(self, x):
        batch_size, seq_len, _ = x.size()

        # 生成因果掩码（上三角矩阵，屏蔽未来位置）
        if self.mask is None or self.mask.size(-1) != seq_len:
            mask = torch.triu(torch.ones(seq_len, seq_len, device=x.device), diagonal=1).bool()
            self.register_buffer("mask", mask)

        # 1. 投影并分割头
        qkv = self.qkv(x).chunk(3, dim=-1)   # 三个 (B, T, D)
        Q, K, V = map(lambda t: t.view(batch_size, seq_len, self.num_heads, self.d_k).transpose(1, 2), qkv)

        # 2. 计算注意力分数
        scores = torch.matmul(Q, K.transpose(-2, -1)) / (self.d_k ** 0.5)   # (B, h, T, T)
        scores = scores.masked_fill(self.mask.unsqueeze(0).unsqueeze(0), float('-inf'))

        # 3. Softmax + Dropout
        attn_weights = F.softmax(scores, dim=-1)
        attn_weights = self.dropout(attn_weights)

        # 4. 加权求和
        attn_output = torch.matmul(attn_weights, V)   # (B, h, T, d_k)

        # 5. 合并头
        attn_output = attn_output.transpose(1, 2).contiguous().view(batch_size, seq_len, self.d_model)
        return self.out_proj(attn_output)


class DecoderLayer(nn.Module):
    """Decoder-only 层（Pre-Norm 结构）"""
    def __init__(self, d_model, num_heads, dim_feedforward, dropout=0.1):
        super().__init__()
        self.self_attn = CausalSelfAttention(d_model, num_heads, dropout)
        self.ffn = nn.Sequential(
            nn.Linear(d_model, dim_feedforward),
            nn.GELU(),   # GPT 常用 GELU 激活
            nn.Dropout(dropout),
            nn.Linear(dim_feedforward, d_model),
            nn.Dropout(dropout)
        )
        self.norm1 = nn.LayerNorm(d_model)
        self.norm2 = nn.LayerNorm(d_model)

    def forward(self, x):
        # 自注意力子层（Pre-Norm）
        residual = x
        x = self.norm1(x)
        x = self.self_attn(x)
        x = residual + x

        # 前馈网络子层（Pre-Norm）
        residual = x
        x = self.norm2(x)
        x = self.ffn(x)
        x = residual + x
        return x


class GPT(nn.Module):
    """简化的 GPT 模型"""
    def __init__(self, vocab_size, d_model=128, num_heads=4, num_layers=4,
                 max_seq_len=128, dropout=0.1):
        super().__init__()
        self.token_embedding = nn.Embedding(vocab_size, d_model)
        self.pos_embedding = nn.Embedding(max_seq_len, d_model)
        self.dropout = nn.Dropout(dropout)

        self.layers = nn.ModuleList([
            DecoderLayer(d_model, num_heads, d_model*4, dropout)
            for _ in range(num_layers)
        ])
        self.ln_f = nn.LayerNorm(d_model)
        self.lm_head = nn.Linear(d_model, vocab_size, bias=False)

        # 权重绑定（可选，共享 token embedding 和 lm_head 权重）
        self.lm_head.weight = self.token_embedding.weight

    def forward(self, input_ids):
        seq_len = input_ids.size(1)
        pos_ids = torch.arange(seq_len, device=input_ids.device).unsqueeze(0)

        # Token + Position Embedding
        x = self.token_embedding(input_ids) + self.pos_embedding(pos_ids)
        x = self.dropout(x)

        for layer in self.layers:
            x = layer(x)

        x = self.ln_f(x)
        logits = self.lm_head(x)   # (B, T, vocab_size)
        return logits
```

---

## 2. 使用 TinyStories 进行训练

### 2.1 数据预处理（简化的 Tokenizer）
为了快速演示，我们使用一个简单的字符级 tokenizer（实际应用建议用子词 tokenizer 如 BPE，但 TinyStories 自带了 GPT-2 tokenizer 的分词结果，可以通过 `datasets` 直接获取 token IDs）。

```python
from datasets import load_dataset
from torch.utils.data import DataLoader
from transformers import AutoTokenizer   # 使用 GPT-2 tokenizer

# 加载 TinyStories 数据集（取前 5000 条快速实验）
dataset = load_dataset("roneneldan/TinyStories", split="train[:5000]")

# 使用 GPT-2 tokenizer（因为 TinyStories 是用 GPT-2 tokenizer 生成的）
tokenizer = AutoTokenizer.from_pretrained("gpt2")
tokenizer.pad_token = tokenizer.eos_token   # 设置 pad token

def tokenize_function(examples):
    return tokenizer(examples["text"], truncation=True, max_seq_len=128, padding="max_length")

tokenized_dataset = dataset.map(tokenize_function, batched=True, remove_columns=["text"])
tokenized_dataset.set_format(type="torch", columns=["input_ids", "attention_mask"])

# 构建 DataLoader
dataloader = DataLoader(tokenized_dataset, batch_size=16, shuffle=True)
```

### 2.2 训练循环

```python
# 超参数
vocab_size = tokenizer.vocab_size
d_model = 128
num_heads = 4
num_layers = 4
max_seq_len = 128
dropout = 0.1
num_epochs = 5
learning_rate = 3e-4

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

model = GPT(vocab_size, d_model, num_heads, num_layers, max_seq_len, dropout).to(device)
optimizer = torch.optim.AdamW(model.parameters(), lr=learning_rate)

# 损失函数（忽略 padding 位置的损失）
loss_fn = nn.CrossEntropyLoss(ignore_index=tokenizer.pad_token_id)

model.train()
for epoch in range(num_epochs):
    total_loss = 0.0
    for batch in dataloader:
        input_ids = batch["input_ids"].to(device)   # (B, T)
        # 语言建模任务：预测下一个 token
        # 输入为 input_ids[:, :-1]，目标为 input_ids[:, 1:]
        logits = model(input_ids[:, :-1])           # (B, T-1, vocab_size)
        targets = input_ids[:, 1:]                   # (B, T-1)

        loss = loss_fn(logits.reshape(-1, vocab_size), targets.reshape(-1))

        optimizer.zero_grad()
        loss.backward()
        optimizer.step()

        total_loss += loss.item()

    avg_loss = total_loss / len(dataloader)
    print(f"Epoch {epoch+1:2d} | Loss: {avg_loss:.4f}")

print("训练完成。")
```

---



## 3. Customization 示例

上述代码提供了一个可运行的 decoder-only 训练框架，你可以在此基础上调整超参数或扩展为更复杂的模型（如添加 dropout、使用 RoPE 等）。

以下是对之前 Decoder-only Transformer 代码的修改，重点是在前馈网络（FFN）中引入**自定义的 SwiGLU 激活函数**，并使用 `torch.autograd.Function` 手动实现其正反向传播。

---

### 1. 自定义 SwiGLU 的 `autograd.Function`

SwiGLU 公式：  
$$
\text{SwiGLU}(a, b) = a \cdot \sigma(a) \cdot b
$$
其中 $\sigma$ 是 sigmoid 函数。  
输入张量 $a$ 和 $b$ 形状相同，输出为逐元素乘积。

```python
import torch
import torch.nn as nn
import torch.nn.functional as F

class SwiGLUFunction(torch.autograd.Function):
    @staticmethod
    def forward(ctx, a, b):
        """
        a, b: 形状相同的张量 (..., dim)
        返回: a * sigmoid(a) * b
        """
        sig_a = torch.sigmoid(a)          # 保存 sigmoid 值用于反向
        swish = a * sig_a                  # Swish 激活
        ctx.save_for_backward(a, b, sig_a, swish)
        return swish * b

    @staticmethod
    def backward(ctx, grad_output):
        a, b, sig_a, swish = ctx.saved_tensors
        # 梯度推导：
        #   c = swish * b
        #   dc/da = b * (d(swish)/da)
        #   d(swish)/da = sig_a + a * sig_a * (1 - sig_a)
        #   dc/db = swish
        grad_a = grad_output * b * (sig_a + a * sig_a * (1 - sig_a))
        grad_b = grad_output * swish
        return grad_a, grad_b
```

---

### 2. 在 DecoderLayer 中使用自定义 SwiGLU

将原来的 FFN 替换为两个线性层 + SwiGLU：

- 第一个线性层将输入从 `d_model` 映射到 `2 * dim_feedforward`（用于产生 $a$ 和 $b$）。
- 然后应用 `SwiGLUFunction.apply(a, b)`，输出维度为 `dim_feedforward`。
- 第二个线性层将结果投影回 `d_model`。

```python
class DecoderLayer(nn.Module):
    def __init__(self, d_model, num_heads, dim_feedforward, dropout=0.1):
        super().__init__()
        self.self_attn = CausalSelfAttention(d_model, num_heads, dropout)

        # 替换后的 FFN：两个线性层 + 自定义 SwiGLU
        self.ffn_proj = nn.Linear(d_model, dim_feedforward * 2, bias=False)
        self.ffn_out = nn.Linear(dim_feedforward, d_model, bias=False)

        self.norm1 = nn.LayerNorm(d_model)
        self.norm2 = nn.LayerNorm(d_model)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x):
        # 自注意力子层（Pre-Norm）
        residual = x
        x = self.norm1(x)
        x = self.self_attn(x)
        x = self.dropout(x)
        x = residual + x

        # FFN 子层（Pre-Norm）使用 SwiGLU
        residual = x
        x = self.norm2(x)
        proj = self.ffn_proj(x)                     # (B, T, 2*dim_feedforward)
        a, b = proj.chunk(2, dim=-1)                # 拆分为 a 和 b
        x = SwiGLUFunction.apply(a, b)               # 自定义激活
        x = self.ffn_out(x)
        x = self.dropout(x)
        x = residual + x
        return x
```

---

## 4. 关键点总结

- **自定义 Function**：通过 `torch.autograd.Function` 封装 SwiGLU 的前向和反向，使得该操作能无缝融入 PyTorch 的自动求导图。
- **反向传播的实现**：根据链式法则手动推导梯度公式，并在 `backward` 中返回对应输入的梯度。
- **模型集成**：在 FFN 中先用线性层扩展维度，然后拆分出 $a$ 和 $b$，应用自定义 SwiGLU，最后投影回原维度。
- **训练一致性**：修改后的模型在训练循环中与原生 PyTorch 操作无异，`loss.backward()` 会自动调用自定义的 `backward`。

这种自定义方式适合实现论文中的新型激活函数或算子，同时保持与 PyTorch 生态的完全兼容。

---



## 附录1：数据集推荐

针对Decoder-only架构（如GPT系列）的测试，我推荐以下几个**轻量级、快速迭代**的数据集。根据你的测试目的（是验证模型代码正确性，还是评估模型性能），可以分为两类：

---

### 1、用于快速训练和原型验证的数据集

这类数据集规模小、样本简单，能在几分钟到几小时内完成训练，适合验证模型实现是否正确、调试训练流程。

#### 1. **TinyStories**（强烈推荐）
- **简介**：由OpenAI研究人员发布的合成数据集，包含约**210万个**由GPT-3.5/GPT-4生成的简短儿童故事。
- **特点**：
  - 词汇量小（约1万个单词），句子结构简单
  - 故事有完整的叙事逻辑，即使小模型也能生成连贯文本
  - 可采样使用（如只用10万条故事），训练极快
- **适用场景**：
  - 验证Decoder-only架构的正确性
  - 测试因果掩码（causal masking）实现
  - 观察损失下降和生成质量
- **获取方式**：Hugging Face `roneneldan/TinyStories`

#### 2. **WikiText-2**
- **简介**：维基百科文章的子集，包含约**300万**个token。
- **特点**：
  - 真实文本，词汇量适中
  - 常用于语言建模基准测试
  - 比TinyStories稍难，但仍在轻量级范围内
- **适用场景**：测试模型在真实文本上的困惑度（perplexity）

---

### 2、用于轻量级评估和冒烟测试的数据集

这类数据集极小（几十到几百条样本），主要用于快速检查模型是否能产生合理输出、CI/CD流水线测试。

#### 1. **Tiny QA Benchmark++ (TQB++)** 
- **简介**：2025年新发布的超轻量级多语言问答测试集。
- **规模**：
  - 英语核心集仅**52个样本**，文件大小**小于20KB**
  - 包含10种语言的合成数据包
- **特点**：
  - 可在几秒内完成完整评估
  - 设计用于LLM管道的"单元测试"
  - 支持OpenAI-Evals、LangChain等格式
- **适用场景**：
  - PR门禁测试
  - 检查模型输出格式
  - 快速验证推理逻辑

#### 2. **DIETA 小型评估集** 
- **简介**：用于意大利语-英语翻译任务的轻量级测试集。
- **规模**：基于2025年WikiNews文章构建，包含**450个句子**。
- **适用场景**：测试模型的翻译或跨语言能力（如需要）

---

### 3、推荐组合使用方案

| 测试阶段     | 推荐数据集                | 规模     | 训练/评估时间 | 目的                  |
| ------------ | ------------------------- | -------- | ------------- | --------------------- |
| 代码调试     | TinyStories（采样1000条） | 约1-5MB  | 几分钟        | 验证前向/反向传播无误 |
| 训练流程验证 | TinyStories（1-10万条）   | 50-500MB | 1-4小时       | 观察损失下降趋势      |
| 功能测试     | TQB++                     | <20KB    | 几秒钟        | 检查生成质量          |
| 简单基准     | WikiText-2                | 约100MB  | 数小时        | 计算困惑度            |

---

### 4、使用示例（基于之前构建的Transformer层）

假设你已经实现了之前的`TransformerEncoderLayer`，可以将其组装成一个简化的Decoder-only模型，并用TinyStories训练：

```python
import torch
import torch.nn as nn
from datasets import load_dataset
from torch.utils.data import DataLoader

# 1. 构建一个极简GPT
class TinyGPT(nn.Module):
    def __init__(self, vocab_size=10000, d_model=128, num_heads=4, 
                 num_layers=4, max_seq_len=128):
        super().__init__()
        self.token_embedding = nn.Embedding(vocab_size, d_model)
        self.pos_embedding = nn.Embedding(max_seq_len, d_model)
        self.layers = nn.ModuleList([
            TransformerEncoderLayer(d_model, num_heads, d_model*4)
            for _ in range(num_layers)
        ])
        self.ln_f = nn.LayerNorm(d_model)
        self.lm_head = nn.Linear(d_model, vocab_size, bias=False)
        
    def forward(self, input_ids):
        seq_len = input_ids.size(1)
        pos_ids = torch.arange(seq_len, device=input_ids.device).unsqueeze(0)
        
        x = self.token_embedding(input_ids) + self.pos_embedding(pos_ids)
        for layer in self.layers:
            x = layer(x)  # 注意：需要修改之前的Layer以支持因果掩码
        x = self.ln_f(x)
        logits = self.lm_head(x)
        return logits

# 2. 加载TinyStories（仅用少量样本）
dataset = load_dataset("roneneldan/TinyStories", split="train[:10000]")

# 3. 训练循环（参考上一轮的optimizer使用）
model = TinyGPT()
optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)

for epoch in range(3):
    for batch in DataLoader(dataset, batch_size=16):
        # 简化：实际需tokenize
        input_ids = batch['text']  # 需转换为token ids
        logits = model(input_ids)
        loss = nn.CrossEntropyLoss()(logits.view(-1, logits.size(-1)), 
                                     input_ids.view(-1))
        
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
    
    print(f"Epoch {epoch}, Loss: {loss.item():.4f}")
```

---

### 5、总结建议

- **初次实现验证**：用**TinyStories**采样1000-5000条，确保模型能过拟合小样本
- **训练流程测试**：用**TinyStories** 1-10万条，观察损失稳定下降
- **快速功能测试**：用**TQB++** 在CI/CD中检查模型输出格式
- **轻量级基准**：用**WikiText-2**计算困惑度，与其他小模型对比

这些数据集都能在普通GPU（如RTX 3090/4090）上快速运行，非常适合你目前的实验阶段。

---

## 附录2，GPT Loss Function Implmentation

### GPT Transformer Loss Function: Next-Token Prediction Explained

---

#### 🎯 Core Training Objective: **Autoregressive Language Modeling**

> **Goal**: Given tokens `[x₀, x₁, ..., xₜ]`, predict the **next token** `xₜ₊₁`  
> **Loss**: Cross-entropy between predicted distribution and actual next token

---

#### 📐 Input/Output Alignment: What are Y and Ŷ?

##### Input Sequence (Training Example)
```python
input_ids = [1542, 312, 4567, 8901, 2345]  # ["The", "cat", "sat", "on", "the"]
# Shape: (B=1, L=5)
```

##### Target Labels (Y = Ground Truth)
```python
# Shift input LEFT by 1 position → Predict next token at each position
labels = input_ids[:, 1:]  # [312, 4567, 8901, 2345] 
# Shape: (B=1, L-1=4)
# Meaning:
#   Position 0 predicts token at position 1 ("cat")
#   Position 1 predicts token at position 2 ("sat")
#   Position 2 predicts token at position 3 ("on")
#   Position 3 predicts token at position 4 ("the")
#   Position 4 has NO target (nothing after "the")
```

##### Model Output (Ŷ = Predictions)
```python
logits = model(input_ids)  # Shape: (B=1, L=5, vocab_size=50257)

# For loss calculation, we take logits for positions 0-3 (predicting 1-4)
shift_logits = logits[:, :-1, :]  # Shape: (1, 4, 50257)
# Meaning:
#   shift_logits[0] = prediction distribution for "cat" (after "The")
#   shift_logits[1] = prediction distribution for "sat" (after "The cat")
#   shift_logits[2] = prediction distribution for "on"  (after "The cat sat")
#   shift_logits[3] = prediction distribution for "the" (after "The cat sat on")
```

---

##### 📊 Visual Alignment Diagram

```
Input Sequence:   [The]  [cat]  [sat]  [on]   [the]   ← input_ids (L=5)
Position Index:     0      1      2      3      4

Targets (Y):       (cat)  (sat)  (on)   (the)         ← labels (L-1=4)
                   ↑      ↑      ↑      ↑
Predictions (Ŷ):  Ŷ₀     Ŷ₁     Ŷ₂     Ŷ₃            ← shift_logits (L-1=4)

Causal Mask Ensures:
  Ŷ₀ sees ONLY [The]          → predicts "cat" ✓
  Ŷ₁ sees ONLY [The, cat]     → predicts "sat" ✓
  Ŷ₂ sees ONLY [The, cat, sat] → predicts "on"  ✓
  Ŷ₃ sees ONLY [The, cat, sat, on] → predicts "the" ✓
```

---

#### 🧮 Loss Calculation Step-by-Step

##### 1. **Cross-Entropy Loss per Position**
For each prediction position `i` (0 to L-2):
```python
# For position i predicting token "sat" (ID=4567)
logit_vector = shift_logits[0, i]        # Shape: (50257,)
true_token_id = labels[0, i]             # = 4567

# Cross-entropy loss for this position:
loss_i = -log( softmax(logit_vector)[true_token_id] )
```

##### 2. **Complete Loss Formula**
$$
\mathcal{L} = -\frac{1}{B \times (L-1)} \sum_{b=1}^{B} \sum_{t=0}^{L-2} \log P(x_{t+1}^{(b)} \mid x_{\leq t}^{(b)})
$$

Where:
- $B$ = batch size
- $L$ = sequence length
- $x_{t+1}^{(b)}$ = true next token for sequence $b$ at position $t$
- $P(\cdot)$ = model's predicted probability (after softmax)

##### 3. **PyTorch Implementation**
```python
import torch
import torch.nn.functional as F

# Forward pass
logits = model(input_ids)  # (B, L, vocab_size)

# Prepare targets and predictions
shift_logits = logits[..., :-1, :].contiguous()  # (B, L-1, vocab_size)
shift_labels = input_ids[..., 1:].contiguous()   # (B, L-1)

# Compute loss (ignores padding tokens if present)
loss = F.cross_entropy(
    shift_logits.view(-1, shift_logits.size(-1)),  # (B*(L-1), vocab_size)
    shift_labels.view(-1),                          # (B*(L-1),)
    ignore_index=-100  # Skip padded positions
)

print(f"Loss: {loss.item():.4f}")  # Example: 2.8417
```

---

### 🔑 Why This Trains for Next-Token Prediction

| Mechanism             | How It Works                          | Critical Role                                        |
| --------------------- | ------------------------------------- | ---------------------------------------------------- |
| **Causal Mask**       | Blocks future tokens in attention     | Ensures Ŷₜ depends ONLY on x₀...xₜ (not xₜ₊₁)        |
| **Label Shift**       | `labels = input_ids[:, 1:]`           | Creates explicit "predict next token" supervision    |
| **Per-Position Loss** | Loss computed for ALL positions 0→L-2 | Maximizes gradient signal (L-1 updates per sequence) |
| **Softmax + CE**      | Converts logits → probabilities       | Optimizes probability of CORRECT next token          |

---

### 🌰 Concrete Numerical Example

```python
# Input: "The cat sat" (3 tokens)
input_ids = torch.tensor([[1542, 312, 4567]])  # Shape: (1, 3)

# Model output logits (simplified vocab: ["the", "cat", "sat", "on"])
# Shape: (1, 3, 4) → We use first 2 positions for prediction
logits = torch.tensor([[
    [2.0, 1.0, 0.1, -1.0],  # Ŷ₀: prediction after "The"
    [0.5, 2.5, 1.0, 0.8],   # Ŷ₁: prediction after "The cat"
    [...]                   # Ŷ₂: ignored (no target)
]])

# Targets: shift input left
labels = torch.tensor([[312, 4567]])  # ["cat", "sat"] → IDs mapped to vocab indices [1, 2]

# Position 0 loss (predicting "cat" = index 1):
probs_0 = softmax([2.0, 1.0, 0.1, -1.0]) = [0.60, 0.22, 0.09, 0.04]
loss_0 = -log(0.22) = 1.514

# Position 1 loss (predicting "sat" = index 2):
probs_1 = softmax([0.5, 2.5, 1.0, 0.8]) = [0.08, 0.60, 0.13, 0.11]
loss_1 = -log(0.13) = 2.040

# Total loss = (1.514 + 2.040) / 2 = 1.777
```

**Key Insight**:  
The model learns that after "The" (high logit for "cat"=1.0), "cat" is likely → **lowers loss when correct token has high probability**.

---

### ⚠️ Critical Implementation Details

#### 1. **Causal Mask is Non-Negotiable**
```python
# Without causal mask → information leakage → cheating!
mask = torch.tril(torch.ones(L, L))  # Lower triangular matrix
# [[1, 0, 0],
#  [1, 1, 0],
#  [1, 1, 1]]
```
- If mask is broken → loss artificially low → model fails at inference

#### 2. **Padding Handling**
```python
# For variable-length sequences in batch:
input_ids = [
    [1542, 312, 4567, 8901, 0, 0],   # "The cat sat on" + padding
    [2341, 567, 1234, 0, 0, 0]       # "A dog ran" + padding
]
labels = input_ids shifted left, with padding set to -100
# Loss ignores positions where labels == -100
```

#### 3. **Why Not Predict Only Last Token?**
| Approach                | Gradient Signals | Training Speed   | Stability  |
| ----------------------- | ---------------- | ---------------- | ---------- |
| **All positions** (GPT) | L-1 per sequence | ✅ 10-100× faster | ✅ Stable   |
| Last token only         | 1 per sequence   | ❌ Extremely slow | ❌ Unstable |

> 💡 **Key insight**: Computing loss at *every position* provides dense gradient signals through all layers → enables training 96-layer networks.

---

### 📈 Training Dynamics Visualization

```
Step 0 (Random weights):
  Input: "The" → Predicts: ["a", "the", "and", ...] (uniform)
  Loss: ~10.8 (log(vocab_size))

Step 100:
  Input: "The" → Predicts: ["cat", "dog", "man", ...] (biased toward nouns)
  Loss: ~4.2

Step 500:
  Input: "The cat" → Predicts: ["sat", "jumped", "meowed", ...]
  Loss: ~2.1

Step 1000:
  Input: "The cat sat on the" → Predicts: ["mat", "floor", "bed", ...]
  Loss: ~1.3
```

---

### ✅ Summary: Y vs Ŷ

| Symbol   | Name          | Shape         | Content                                     | Role                             |
| -------- | ------------- | ------------- | ------------------------------------------- | -------------------------------- |
| **Y**    | Target Labels | `(B, L-1)`    | Actual next tokens (`input_ids[:, 1:]`)     | Ground truth supervision         |
| **Ŷ**    | Predictions   | `(B, L-1, V)` | Logits before softmax (`logits[:, :-1, :]`) | Model's next-token guesses       |
| **P(Ŷ)** | Probabilities | `(B, L-1, V)` | After softmax                               | Used internally by cross-entropy |
| **Loss** | Scalar        | `()`          | Mean cross-entropy                          | Optimization objective           |

---

### 💡 Why This Works So Well

1. **Massively Parallel Training**: Compute L-1 predictions simultaneously (vs RNN's sequential bottleneck)
2. **Dense Gradient Flow**: Every layer receives gradients from all positions
3. **Causal Consistency**: Training matches inference (both predict next token autoregressively)
4. **Scalable Supervision**: No human labels needed—language itself provides targets

> 🚀 **The magic**: By framing language modeling as "predict next token given history," transformers learn rich world knowledge, syntax, reasoning, and style—all from raw text. The loss function is deceptively simple, but the emergent capabilities are profound.