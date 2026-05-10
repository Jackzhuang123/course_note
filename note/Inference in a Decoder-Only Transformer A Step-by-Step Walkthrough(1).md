[TOC]



# Inference in a Decoder-Only Transformer: A Step-by-Step Walkthrough



In this article, we'll trace a single forward pass during inference in a decoder‑only transformer (like GPT). We'll use concrete tensor dimensions and follow the data from raw token IDs all the way to output logits. This will give you a clear mental model of how the model processes a sequence and how the autoregressive generation loop works.

We'll assume the following hyperparameters (common for a small transformer):

- **Vocabulary size** $ V = 10{,}000 $
- **Model dimension** $ d_{\text{model}} = 512 $
- **Attention head dimension** $ d_k = 64 $ (we'll use single‑head for simplicity, but multi‑head is an obvious extension)
- **Feed‑forward hidden dimension** $ d_{\text{ff}} = 2048 $
- **Number of decoder layers** $ L = 6 $
- **Maximum sequence length** $ T_{\text{max}} = 128 $

During inference, we feed in a batch of input sequences. Let's take a concrete example:

- Batch size $ B = 2 $
- Current sequence length $ T = 10 $ (we have 10 tokens so far)

---

## 1. From Token IDs to Embeddings

The input to the model is a tensor of token IDs:

```
input_ids.shape = [2, 10]   # (batch, sequence length)
```

Each entry is an integer between 0 and 9999 (vocab size).

### Token Embedding

A learned embedding matrix `token_embed` of shape `[V, d_model] = [10000, 512]` maps each token ID to a dense vector.  
The operation is a simple lookup:

```
x = token_embed(input_ids)   # [2, 10, 512]
```

### Positional Embedding

Because the model has no inherent notion of order, we add positional information. We use learned positional embeddings: a matrix `pos_embed` of shape `[T_max, d_model] = [128, 512]`. For the current sequence of length 10, we take the first 10 position embeddings:

```
positions = torch.arange(0, 10).unsqueeze(0)   # [1, 10]
pos = pos_embed(positions)                      # [1, 10, 512] (broadcastable to batch)
x = x + pos                                     # [2, 10, 512]
```

Now `x` contains the input representation ready for the decoder layers.

---

## 2. Through the Decoder Layers (Repeated for L = 6)

Each decoder layer consists of:

- Layer normalisation (pre‑norm)
- Causal (masked) multi‑head attention (here single‑head for clarity)
- Residual connection
- Layer normalisation
- SwiGLU feed‑forward network
- Residual connection

We'll go through one layer in detail.

### 2.1 First LayerNorm

```
x_norm = layer_norm_1(x)   # [2, 10, 512]
```

Layer norm operates on the last dimension, normalising each feature vector independently. It has learnable parameters `weight` and `bias` (both `[512]`).

### 2.2 Causal Attention (Single‑Head)

In our custom attention, we first project the input to queries, keys, and values using three linear layers (no bias):

- `W_Q` of shape `[d_k, d_model] = [64, 512]` → output `Q = x_norm @ W_Q.T` gives `[2, 10, 64]`
- Similarly `K` and `V` each `[2, 10, 64]`

Now we compute scaled dot‑product attention:

**Step 1: Scores**

```
scores = Q @ K.transpose(-2, -1)          # [2, 10, 10]
scores = scores / sqrt(d_k) = scores / 8  # scale factor = 1/8
```

**Step 2: Causal mask**

We create an upper‑triangular matrix of `-inf` for positions where query index < key index (future tokens):

```
mask = [[0, -inf, -inf, ...],
        [0,   0,  -inf, ...],
        [0,   0,    0,  ...]]   # shape [10, 10]
```

Add this mask to scores (broadcast over batch):

```
scores = scores + mask   # [2, 10, 10]
```

**Step 3: Softmax**

```
attn = softmax(scores, dim=-1)   # [2, 10, 10]
```

Rows now sum to 1, and any position that attended to the future has probability zero.

**Step 4: Output**

```
attn_out = attn @ V   # [2, 10, 64]
```

**Step 5: Output Projection (to match d_model)**

In a proper transformer, after multi‑head attention we project back to the model dimension:

```
W_O = [512, 64]   # output projection weight
attn_out = attn_out @ W_O.T   # [2, 10, 512]
```

**Step 6: Residual Connection**

```
x = x + attn_out   # [2, 10, 512]
```

### 2.3 Second LayerNorm and SwiGLU FFN

```
x_norm2 = layer_norm_2(x)   # [2, 10, 512]
```

**SwiGLU**:

- First linear: `hidden = x_norm2 @ W1.T + b1` where `W1` is `[2*d_ff, d_model] = [4096, 512]`. So `hidden` becomes `[2, 10, 4096]`.
- Split into two halves: `gate, value = hidden.chunk(2, dim=-1)` → each `[2, 10, 2048]`.
- SiLU activation on value: `silu_value = value * sigmoid(value)`.
- Gating: `gated = gate * silu_value` → `[2, 10, 2048]`.
- Second linear: `ffn_out = gated @ W2.T + b2` where `W2` is `[d_model, d_ff] = [512, 2048]`. Output `[2, 10, 512]`.

**Residual Connection**:

```
x = x + ffn_out   # [2, 10, 512]
```

This completes one decoder layer. After all 6 layers, we have a transformed representation.

---

## 3. Final LayerNorm and Output Projection

After the last decoder layer, we apply a final layer norm:

```
x = layer_norm_final(x)   # [2, 10, 512]
```

Then we project to vocabulary size:

```
logits = x @ output_proj.weight.T + output_proj.bias   # [2, 10, 10000]
```

Here `output_proj` is a linear layer with weight `[10000, 512]` and optional bias.

The logits are the unnormalised scores for each token in the vocabulary, for every position in the sequence.

---

## 4. Autoregressive Generation During Inference

In a typical generation task, we start with a prompt (e.g., a few tokens) and then predict the next token one by one. The process is:

1. **Feed the current sequence** (prompt) into the model → get logits for **all positions**.
2. **Take the logits of the last token** (shape `[B, V]`).
3. Optionally apply **temperature scaling** and/or **top‑k filtering**.
4. **Sample a token** from the resulting probability distribution.
5. **Append the new token** to the sequence.
6. **Repeat** until we reach the desired length or an end‑of‑sequence token.

Importantly, because of the causal mask, the model never looks ahead. When we append the new token, the next forward pass will include it, and the mask ensures it only attends to previous tokens (including the newly generated one).

### Generation Loop

```
prompt = [t1, t2, ..., tp]   # [1, p]
generated = prompt.clone()
for _ in range(max_new_tokens):
    logits = model(generated)                # [1, seq_len, vocab]
    next_logits = logits[:, -1, :]            # [1, vocab]
    
    # Optional: temperature, top-k
    probs = softmax(next_logits / temperature)
    next_token = multinomial(probs, 1)        # [1, 1]
    generated = concat(generated, next_token)
```

### Key Points

- Causal mask prevents looking ahead
- Last token logits predict next token
- Sampling introduces randomness

### Example with Our Dimensions

Suppose we have a prompt of length 5 for batch size 1:

| Step | Operation                       | Shape           |
| ---- | ------------------------------- | --------------- |
| 1    | Input prompt                    | `[1, 5]`        |
| 2    | Forward pass → logits           | `[1, 5, 10000]` |
| 3    | Last token logits               | `[1, 10000]`    |
| 4    | Sample next token ID (e.g., 42) | scalar          |
| 5    | New sequence                    | `[1, 6]`        |
| 6    | Feed back into model → repeat   |                 |

This loop continues until we have generated, say, 50 new tokens.

---

## 5. Summary of Tensor Shapes

| Step  | Operation                | Input Shape                   | Output Shape     | Key Parameters           |
| ----- | ------------------------ | ----------------------------- | ---------------- | ------------------------ |
| **1** | Token embedding          | `[B, T]`                      | `[B, T, 512]`    | Embedding `[10000, 512]` |
| **2** | Add positional embedding | `[B, T, 512]`                 | `[B, T, 512]`    | Pos embed `[128, 512]`   |
| **3** | **Decoder layer (×L)**   | `[B, T, 512]`                 | `[B, T, 512]`    | **Per layer:**           |
|       | • LayerNorm1             | `[B, T, 512]`                 | `[B, T, 512]`    | Weight/bias `[512]`      |
|       | • Q projection           | `[B, T, 512]`                 | `[B, T, 64]`     | `W_Q [64, 512]`          |
|       | • K projection           | `[B, T, 512]`                 | `[B, T, 64]`     | `W_K [64, 512]`          |
|       | • V projection           | `[B, T, 512]`                 | `[B, T, 64]`     | `W_V [64, 512]`          |
|       | • Attention scores       | `[B, T, 64]` ×3               | `[B, T, T]`      | Scale = 1/√64            |
|       | • Attention output       | `[B, T, T]`, `[B, T, 64]`     | `[B, T, 64]`     |                          |
|       | • Output projection      | `[B, T, 64]`                  | `[B, T, 512]`    | `W_O [512, 64]`          |
|       | • Residual add           | `[B, T, 512]` + `[B, T, 512]` | `[B, T, 512]`    |                          |
|       | • LayerNorm2             | `[B, T, 512]`                 | `[B, T, 512]`    | Weight/bias `[512]`      |
|       | • SwiGLU first linear    | `[B, T, 512]`                 | `[B, T, 4096]`   | `W1 [4096, 512]`         |
|       | • Split & gate           | `[B, T, 4096]`                | 2×`[B, T, 2048]` |                          |
|       | • SiLU & gating          | `[B, T, 2048]` ×2             | `[B, T, 2048]`   |                          |
|       | • SwiGLU second linear   | `[B, T, 2048]`                | `[B, T, 512]`    | `W2 [512, 2048]`         |
|       | • Residual add           | `[B, T, 512]` + `[B, T, 512]` | `[B, T, 512]`    |                          |
| **4** | Final LayerNorm          | `[B, T, 512]`                 | `[B, T, 512]`    | Weight/bias `[512]`      |
| **5** | Output projection        | `[B, T, 512]`                 | `[B, T, 10000]`  | Linear `[10000, 512]`    |

---

## 6. Why This Flow Works

- **Causal masking** ensures the model is autoregressive: predictions for token `i` depend only on tokens `< i`. This property is preserved even when we append new tokens.
- **Residual connections** allow gradients to flow easily during training and help with the vanishing gradient problem.
- **Layer normalisation** stabilises the activations.
- **SwiGLU** provides a more expressive activation than a simple ReLU, often leading to better performance.

By understanding the exact flow of tensors, you can debug your model, optimise its implementation, and extend it with advanced features like multi‑head attention, caching of keys/values during generation, or different positional encodings.

---

## 7. Visual Summary of the Inference Flow

```
Input Tokens: [B, T]
       ↓
Token Embedding: [B, T, 512]
       ↓
Add Positional Embeddings: [B, T, 512]
       ↓
┌─────────────────────────────────────┐
│  Decoder Layer 1 (repeated L times) │
│  ┌───────────────────────────────┐  │
│  │ LayerNorm                     │  │
│  │      ↓                        │  │
│  │ QKV Projections: [B,T,64]×3   │  │
│  │      ↓                        │  │
│  │ Causal Attention + Mask       │  │
│  │      ↓                        │  │
│  │ Output Projection: [B,T,512]  │  │
│  │      ↓                        │  │
│  │ Residual Add                  │  │
│  └───────────────────────────────┘  │
│            ↓                         │
│  ┌───────────────────────────────┐  │
│  │ LayerNorm                     │  │
│  │      ↓                        │  │
│  │ SwiGLU FFN:                   │  │
│  │ • Linear to 4096              │  │
│  │ • Split → gate(2048)/value    │  │
│  │ • SiLU on value               │  │
│  │ • Gate multiply               │  │
│  │ • Linear back to 512          │  │
│  │      ↓                        │  │
│  │ Residual Add                  │  │
│  └───────────────────────────────┘  │
└─────────────────────────────────────┘
       ↓
Final LayerNorm: [B, T, 512]
       ↓
Output Projection: [B, T, 10000]
       ↓
Logits for each position
       ↓
Take last position logits: [B, 10000]
       ↓
Apply temperature / top-k
       ↓
Sample next token
       ↓
Append to sequence and repeat
```

---

## 8. Memory and Parameter Count

For those interested in the scale:

| Component             | Parameter Shape | Number of Parameters       |
| --------------------- | --------------- | -------------------------- |
| Token embedding       | `[10000, 512]`  | 5,120,000                  |
| Positional embedding  | `[128, 512]`    | 65,536                     |
| **Per decoder layer** |                 |                            |
| • LayerNorm1          | `[512] + [512]` | 1,024                      |
| • Q projection        | `[64, 512]`     | 32,768                     |
| • K projection        | `[64, 512]`     | 32,768                     |
| • V projection        | `[64, 512]`     | 32,768                     |
| • Output projection   | `[512, 64]`     | 32,768                     |
| • LayerNorm2          | `[512] + [512]` | 1,024                      |
| • SwiGLU W1           | `[4096, 512]`   | 2,097,152                  |
| • SwiGLU b1           | `[4096]`        | 4,096                      |
| • SwiGLU W2           | `[512, 2048]`   | 1,048,576                  |
| • SwiGLU b2           | `[512]`         | 512                        |
| **Total per layer**   |                 | 3,283,456                  |
| **6 layers total**    |                 | 19,700,736                 |
| Final LayerNorm       | `[512] + [512]` | 1,024                      |
| Output projection     | `[10000, 512]`  | 5,120,000                  |
| **Grand total**       |                 | **~30 million parameters** |

This is a small model by today's standards (GPT-2 small is 124M), but the structure scales up directly.

---



# Temperature Scaling and Top‑k Filtering: How the Next Token Is Selected

After a forward pass through the decoder‑only transformer, we obtain **logits** for the last token. These logits are raw, unnormalized scores for every token in the vocabulary. The next step is to convert these logits into a probability distribution and then choose the next token. Two common techniques used to shape this distribution are **temperature scaling** and **top‑k filtering**. They control the randomness and quality of generated text.

---

## 1. From Logits to Probabilities (Softmax)

Given a vector of logits $ \mathbf{z} = [z_1, z_2, \dots, z_V] $ for a vocabulary of size $ V $, the standard softmax function produces probabilities:

$$
p_i = \frac{e^{z_i}}{\sum_{j=1}^{V} e^{z_j}}.
$$

The token with the highest probability is the **greedy** choice (argmax). However, pure greedy decoding often leads to repetitive or dull text. To introduce randomness and improve diversity, we sample from the distribution instead of always taking the most likely token.

---

## 2. Temperature Scaling

Temperature scaling modifies the logits **before** the softmax. It divides each logit by a temperature parameter $ T > 0 $:

$$
z'_i = \frac{z_i}{T}.
$$

Then the softmax is applied to the scaled logits:

$$
p_i = \frac{e^{z_i / T}}{\sum_{j=1}^{V} e^{z_j / T}}.
$$

### How Temperature Affects the Distribution

- **Low temperature ($ T < 1 $)**: Makes the distribution **sharper**. High logits become even higher relative to low ones, so the probability mass concentrates on the most likely tokens. As $ T \to 0 $, the distribution approaches a one‑hot vector (greedy choice).
- **High temperature ($ T > 1 $)**: Makes the distribution **softer** or more uniform. Differences between logits are reduced, giving lower‑probability tokens a better chance. As $ T \to \infty $, the distribution becomes uniform over all tokens.
- **$ T = 1 $**: Standard softmax.

**Example**: Suppose logits for three tokens are [2.0, 1.0, 0.1].

| Temperature | Scaled Logits    | Probabilities      |
| ----------- | ---------------- | ------------------ |
| T = 0.5     | [4.0, 2.0, 0.2]  | [0.88, 0.12, 0.00] |
| T = 1.0     | [2.0, 1.0, 0.1]  | [0.66, 0.24, 0.10] |
| T = 2.0     | [1.0, 0.5, 0.05] | [0.41, 0.33, 0.26] |

Lower temperature makes the top token much more likely; higher temperature gives a more balanced chance.

---

## 3. Top‑k Filtering

Top‑k filtering restricts the sampling pool to only the **k** tokens with the highest logits. All other tokens are effectively ignored by setting their probabilities to zero.

**Steps:**

1. Take the logits $ \mathbf{z} $.
2. Identify the indices of the top $ k $ values (largest logits).
3. Create a new vector $ \mathbf{z}^{\text{topk}} $ where:
   - For indices in the top‑k, keep the original logits (or optionally scale them by temperature first).
   - For all other indices, set the logit to $-\infty$ (so that after softmax their probability becomes zero).
4. Apply softmax to obtain probabilities only over the top‑k tokens.
5. Sample from this truncated distribution.

**Why top‑k?** It prevents the model from considering very unlikely tokens that could derail the generation. Typical values of $ k $ range from 40 to 100 for large vocabularies.

**Example** (continuing from above, with T=1): logits = [2.0, 1.0, 0.1, -0.5, -1.0] for 5 tokens. With $ k = 3 $:

- Top‑3 logits: 2.0 (token A), 1.0 (B), 0.1 (C).
- Set others to $-\infty$: [2.0, 1.0, 0.1, -inf, -inf].
- Softmax: probabilities [0.66, 0.24, 0.10, 0, 0].
- Sample from {A, B, C} with those probabilities.

---

## 4. Combining Temperature and Top‑k

In practice, temperature scaling is often applied **before** top‑k filtering, though the order can be swapped (both are linear operations on logits). The typical pipeline is:

1. **Scale logits** by temperature: $ z'_i = z_i / T $.
2. **Apply top‑k**: keep only the $ k $ largest scaled logits; set the rest to $ -\infty $.
3. **Compute softmax** to get probabilities.
4. **Sample** a token from this distribution (using `torch.multinomial` or similar).

This gives you fine control: temperature adjusts the overall sharpness, and top‑k cuts off the long tail of very unlikely tokens.

---

## 5. Step‑by‑Step Example with Numbers

Assume vocabulary size $ V = 6 $ and we have the following logits from the model for the last token:

| Token | Logit |
| ----- | ----- |
| A     | 3.0   |
| B     | 2.5   |
| C     | 1.0   |
| D     | 0.5   |
| E     | -1.0  |
| F     | -2.0  |

We set **temperature $ T = 0.8 $** and **top‑k = 3**.

### Step 1: Apply Temperature Scaling
$$
z'_i = z_i / 0.8
$$

| Token | Logit | Scaled Logit |
| ----- | ----- | ------------ |
| A     | 3.0   | 3.75         |
| B     | 2.5   | 3.125        |
| C     | 1.0   | 1.25         |
| D     | 0.5   | 0.625        |
| E     | -1.0  | -1.25        |
| F     | -2.0  | -2.5         |

### Step 2: Top‑k Filtering (k=3)
Identify the 3 largest scaled logits: A (3.75), B (3.125), C (1.25).  
Set all others to $-\infty$:

| Token | Filtered Logit |
| ----- | -------------- |
| A     | 3.75           |
| B     | 3.125          |
| C     | 1.25           |
| D     | -∞             |
| E     | -∞             |
| F     | -∞             |

### Step 3: Softmax
Compute probabilities over the non‑$-\infty$ tokens:

$$
\text{sum} = e^{3.75} + e^{3.125} + e^{1.25} \approx 42.52 + 22.76 + 3.49 = 68.77
$$

| Token | Probability           |
| ----- | --------------------- |
| A     | 42.52 / 68.77 ≈ 0.618 |
| B     | 22.76 / 68.77 ≈ 0.331 |
| C     | 3.49 / 68.77 ≈ 0.051  |
| D     | 0                     |
| E     | 0                     |
| F     | 0                     |

### Step 4: Sample
We now randomly draw a token according to these probabilities. For example:

- Generate a random number $ r $ uniformly between 0 and 1.
- If $ r < 0.618 $, choose A.
- Else if $ r < 0.618 + 0.331 = 0.949 $, choose B.
- Else choose C.

Suppose $ r = 0.85 $: we select token **B**.

---

## 6. Why Use These Techniques?

- **Temperature** gives a continuous knob to control the “creativity” vs. “conservativeness” of the model.
- **Top‑k** prevents the model from wasting probability on extremely unlikely tokens that are often nonsensical, improving coherence.
- Together, they allow high‑quality generation that is both diverse and plausible.

Without any filtering, sampling from the full distribution can occasionally pick a very low‑probability token, leading to unnatural output. With greedy decoding (argmax), the text becomes repetitive. Temperature and top‑k strike a balance.

---

## 7. Implementation in PyTorch

```python
def sample_next_token(logits, temperature=1.0, top_k=None):
    # logits: [batch_size, vocab_size]
    if temperature != 1.0:
        logits = logits / temperature

    if top_k is not None:
        # Get top-k values and indices
        top_k_values, top_k_indices = torch.topk(logits, top_k, dim=-1)
        # Create a new tensor filled with -inf
        filtered_logits = torch.full_like(logits, float('-inf'))
        # Scatter top-k values back
        filtered_logits.scatter_(-1, top_k_indices, top_k_values)
        logits = filtered_logits

    probs = torch.softmax(logits, dim=-1)
    next_token = torch.multinomial(probs, num_samples=1)  # [batch_size, 1]
    return next_token
```

This function first scales by temperature, then applies top‑k filtering, computes probabilities, and finally samples one token per batch element.

---

## Summary

- **Temperature** scales logits to sharpen or soften the probability distribution.
- **Top‑k** restricts sampling to the k most likely tokens.
- The next token is selected by sampling from the resulting probability distribution, introducing controlled randomness.
- These techniques are essential for generating high‑quality, diverse text with transformer models.

---



# GPT 推理的初始步骤

对于 GPT 这类仅解码器（decoder‑only）的 Transformer 模型，推理过程是自回归的：每次预测一个 token，然后将新生成的 token 作为下一步的输入。但在最开始、还没有任何生成结果时，模型看到的初始输入是什么？这取决于我们是做**无条件生成**（没有用户提示）还是**有条件生成**（有用户提示）。

---

## 1. 无条件生成（从头开始生成）

当没有提供任何提示时，模型需要一个初始“种子”来启动生成循环。典型的方法是使用一个**特殊的起始标记**（beginning‑of‑sequence token），例如 GPT‑2 / GPT‑3 中使用 `<|endoftext|>`，某些模型中用 `<s>`，或者模型在训练时学会当作序列开头的虚拟 token。

### 工作方式：
- 分词器通常处理空字符串或直接返回这个特殊起始 token。
- 得到的 token ID 列表作为初始输入（通常长度为 1）。
- 这个单 token 输入经过模型（预填充阶段）计算出它的隐藏状态。
- 模型根据该 token 的 logits 采样，生成文本的第一个实际 token。

### 示例（GPT‑2 风格）：
- 起始 token `<|endoftext|>` 对应的 ID 为 50256。
- 初始输入为 `[50256]`（只包含 BOS token 的列表）。
- 模型处理这个 token，然后生成第一个 token。

一些库（如 HuggingFace Transformers）在 `generate()` 时，如果 `inputs` 为空且 tokenizer 有 `bos_token`，会自动添加该起始 token。

---

## 2. 有条件生成（带用户提示）

如果用户提供了一个提示（例如 `"法国的首都是"`），初始输入就是**提示分词后的 token 序列**（有时会根据模型需要额外添加特殊 token）。模型一次性处理整个提示（预填充阶段），然后逐 token 生成后续内容。

### 步骤：
1. 将提示字符串分词 → token ID 列表。
2. 根据需要，可能在开头添加 BOS token（若模型期望），或在结尾添加 EOS token（辅助生成终止）。
3. 得到的 token 序列作为初始输入。
4. 模型对整个序列进行一次前向传播（使用 KV 缓存），得到最后一个 token 的隐藏状态。
5. 从该隐藏状态中采样得到第一个生成 token。

### 示例：
- 提示：`"法国的首都是"`
- 分词（假设 GPT‑2 风格分词器）：`[112, 47, 159, 126, 75]`（实际 ID 取决于具体模型，此处仅为示意）
- 初始输入：`[112, 47, 159, 126, 75]`（不额外添加 BOS）
- 模型处理这 5 个 token，然后预测第一个生成 token（例如 `" 巴黎"`）。

---

## 3. 特殊 token 的角色

不同模型对起始 token 的处理略有不同：

| 模型            | BOS token       | 用法                                                         |
| --------------- | --------------- | ------------------------------------------------------------ |
| GPT‑2 / GPT‑3   | `<|endoftext|>` | 无条件生成时作为起始；有条件生成时通常不加。                 |
| LLaMA / Mistral | `<s>`           | 无论无条件还是有条件生成，通常会加在开头。                   |
| 部分模型        | 无              | 模型训练时就处理序列第一个 token 的预测，因此初始输入不能为空，必须至少有一个 token。 |

在实际使用中，HuggingFace 的 `generate()` 会自动处理：
- 如果 `inputs` 为 `None` 且 tokenizer 有 `bos_token`，则使用它。
- 如果提供了提示，则分词后作为 `input_ids`。

---

## 4. 总结

- **无条件生成**：初始输入为一个特殊的起始 token（BOS），模型已学会将其识别为序列开头。
- **有条件生成**：初始输入为用户提示的分词结果，必要时在开头添加 BOS token（取决于模型训练方式）。
- 初始输入之后，进入自回归循环：每生成一个新 token 就将其追加到输入中，重复直到遇到结束 token 或达到长度限制。

这个初始输入对应推理中的**预填充阶段**——这是唯一一次模型一次性处理多于一个 token 的前向传播（除非使用批量生成）。

---



# 推理中的预填充阶段（Prefill Phase）详解

在自回归 Transformer 的推理过程中，**预填充阶段**是指**第一次前向传播**，用于一次性处理整个用户输入提示（或初始起始 token）。这一阶段为后续的逐 token 生成奠定基础，是整个推理流程的关键开端。

---

## 1. 预填充阶段的目的

预填充阶段的核心目标是：

1. **将输入提示的所有 token 编码为隐藏状态**，让模型理解上下文。
2. **初始化并填充 KV 缓存**，存储每个 token 的 Key 和 Value 向量，供后续生成时高效使用。
3. **生成第一个输出 token**（即提示后的第一个新 token）。

如果没有预填充，后续的生成阶段将无法获得任何上下文信息，也无法利用 KV 缓存加速。

---

## 2. 何时发生预填充？

- **有条件生成**：用户提供了一个提示（如 `"法国的首都是"`），预填充阶段处理这个提示的所有 token。
- **无条件生成**：模型使用一个起始 token（如 `<s>` 或 `<|endoftext|>`）作为输入，预填充阶段就只处理这一个 token。

无论哪种情况，预填充阶段都只在生成循环的**最开始执行一次**。

---

## 3. 预填充阶段的计算过程

假设用户输入的提示包含 \( L \) 个 token，token IDs 为 \( t_1, t_2, \dots, t_L \)。

### 3.1 嵌入与位置编码

- 通过 token 嵌入矩阵 \( E \)，每个 token ID 被映射为 \( d_{\text{model}} \) 维的向量。
- 加上位置编码（通常是可学习的或正弦余弦固定编码），得到输入矩阵：
  \[
  \mathbf{X}^{(0)} \in \mathbb{R}^{L \times d_{\text{model}}}
  \]

### 3.2 通过所有 Transformer 层

输入矩阵依次通过 \( N \) 个 Transformer 块。每个块内包含：

- **因果多头自注意力**：由于是自回归，每个 token 只能看到它自身及之前的 token，不能看到未来的 token。这通过**因果掩码**实现。
- **前馈网络**：对每个 token 独立处理。
- **残差连接与层归一化**。

在每一层的自注意力中，模型会计算出所有 token 的 Key 和 Value，并**将这些向量存入 KV 缓存**。

**关键点**：因为输入有 \( L \) 个 token，所以自注意力计算是 **\( L \) 个 query 与 \( L \) 个 key 的点积**，复杂度为 \( O(L^2 \cdot d_k) \)。但由于是并行计算，这一阶段充分利用了 GPU 的并行能力。

### 3.3 因果掩码的作用

在自注意力计算中，对于第 \( i \) 个 token，其 query 与所有 \( j \le i \) 的 key 计算分数，而与 \( j > i \) 的 key 的分数被设为 \(-\infty\)（通过掩码）。这样保证了模型不会“偷看”未来。

### 3.4 计算最后一个 token 的 logits

经过所有 Transformer 层后，我们得到最后一层的输出矩阵 \(\mathbf{H} \in \mathbb{R}^{L \times d_{\text{model}}}\)。  
只取最后一个 token（位置 \( L \)）的隐藏状态 \(\mathbf{h}_L\)，通过语言模型头（LM Head）得到 logits：
\[
\mathbf{logits} = \mathbf{h}_L W_{\text{lm}}^\top + \mathbf{b}_{\text{lm}} \in \mathbb{R}^{V}
\]
然后通过 softmax 和采样策略（如 top‑k）得到第一个生成 token \( t_{L+1} \)。

### 3.5 KV 缓存的内容

在预填充阶段结束时，KV 缓存中存储了：
- 所有 \( L \) 个 token 的 Key 矩阵 \(\mathbf{K}_{\text{cache}} \in \mathbb{R}^{L \times d_k}\)（对于每个头，实际是多个矩阵）
- 所有 \( L \) 个 token 的 Value 矩阵 \(\mathbf{V}_{\text{cache}} \in \mathbb{R}^{L \times d_v}\)

这些缓存在后续的生成阶段会不断被追加，而不会被重新计算。

---

## 4. 预填充阶段 vs. 生成阶段

| 特性           | 预填充阶段                                 | 生成阶段（每一步）                           |
| -------------- | ------------------------------------------ | -------------------------------------------- |
| **输入**       | 整个提示（\( L \) 个 token）               | 仅上一个新生成的 token（1 个 token）         |
| **计算模式**   | 并行处理所有 token                         | 串行处理，每次只计算一个 token               |
| **KV 缓存**    | 初始填充（计算并存储所有 K/V）             | 追加新 token 的 K/V，使用缓存中的旧 K/V      |
| **注意力计算** | \( L \) 个 query 与 \( L \) 个 key（掩码） | 1 个 query 与 \( L+ \) 个 key（缓存 + 当前） |
| **复杂度**     | \( O(L^2 \cdot d_k) \)                     | 每步 \( O(L \cdot d_k) \)，逐步增长          |
| **目的**       | 初始化上下文，生成第一个新 token           | 逐个生成后续 token                           |

---

## 5. 为什么预填充阶段很重要？

- **高效性**：如果没有预填充，生成阶段必须每次都重新计算所有历史 token 的 K/V，导致 \( O(L^2) \) 的复杂度，而预填充一次计算 + 增量更新的方法将总复杂度降为 \( O(L^2 + (T-L) \cdot L) \)，其中 \( T \) 是最终序列长度。
- **正确性**：预填充阶段使用的因果掩码保证了自回归的性质，使得模型对提示的理解与训练时一致。
- **实用性**：所有主流推理引擎（如 HuggingFace、vLLM、TensorRT‑LLM）都实现了预填充阶段来加速生成。

---

## 6. 一个简单例子

假设提示为 `"The capital of France is"`，分词后得到 5 个 token。

- **预填充阶段**：
  1. 将这 5 个 token 的嵌入输入模型。
  2. 模型并行计算所有 token 的隐藏状态，同时生成每个 token 的 K/V 并存入缓存。
  3. 用第 5 个 token 的隐藏状态预测下一个 token（例如 `" Paris"`）。
  4. 输出第一个生成 token，KV 缓存大小为 5。

- **生成阶段第一步**：
  1. 输入新 token `" Paris"`（1 个 token）。
  2. 它的 query 与缓存中 5 个 key 以及自己的 key 计算注意力，得到输出。
  3. 新 token 的 K/V 追加到缓存，缓存大小变为 6。
  4. 预测下一个 token。

如此循环，直到生成结束。

---

## 7. 总结

预填充阶段是 Transformer 推理的**起点**，它一次性处理所有输入 token，初始化 KV 缓存，并产生第一个输出 token。这一阶段充分利用了并行计算，为后续高效的自回归生成打下了基础。理解预填充阶段对于优化推理性能、调试模型行为以及设计高效的部署方案都至关重要。
