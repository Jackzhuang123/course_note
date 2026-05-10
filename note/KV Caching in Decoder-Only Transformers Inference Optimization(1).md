# KV Caching in Decoder-Only Transformers: Inference Optimization

In autoregressive generation (predicting one token at a time), the model repeatedly runs forward passes. Without optimization, each forward pass recomputes the attention keys and values for **all previous tokens** – even though they haven’t changed. This is wasteful and makes generation slow, especially for long sequences.

**KV caching** (also called key‑value cache) is a technique that stores the computed keys and values from previous steps and reuses them, eliminating redundant computation. This is the standard optimisation used in all modern transformer‑based language models (like GPT, LLaMA, etc.) during inference.

---

## 1. The Problem: Redundant Computation

Consider an autoregressive generation loop:

```python
generated = [t1, t2, ..., tp]   # prompt of length p
for _ in range(max_new_tokens):
    logits = model(generated)    # forward pass on whole sequence
    next_token = sample(logits[:, -1, :])
    generated.append(next_token)
```

At step 1, the input length is `p`. At step 2, it’s `p+1`, step 3: `p+2`, etc.

In each forward pass, every decoder layer computes:

- Queries **Q**, Keys **K**, Values **V** from the entire input.
- Then attention: `softmax(Q @ K^T / sqrt(d_k)) @ V`.

Notice that for tokens that have already appeared in previous steps, their **K and V** are identical to what was computed earlier – but we recompute them every time. This is unnecessary and leads to **O(T²)** complexity (where T is the current sequence length) because each new token’s query attends to all previous keys, and those keys/values are recomputed from scratch.

---

## 2. The KV Cache Idea

We can store the keys and values of all previous tokens in a **cache** and reuse them. Then, for each new token, we only need to:

- Compute **Q, K, V** for the **new token**.
- Use the cached **K, V** from all previous tokens (plus the new ones) in the attention computation.
- Append the new token’s **K, V** to the cache for the next step.

This reduces the per‑step complexity from **O(T²)** to **O(T)** (since we still do attention between the new query and all cached keys, but that’s unavoidable – and we avoid recomputing all previous keys/values).

---

## 3. Step‑by‑Step Walkthrough



To explain **KV Caching** mathematically, we must first look at the standard **Attention** formula and then see how it is decomposed for a single new token during inference.

In a standard Transformer, the attention for a sequence of length $L$ is:

$$\text{Attention}(Q, K, V) = \text{Softmax}\left(\frac{QK^T}{\sqrt{d_k}}\right)V$$

Where $Q, K, V \in \mathbb{R}^{L \times d}$.

------

## 1. The Inference Step (Time $t$)

During inference, we are not processing a whole matrix $Q$. We are only processing the **last** token generated. Let’s call the query for the current new token $q_t \in \mathbb{R}^{1 \times d}$.

### The State of the Cache

At time $t$, our KV Cache already stores all previous keys and values:

- $K_{past} = [k_1, k_2, \dots, k_{t-1}]^T \in \mathbb{R}^{(t-1) \times d}$
- $V_{past} = [v_1, v_2, \dots, v_{t-1}]^T \in \mathbb{R}^{(t-1) \times d}$

### The Update Step

We compute the key and value for the current token:

$$k_t = x_t W_K, \quad v_t = x_t W_V$$

Then, we **concatenate** them to the existing cache:

$$K_{current} = \begin{bmatrix} K_{past} \\ k_t \end{bmatrix}, \quad V_{current} = \begin{bmatrix} V_{past} \\ v_t \end{bmatrix}$$

Now, $K_{current}$ and $V_{current}$ are both matrices in $\mathbb{R}^{t \times d}$.

------

## 2. Calculating the New Attention Scores

Now we compute the attention for only the current token $q_t$ against the entire history.

### The Score Vector ($a_t$)

We calculate the dot product of the current query with all keys in the updated cache:

$$e_t = \frac{q_t K_{current}^T}{\sqrt{d_k}}$$

This results in a row vector $e_t \in \mathbb{R}^{1 \times t}$, where each element $e_{t,i}$ represents the raw score between the current token $t$ and all previous tokens $i \in [1, t]$.

### The Softmax (Weights)

We apply Softmax to get the attention weights $\alpha_t$:

$$\alpha_t = \text{Softmax}(e_t) = \left[ \frac{\exp(e_{t,1})}{\sum_{j=1}^t \exp(e_{t,j})}, \dots, \frac{\exp(e_{t,t})}{\sum_{j=1}^t \exp(e_{t,j})} \right]$$

------

## 3. The Weighted Output

The final output vector $o_t$ for this time step is the weighted sum of all values in the cache:

$$o_t = \alpha_t V_{current} = \sum_{i=1}^t \alpha_{t,i} v_i$$

This $o_t \in \mathbb{R}^{1 \times d}$ is the context-aware representation of the new token, which is then passed to the Feed-Forward Network (FFN).

------

## 4. Why this is efficient (The "Math" of Speed)

Compare the computational complexity of the **Attention** step:

| **Feature**       | **Without Cache (Full Matrix)**                         | **With KV Cache (Vector-Matrix)**                    |
| ----------------- | ------------------------------------------------------- | ---------------------------------------------------- |
| **Q Matrix Size** | $t \times d$                                            | $1 \times d$                                         |
| **Dot Product**   | $(t \times d) \times (d \times t) \rightarrow O(t^2 d)$ | $(1 \times d) \times (d \times t) \rightarrow O(td)$ |
| **V Matrix Mult** | $(t \times t) \times (t \times d) \rightarrow O(t^2 d)$ | $(1 \times t) \times (t \times d) \rightarrow O(td)$ |

**Result:** By caching, we reduce the computational cost per token from quadratic $O(t^2)$ to linear $O(t)$ relative to the sequence length.

### Summary of the "Addition"

To answer your specific question on adding weights: we don't "add" them via summation; we **concatenate** them to the memory buffers ($K$ and $V$). The "weight matrix" of the attention itself is recomputed for the new token (as a vector $1 \times t$), but the *building blocks* (the $k$ and $v$ vectors) are retrieved from the cache rather than being re-projected from the input.

---

Assume a single decoder layer with:

- Batch size `B = 1` (common during inference)
- Current sequence length at step `t`: `L_t`
- `d_k` = attention head dimension (e.g., 64)
- `num_heads` = `H` (e.g., 12)

The cache for a layer consists of two tensors:
- `cache_K` of shape `[B, H, L_t, d_k]` (or `[B, L_t, H*d_k]` depending on layout)
- `cache_V` of shape `[B, H, L_t, d_k]`

### Step 0: First Forward (Prompt)

Input: `x` of shape `[1, p, d_model]`.

- For each layer, compute **K** and **V** for **all** tokens (shape `[1, H, p, d_k]`).
- Store them as `cache_K`, `cache_V`.
- Also compute **Q** for all tokens and run attention using the just‑computed K, V (which are the same as the cache, but we could use the cache directly). Usually we compute Q, K, V together and then store K, V.

The output of the layer is computed normally.

### Step 1: Generate First New Token

Now we have a new token (the one just generated). The input to the model for the next forward pass is the **entire sequence**, but we can be smarter.

Instead of feeding the whole sequence, we only feed the **new token** (after the first layer’s embedding). But because of the causal mask, the new token’s representation can be computed independently and then combined with the cached K, V.

**In practice**, we do:

- Take the new token’s embedding (shape `[1, 1, d_model]`).
- Pass it through the layers, but **at each layer**:
    - Compute **Q_new**, **K_new**, **V_new** from this single token.
    - For attention, we need to attend to all previous tokens. So we take the cached **K_all** (shape `[1, H, L_prev, d_k]`) and **V_all** (same shape).
    - Concatenate `K_new` (shape `[1, H, 1, d_k]`) with `K_all` along the sequence dimension to get `K_total` of shape `[1, H, L_prev+1, d_k]`. Same for V.
    - Compute attention using `Q_new` (shape `[1, H, 1, d_k]`) against `K_total` and `V_total`. This gives the output for the new token.
    - Update the cache by appending `K_new` and `V_new` to `cache_K` and `cache_V`.

The rest of the layer (FFN, etc.) proceeds normally on the new token’s representation.

At the end, we get the new token’s logits from the output projection.

---

## 4. Benefits of KV Caching

| Without Cache                                              | With Cache                                              |
| ---------------------------------------------------------- | ------------------------------------------------------- |
| At step `t`, compute K/V for all `t` tokens from scratch   | At step `t`, compute K/V only for the 1 new token       |
| Attention: Q_t @ K_t.T (shape `[t, t]`)                    | Attention: Q_new @ [K_cached; K_new].T (shape `[1, t]`) |
| Total compute grows **quadratically** with sequence length | Total compute grows **linearly** with sequence length   |

For long generations (e.g., 2048 tokens), this makes the difference between seconds and minutes.

---

## 5. Implementation Details

### Cache Storage

Typically, we maintain a **list of caches per layer**. A common approach:

```python
class DecoderLayerWithCache(nn.Module):
    def __init__(self, ...):
        super().__init__()
        # ... same as before
        self.k_cache = None
        self.v_cache = None

    def forward(self, x, use_cache=False):
        # x shape: [batch, seq_len, d_model]
        if use_cache and self.k_cache is not None:
            # We are in incremental mode: x contains only the new token(s)
            # Compute Q, K, V for new token(s)
            Q = self.W_Q(x)
            K = self.W_K(x)
            V = self.W_V(x)

            # Concatenate with cache
            K_total = torch.cat([self.k_cache, K], dim=1)  # along seq dim
            V_total = torch.cat([self.v_cache, V], dim=1)

            # Update cache
            self.k_cache = K_total
            self.v_cache = V_total

            # Now compute attention using Q and the combined K,V
            attn_out = causal_attention(Q, K_total, V_total)  # only attend to valid positions
        else:
            # Full forward pass (prompt or first step)
            Q = self.W_Q(x)
            K = self.W_K(x)
            V = self.W_V(x)

            # Optionally store in cache if we will use it later
            if use_cache:
                self.k_cache = K
                self.v_cache = V

            attn_out = causal_attention(Q, K, V)

        # ... rest of layer (residual, norm, ffn)
        return x + attn_out   # etc.
```

At the start of generation, we reset the caches.

### Resetting Caches

For each new generation request, we must clear the caches. Usually we have a method like `reset_cache()` on the model.

### Handling Batch Size > 1

With batch size > 1, each sequence in the batch may have different lengths (especially if we generate until EOS for each independently). This complicates caching because we can’t simply concatenate along the sequence dimension if lengths differ. Common solutions:

- Pad all sequences to the same length within the batch (simple but wastes memory).
- Use a list of caches per sequence (more complex but memory‑efficient).
- Use a ragged tensor structure (not natively supported in PyTorch, but can be simulated with masks).

Many frameworks (like HuggingFace Transformers) handle this by padding and using attention masks.

---

## 6. Optimisation Options

### 6.1 Memory Layout and Contiguity

- Store caches as contiguous tensors (use `.contiguous()` after concatenation to avoid performance penalties).
- Pre‑allocate a fixed‑size tensor and update slices (if you know the maximum generation length in advance). This avoids repeated `torch.cat` which copies memory.

```python
# Pre-allocate
max_len = 2048
cache_K = torch.zeros(batch, num_heads, max_len, d_k)
cache_V = torch.zeros(batch, num_heads, max_len, d_k)
pos = 0  # current length

# At each step
cache_K[:, :, pos:pos+new_len] = K_new
cache_V[:, :, pos:pos+new_len] = V_new
pos += new_len
```

Then in attention, you use slices up to `pos`.

### 6.2 Using Flash Attention

[FlashAttention](https://arxiv.org/abs/2205.14135) is a memory‑efficient attention algorithm that can be used even with cached KV. Some implementations (like `torch.nn.functional.scaled_dot_product_attention`) support a pre‑computed KV cache directly.

### 6.3 Multi‑Query Attention (MQA) and Grouped‑Query Attention (GQA)

These are architectural optimizations that **reduce the size of the KV cache**:

- **Multi‑Query Attention**: All attention heads share the same K and V projections. Only Q is multi‑head. This drastically reduces memory and bandwidth for the cache.
- **Grouped‑Query Attention**: A compromise where heads are divided into groups, each group shares K and V.

Many modern models (e.g., LLaMA, PaLM) use GQA to speed up inference.

If you design your model with MQA/GQA, the cache size is reduced by a factor of `num_heads` (for MQA) or `num_heads/num_groups` (for GQA).

### 6.4 Quantisation of Cache

The KV cache can be quantised to lower precision (e.g., 8‑bit integers) to save memory, at the cost of some accuracy. This is common in deployment scenarios.

### 6.5 Continuous Batching

In serving scenarios where multiple requests are processed concurrently, you can use continuous batching (also called iteration‑level batching) to maximise GPU utilisation. This involves maintaining KV caches for multiple sequences and interleaving their generation steps.

---

## 7. Trade‑Offs and Considerations

- **Memory usage**: The KV cache grows linearly with sequence length and batch size. For very long contexts (e.g., 100k tokens), the cache can become huge. This is an active area of research (e.g., sliding window attention, sparse attention).
- **Speed vs. memory**: Using pre‑allocated contiguous tensors is faster but may waste memory if the maximum length is overestimated. Dynamic concatenation is simpler but slower due to repeated allocations.
- **Implementation complexity**: Adding caching to an existing model requires careful handling of the forward pass and cache resetting.

---

## 8. Example: Full Generation Loop with KV Caching

Here’s a sketch of how the generation loop might look with caching:

```python
class DecoderOnlyTransformerWithCache(DecoderOnlyTransformer):
    def __init__(self, ...):
        super().__init__(...)
        self.kv_caches = None   # will be a list of (k_cache, v_cache) per layer

    def reset_cache(self):
        self.kv_caches = None

    def generate_with_cache(self, prompt, max_new_tokens, temperature=1.0, top_k=None):
        self.eval()
        self.reset_cache()

        # Initial prompt
        generated = prompt.clone()  # [1, p]

        # First forward: fill caches
        with torch.no_grad():
            _ = self(generated, use_cache=True)   # forward populates caches

        # Then generate one token at a time
        for _ in range(max_new_tokens):
            # Get the last token embedding (or we could feed the whole sequence, but we have cache)
            last_token = generated[:, -1:]   # [1, 1]
            # Forward with cache (only last token processed, but caches are used)
            logits = self(last_token, use_cache=True)   # this should return logits for the new token only
            next_token_logits = logits[:, -1, :]   # [1, vocab]

            # Apply temperature, top-k, sample
            probs = torch.softmax(next_token_logits / temperature, dim=-1)
            next_token = torch.multinomial(probs, 1)
            generated = torch.cat([generated, next_token], dim=1)

        return generated
```

In the forward method, we need a flag `use_cache` that triggers the caching behaviour.

---

## 9. Summary

- **KV caching** is essential for efficient autoregressive generation.
- It stores keys and values from previous steps and reuses them.
- At each step, only the new token’s Q, K, V are computed; attention is performed using the combined cache.
- Optimisations include memory layout, pre‑allocation, MQA/GQA, and quantisation.
- Implementation requires careful management of per‑layer caches and resetting between sequences.

By incorporating KV caching, your transformer model can generate long sequences much faster, bringing it closer to production‑ready performance.

----



# KV Caching 实现例子

下面给出一个完整的基于 PyTorch 的 GPT 风格 Decoder‑Only Transformer 实现，包含 **KV 缓存** 的推理优化。我们将复用之前定义的自定义注意力、SwiGLU、LayerNorm 等组件，并在 `DecoderLayer` 和整个模型中增加缓存管理逻辑。

---

## 1. 缓存管理数据结构

每个 `DecoderLayer` 维护自己的 `k_cache` 和 `v_cache`，形状为 `[batch, num_heads, cache_len, head_dim]`。  
为了方便，我们采用**动态拼接**的方式（使用 `torch.cat`），并在每个推理步骤后更新缓存。

---

## 2. 修改 `DecoderLayer` 以支持缓存

在 `forward` 中增加 `use_cache` 参数，根据是否处于推理模式以及当前输入是 prompt 还是单 token 来决定如何使用缓存。

```python
class DecoderLayer(nn.Module):
    def __init__(self, d_model, num_heads, d_ff, dropout=0.1):
        super().__init__()
        self.attn = CausalAttention(d_model, num_heads)  # 自定义多头注意力
        self.norm1 = LayerNorm(d_model)
        self.ffn = SwiGLU(d_model, d_ff)
        self.norm2 = LayerNorm(d_model)
        self.dropout = nn.Dropout(dropout)

        # 缓存初始化
        self.k_cache = None
        self.v_cache = None

    def reset_cache(self):
        self.k_cache = None
        self.v_cache = None

    def forward(self, x, use_cache=False):
        """
        x: [batch, seq_len, d_model]
        use_cache: 是否启用缓存（推理时启用）
        """
        batch, seq_len, _ = x.shape

        # 预处理：LayerNorm 后输入注意力
        residual = x
        x_norm = self.norm1(x)

        # 计算 Q, K, V
        q, k, v = self.attn.qkv_proj(x_norm)   # 返回形状 [batch, seq_len, num_heads, head_dim]

        # 重塑为 [batch, num_heads, seq_len, head_dim]
        q = q.transpose(1, 2)
        k = k.transpose(1, 2)
        v = v.transpose(1, 2)

        # 缓存逻辑
        if use_cache:
            if self.k_cache is not None:
                # 拼接历史缓存
                k = torch.cat([self.k_cache, k], dim=2)   # 沿 seq_len 维度
                v = torch.cat([self.v_cache, v], dim=2)
            # 更新缓存
            self.k_cache = k
            self.v_cache = v

        # 注意力计算（函数内部处理因果掩码）
        attn_out = self.attn.scaled_dot_product_attention(q, k, v)   # [batch, num_heads, seq_len, head_dim]
        attn_out = attn_out.transpose(1, 2).contiguous().view(batch, seq_len, -1)  # 恢复 [batch, seq_len, d_model]

        # 输出投影 + 残差 + dropout
        attn_out = self.attn.out_proj(attn_out)
        x = residual + self.dropout(attn_out)

        # FFN 部分
        residual = x
        x_norm = self.norm2(x)
        ffn_out = self.ffn(x_norm)
        x = residual + self.dropout(ffn_out)

        return x
```

这里假设 `CausalAttention` 内部将 QKV 投影和输出投影分开，并提供 `scaled_dot_product_attention` 方法。具体实现可参考之前的自定义注意力（需支持 multi‑head 和缓存）。

---

## 3. 修改 `DecoderOnlyTransformer` 管理各层缓存

在模型层面提供 `reset_cache` 方法，并在 `forward` 中传递 `use_cache` 标志。

```python
class DecoderOnlyTransformer(nn.Module):
    def __init__(self, vocab_size, d_model, num_heads, d_ff, num_layers, max_seq_len, dropout=0.1):
        super().__init__()
        self.token_embed = nn.Embedding(vocab_size, d_model)
        self.pos_embed = nn.Embedding(max_seq_len, d_model)
        self.layers = nn.ModuleList([
            DecoderLayer(d_model, num_heads, d_ff, dropout) for _ in range(num_layers)
        ])
        self.ln_final = LayerNorm(d_model)
        self.out_proj = nn.Linear(d_model, vocab_size)
        self.max_seq_len = max_seq_len

    def reset_cache(self):
        for layer in self.layers:
            layer.reset_cache()

    def forward(self, x, use_cache=False):
        seq_len = x.size(1)
        positions = torch.arange(0, seq_len, device=x.device).unsqueeze(0)  # [1, seq_len]
        x = self.token_embed(x) + self.pos_embed(positions)

        for layer in self.layers:
            x = layer(x, use_cache=use_cache)

        x = self.ln_final(x)
        logits = self.out_proj(x)
        return logits
```

---

## 4. 生成函数（使用缓存）

在生成循环中，首次传入 prompt 时 `use_cache=True` 来填充所有层的缓存，后续只传入最后一个 token，并继续启用缓存。

```python
@torch.no_grad()
def generate(model, prompt, max_new_tokens, temperature=1.0, top_k=None):
    model.eval()
    model.reset_cache()

    # 初始 prompt
    generated = prompt.clone()   # [1, prompt_len]

    # 首次前向，填充缓存
    logits = model(generated, use_cache=True)   # 此时输出 logits 用于所有位置

    # 循环生成
    for _ in range(max_new_tokens):
        # 取最后一个 token 的 logits
        next_token_logits = logits[:, -1, :] / temperature

        if top_k is not None:
            values, indices = torch.topk(next_token_logits, top_k)
            mask = torch.full_like(next_token_logits, float('-inf'))
            mask.scatter_(1, indices, values)
            next_token_logits = mask

        probs = torch.softmax(next_token_logits, dim=-1)
        next_token = torch.multinomial(probs, num_samples=1)   # [1,1]

        # 拼接新 token
        generated = torch.cat([generated, next_token], dim=1)

        # 如果达到最大长度则停止
        if generated.size(1) >= model.max_seq_len:
            break

        # 将新 token 输入模型，只计算最后一个 token（use_cache 会利用已有缓存）
        # 注意：这里只输入新 token，长度=1
        logits = model(next_token, use_cache=True)   # 返回 logits 对应新 token 位置

    return generated
```

---

## 5. 关键细节说明

- **缓存形状**：每层缓存 `[batch, num_heads, cache_len, head_dim]`，`cache_len` 随着生成过程增长。
- **第一次前向**：当输入 prompt 时，`seq_len` 可能大于 1，此时 `k_cache` 为空，所以直接填充全部。后续输入单 token 时，`seq_len=1`，触发拼接。
- **因果掩码**：注意力内部应始终使用因果掩码（上三角 -inf），即使有缓存。由于新 token 的 Q 只与历史 K 做点积，自动满足因果性。
- **投影拆分**：为了清晰，我们在 `CausalAttention` 中定义了 `qkv_proj`（将输入投影到 Q、K、V）和 `scaled_dot_product_attention`（包含因果掩码）。这里省略了具体实现，但应与之前自定义函数类似。
- **内存效率**：动态 `torch.cat` 会复制数据，但对于中等长度（如 2048）是可接受的。如果需要极致性能，可使用预分配张量 + 索引写入。

---

## 6. 完整 `CausalAttention` 实现（支持多头的缓存版）

为了完整性，这里给出一个支持多头的 `CausalAttention` 模块，它与缓存配合使用。

```python
class CausalAttention(nn.Module):
    def __init__(self, d_model, num_heads, dropout=0.1):
        super().__init__()
        self.d_model = d_model
        self.num_heads = num_heads
        self.head_dim = d_model // num_heads
        assert self.head_dim * num_heads == d_model

        self.qkv_proj = nn.Linear(d_model, 3 * d_model, bias=False)
        self.out_proj = nn.Linear(d_model, d_model)
        self.dropout = nn.Dropout(dropout)

    def qkv_proj(self, x):
        # x: [batch, seq_len, d_model]
        qkv = self.qkv_proj(x)   # [batch, seq_len, 3*d_model]
        q, k, v = qkv.chunk(3, dim=-1)
        # 重塑为 [batch, seq_len, num_heads, head_dim]
        q = q.view(q.size(0), q.size(1), self.num_heads, self.head_dim)
        k = k.view(k.size(0), k.size(1), self.num_heads, self.head_dim)
        v = v.view(v.size(0), v.size(1), self.num_heads, self.head_dim)
        return q, k, v

    def scaled_dot_product_attention(self, q, k, v):
        # q,k,v: [batch, num_heads, seq_len, head_dim]
        d_k = q.size(-1)
        scores = torch.matmul(q, k.transpose(-2, -1)) / math.sqrt(d_k)   # [batch, heads, seq_len_q, seq_len_k]

        # 因果掩码：对于 q 的每个位置，只允许 k 的位置 ≤ q 的位置
        seq_len_q = q.size(-2)
        seq_len_k = k.size(-2)
        if seq_len_k >= seq_len_q:   # 通常成立（因为缓存长度 >= 当前 q 长度）
            mask = torch.triu(torch.ones(seq_len_q, seq_len_k, device=scores.device), diagonal=1)
            scores = scores.masked_fill(mask == 1, float('-inf'))

        attn = torch.softmax(scores, dim=-1)
        attn = self.dropout(attn)
        out = torch.matmul(attn, v)   # [batch, heads, seq_len_q, head_dim]
        return out
```

这样，`DecoderLayer` 可以直接调用 `self.attn.scaled_dot_product_attention(q, k, v)`。

---

## 7. 使用示例

```python
# 超参数
vocab_size = 10000
d_model = 512
num_heads = 8
d_ff = 2048
num_layers = 6
max_seq_len = 128

model = DecoderOnlyTransformer(vocab_size, d_model, num_heads, d_ff, num_layers, max_seq_len)
model.eval()

prompt = torch.randint(0, vocab_size, (1, 5))
output = generate(model, prompt, max_new_tokens=20, temperature=0.8, top_k=50)
print(output)
```

---

## 总结

通过为每个 `DecoderLayer` 维护 KV 缓存，并在推理时只输入最新 token，我们实现了高效的 GPT 风格生成。这种缓存机制与自回归生成完美配合，将每一步的计算量从 \(O(L^2)\) 降为 \(O(L)\)。  
关键点在于：

- 每层缓存独立管理，形状随序列增长。
- 第一次前向时填充所有 prompt token 的 K/V。
- 后续只计算新 token 的 Q/K/V，并与缓存拼接后做注意力。
- 因果掩码始终保证正确性。

你可以基于此代码进一步优化（如预分配固定长度缓存），以适应更长的序列或更高的并发。

---





# MLA（Multi-head Latent Attention，多头潜在注意力）

----

如果说标准KV缓存是“记账”——事无巨细地记下每一笔交易，那么**MLA（Multi-head Latent Attention，多头潜在注意力）就是“做摘要”**——它不再记录每个token的完整流水，而是将它们的关键信息提炼成一个简洁的要点。这是DeepSeek团队提出的一种革命性的注意力机制，旨在从架构层面彻底解决长文本生成中的效率瓶颈。

为了让你更清晰地理解MLA，我会把它和我们之前讨论的技术放在一起，分为四个部分来解释。

### **1. 为什么需要MLA？从“记账”到“做摘要”**

在之前的讨论中，我们知道了KV缓存是为了避免重复计算而存储的历史键（K）和值（V）。但即使有了缓存，随着对话变长，它本身也会变得巨大，就像一个越记越厚的账本，光翻看就要花费大量时间。

MLA的核心思想就是不再直接存储原始的K和V，而是将它们压缩成一个更小的“潜在向量”（Latent Vector）进行存储。这就像是给厚厚一摞账本写了一个简短的摘要，查询时先看摘要，需要细节时再根据摘要去“恢复”关键信息。

### **2. MLA的核心创新：低秩联合压缩**

MLA是如何实现这种“摘要”功能的呢？它主要通过一种叫做“低秩联合压缩”的技术。

*   **低秩分解**：MLA假设原始的K和V矩阵中存在大量冗余信息，其“有效信息”可以被压缩到一个更低维度的空间中。用一个公式来表示这个压缩过程：
    $$
    C = f_{\text{compress}}([K, V])
    $$
    其中，$C$就是压缩后的**潜在向量**，它的大小远小于原始的K和V。

*   **联合压缩**：MLA不是单独压缩K和V，而是将它们**联合**起来进行压缩。这样做的好处是能更好地捕捉K和V之间的相关性，进一步提高压缩效率。

### **3. MLA的优化效果：不止是KV缓存压缩**

从上面的解释可以看出，MLA带来的好处是全方位的，它不仅仅是对KV缓存的简单压缩。

| 对比维度       | **标准MHA (多头注意力)** | **GQA (分组查询注意力)**     | **MLA (多头潜在注意力)**                            |
| :------------- | :----------------------- | :--------------------------- | :-------------------------------------------------- |
| **核心思想**   | 多头独立计算             | 多个Query头共享一组Key-Value | **将KV压缩为潜在向量**                              |
| **KV缓存存储** | 所有头的完整K和V         | 按组共享的K和V               | **压缩后的潜在向量 $C$**                          |
| **内存占用**   | 非常高                   | 中等                         | **极低**。例如，Llama2-7B的KV缓存可**减少92.19%**。 |
| **推理速度**   | 慢                       | 中等                         | **快**。相比MHA，单步推理延迟可**降低29.3%**。      |
| **模型质量**   | 高                       | 较高                         | **高**（通过优化设计保持性能）。                    |

### **4. 如何应用MLA？从零训练还是改造现有模型？**

MLA最初是为从零训练的新模型设计的，但现在已经有了成熟的方案让已有的MHA/GQA模型也能享受到MLA的红利。

*   **从零开始训练**：像DeepSeek系列模型，在预训练阶段就直接集成了MLA架构，实现了最高的效率和性能。
*   **改造现有模型**：对于已经训练好的模型（如Llama），可以通过高效的微调方法“升级”为MLA。
    *   **MHA2MLA**：这是一种数据高效的微调方法，通过部分RoPE移除和低秩近似（如SVD分解），只需使用**0.3%到1%** 的训练数据，就能将Llama等模型转换为MLA变体，显著降低推理成本。
    *   **X-EcoMLA**：这种方法通过后训练蒸馏，将预训练模型“升级”为混合MLA变体。例如，它能让Llama3.2-1B模型在实现**6.4倍KV缓存压缩**的同时，保持相同的模型性能。

总的来说，MLA通过对KV缓存进行“做摘要”式的革命性改造，不仅大幅提升了推理效率，还为处理超长文本打开了新的大门。它已经从单纯的学术创新，发展出了成熟的工业级应用方案，成为当前大模型架构优化的重要方向之一。