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



## 10. MLA（Multi-head Latent Attention，多头潜在注意力）

----

如果说标准KV缓存是“记账”——事无巨细地记下每一笔交易，那么**MLA（Multi-head Latent Attention，多头潜在注意力）就是“做摘要”**——它不再记录每个token的完整流水，而是将它们的关键信息提炼成一个简洁的要点。这是DeepSeek团队提出的一种革命性的注意力机制，旨在从架构层面彻底解决长文本生成中的效率瓶颈。

为了让你更清晰地理解MLA，我会把它和我们之前讨论的技术放在一起，分为四个部分来解释。

### **1. 为什么需要MLA？从“记账”到“做摘要”**

在之前的讨论中，我们知道了KV缓存是为了避免重复计算而存储的历史键（K）和值（V）。但即使有了缓存，随着对话变长，它本身也会变得巨大，就像一个越记越厚的账本，光翻看就要花费大量时间。

MLA的核心思想就是不再直接存储原始的K和V，而是将它们压缩成一个更小的“潜在向量”（Latent Vector）进行存储。这就像是给厚厚一摞账本写了一个简短的摘要，查询时先看摘要，需要细节时再根据摘要去“恢复”关键信息。

### **2. MLA的核心创新：低秩联合压缩**

MLA是如何实现这种“摘要”功能的呢？它主要通过一种叫做“低秩联合压缩”的技术。

*   **低秩分解**：MLA假设原始的K和V矩阵中存在大量冗余信息，其“有效信息”可以被压缩到一个更低维度的空间中。用一个公式来表示这个压缩过程：
    \[
    C = f_{\text{compress}}([K, V])
    \]
    其中，\(C\)就是压缩后的**潜在向量**，它的大小远小于原始的K和V。

*   **联合压缩**：MLA不是单独压缩K和V，而是将它们**联合**起来进行压缩。这样做的好处是能更好地捕捉K和V之间的相关性，进一步提高压缩效率。

### **3. MLA的优化效果：不止是KV缓存压缩**

从上面的解释可以看出，MLA带来的好处是全方位的，它不仅仅是对KV缓存的简单压缩。

| 对比维度       | **标准MHA (多头注意力)** | **GQA (分组查询注意力)**     | **MLA (多头潜在注意力)**                            |
| :------------- | :----------------------- | :--------------------------- | :-------------------------------------------------- |
| **核心思想**   | 多头独立计算             | 多个Query头共享一组Key-Value | **将KV压缩为潜在向量**                              |
| **KV缓存存储** | 所有头的完整K和V         | 按组共享的K和V               | **压缩后的潜在向量 \(C\)**                          |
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