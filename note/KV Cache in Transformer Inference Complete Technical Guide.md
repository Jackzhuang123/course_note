# KV Cache in Transformer Inference: Complete Technical Guide



## 1. Overview: Why KV Cache Exists

**Problem:** In autoregressive generation, without caching, each new token requires recomputing K and V for all previous tokens → $O(N^2)$ computation.

**Solution:** Store historical K and V in memory → $O(N)$ computation per step.

**Trade-off:** Saves compute, increases memory bandwidth usage (which MLA optimizes).

---

## 2. Two Phases of Inference

| Phase        | Input                            | Q Dimension           | K/V Dimension         | Causal Mask      | Purpose                    |
| :----------- | :------------------------------- | :-------------------- | :-------------------- | :--------------- | :------------------------- |
| **Prefill**  | Full Prompt $(B, T, D_{model})$  | $(B, H, T, D_{head})$ | $(B, H, T, D_{head})$ | **Required**     | Build initial KV Cache     |
| **Decoding** | Single Token $(B, 1, D_{model})$ | $(B, H, 1, D_{head})$ | $(B, H, t, D_{head})$ | **Not Required** | Generate tokens one-by-one |

---

## 3. Dimension Flow Throughout Inference

### 3.1 Standard Attention (MHA/GQA)

```
┌─────────────────────────────────────────────────────────────────────────┐
│                    PREFILL PHASE (Parallel)                             │
├─────────────────────────────────────────────────────────────────────────┤
│  Input:  X_prompt  (B, T, D_model)                                      │
│           ↓                                                             │
│  Project: Q = X·W_Q          (B, H, T, D_head)                          │
│           K = X·W_K          (B, H, T, D_head)  ──┐                     │
│           V = X·W_V          (B, H, T, D_head)  ──┼──→ Store in Cache   │
│           ↓                                        │                     │
│  Attention: Scores = Q·K^T   (B, H, T, T)  ← Causal Mask Applied        │
│             Output         (B, H, T, D_head)                            │
│           ↓                                                             │
│  LM Head:  Logits            (B, T, V)                                  │
│           (Only last token used for first generation)                   │
└─────────────────────────────────────────────────────────────────────────┘

┌─────────────────────────────────────────────────────────────────────────┐
│                   DECODING PHASE (Sequential, Step t)                   │
├─────────────────────────────────────────────────────────────────────────┤
│  Input:  X_t       (B, 1, D_model)                                      │
│           ↓                                                             │
│  Project: Q_t = X_t·W_Q      (B, H, 1, D_head)                          │
│           K_t = X_t·W_K      (B, H, 1, D_head)  ──┐                     │
│           V_t = X_t·W_V      (B, H, 1, D_head)  ──┼──→ Append to Cache  │
│           ↓                                        │                     │
│  Cache:   K_cache            (B, H, t-1, D_head) ←─┘                     │
│           V_cache            (B, H, t-1, D_head) ←─┘                     │
│           ↓                                                             │
│  Combine: K_full = [K_cache, K_t]   (B, H, t, D_head)                   │
│           V_full = [V_cache, V_t]   (B, H, t, D_head)                   │
│           ↓                                                             │
│  Attention: Scores = Q_t·K_full^T   (B, H, 1, t)  ← No Causal Mask      │
│             Output              (B, H, 1, D_head)                       │
│           ↓                                                             │
│  LM Head:  Logits                 (B, 1, V)                             │
│           ↓                                                             │
│  Sample:   Next Token ID          (B, 1)                                │
└─────────────────────────────────────────────────────────────────────────┘
```

### 3.2 MLA (Multi-head Latent Attention) Optimization

```
┌─────────────────────────────────────────────────────────────────────────┐
│                    MLA CACHE STRUCTURE                                  │
├─────────────────────────────────────────────────────────────────────────┤
│  Standard Cache:  K (B,H,t,D_head) + V (B,H,t,D_head)                  │
│                   Total: 2 × H × D_head per token                      │
│                                                                         │
│  MLA Cache:       c (B, t, D_latent)                                   │
│                   Total: D_latent per token (D_latent << H×D_head)     │
│                                                                         │
│  Memory Savings:  ~90% reduction                                        │
└─────────────────────────────────────────────────────────────────────────┘

┌─────────────────────────────────────────────────────────────────────────┐
│                   MLA DECODING STEP                                     │
├─────────────────────────────────────────────────────────────────────────┤
│  Input:  X_t       (B, 1, D_model)                                      │
│           ↓                                                             │
│  Compress: c_t = X_t·W_down  (B, 1, D_latent)  ──→ Store in Cache       │
│           ↓                                                             │
│  Cache:   c_cache            (B, t-1, D_latent)                         │
│           ↓                                                             │
│  Combine: c_full = [c_cache, c_t]   (B, t, D_latent)                    │
│           ↓                                                             │
│  Reconstruct (On-the-fly in SRAM):                                      │
│           K = c_full·W_UK     (B, H, t, D_head)                         │
│           V = c_full·W_UV     (B, H, t, D_head)                         │
│           Q = X_t·W_Q         (B, H, 1, D_head)                         │
│           ↓                                                             │
│  Attention: (Same as Standard)                                          │
│             Scores (B, H, 1, t) → Output (B, H, 1, D_head)              │
└─────────────────────────────────────────────────────────────────────────┘
```

---

## 4. Key Dimension Summary Table

| Tensor               | Prefill               | Decoding (Step t)     | MLA Cache             | Description       |
| :------------------- | :-------------------- | :-------------------- | :-------------------- | :---------------- |
| **Input X**          | $(B, T, D_{model})$   | $(B, 1, D_{model})$   | $(B, 1, D_{model})$   | Model input       |
| **Query Q**          | $(B, H, T, D_{head})$ | $(B, H, 1, D_{head})$ | $(B, H, 1, D_{head})$ | Current intent    |
| **Key K**            | $(B, H, T, D_{head})$ | $(B, H, t, D_{head})$ | $(B, t, D_{latent})$  | History index     |
| **Value V**          | $(B, H, T, D_{head})$ | $(B, H, t, D_{head})$ | $(B, t, D_{latent})$  | History content   |
| **Attention Scores** | $(B, H, T, T)$        | $(B, H, 1, t)$        | $(B, H, 1, t)$        | Q·K^T             |
| **Attention Output** | $(B, H, T, D_{head})$ | $(B, H, 1, D_{head})$ | $(B, H, 1, D_{head})$ | Context vector    |
| **Logits**           | $(B, T, V)$           | $(B, 1, V)$           | $(B, 1, V)$           | Vocabulary scores |
| **Next Token**       | -                     | $(B, 1)$              | $(B, 1)$              | Generated ID      |

**Notation:**
- $B$: Batch Size
- $H$: Attention Heads
- $T$: Prompt Length (Prefill)
- $t$: Current Total Length (Decoding)
- $D_{model}$: Model Hidden Dimension
- $D_{head}$: Per-Head Dimension
- $D_{latent}$: MLA Compressed Dimension
- $V$: Vocabulary Size

---

## 5. Why Q is Not Cached

| Question                           | Answer                                             |
| :--------------------------------- | :------------------------------------------------- |
| **Does Q grow during generation?** | Yes, but each $Q_t$ is independent                 |
| **Does future Q need past Q?**     | **No** - $Q_{t+1}$ depends on new input, not $Q_t$ |
| **Does future Q need past K/V?**   | **Yes** - to attend to history                     |
| **Cache Q?**                       | **No** -用完即弃 (use and discard)                 |
| **Cache K/V?**                     | **Yes** - needed for all future steps              |

**Key Insight:** Q represents "current query", K/V represent "historical knowledge". Future queries don't need past queries, but they do need past knowledge.

---

## 6. Mask Requirements

| Phase        | Causal Mask  | Padding Mask | Reason                                             |
| :----------- | :----------- | :----------- | :------------------------------------------------- |
| **Prefill**  | ✅ Required   | ✅ If batched | Prevent attending to future tokens                 |
| **Decoding** | ❌ Not Needed | ✅ If batched | Current Q can only see cached K (no future exists) |

**Why Decoding Doesn't Need Causal Mask:**
- $Q_t$ has sequence dimension = 1
- $K_{cache}$ only contains positions $1 \dots t-1$
- No future positions exist in memory → no need to mask

---

## 7. Training-Inference Alignment

| Training Phase  | Data Format                | Loss Computation                  | Inference Equivalent                   |
| :-------------- | :------------------------- | :-------------------------------- | :------------------------------------- |
| **Pretraining** | Raw text (next token)      | All tokens                        | Base completion ability                |
| **SFT**         | `{prompt, response}` pairs | **Response only** (prompt masked) | Prefill (prompt) + Decoding (response) |

**Critical Alignment:**
- **Prompt tokens:** Forward pass ✓, Loss ✗ → Matches Prefill (build cache, no generation)
- **Response tokens:** Forward pass ✓, Loss ✓ → Matches Decoding (use cache, generate)
- **Special tokens (`<eos>`):** Learned during SFT → Tells inference when to stop

---

## 8. Complete Inference Loop (Pseudocode)

```python
# Initialize
kv_cache = None
generated_tokens = prompt_ids

# PREFILL PHASE
logits, kv_cache = model.forward(generated_tokens, cache=None)
# kv_cache now contains K/V for all prompt tokens
# Causal mask was applied during this phase

# DECODING PHASE
for step in range(max_new_tokens):
    # Input is only the last generated token
    input_token = generated_tokens[:, -1:]  # (B, 1)
    
    # Forward with cache
    logits, kv_cache = model.forward(
        input_token, 
        cache=kv_cache  # Read history, append new K/V
    )
    # No causal mask needed in this phase
    
    # Sample next token
    next_token = torch.argmax(logits[:, -1, :], dim=-1)  # (B, 1)
    generated_tokens = torch.cat([generated_tokens, next_token], dim=1)
    
    # Check stop condition
    if next_token == EOS_TOKEN:
        break

# Output: generated_tokens (B, T_final)
```

---

## 9. MLA vs Standard Attention: Memory Comparison

| Component                       | Standard MHA                    | MLA               | Savings |
| :------------------------------ | :------------------------------ | :---------------- | :------ |
| **Cache per token**             | $2 \times H \times D_{head}$    | $D_{latent}$      | ~90%    |
| **Example (32 heads, 128 dim)** | $2 \times 32 \times 128 = 8192$ | $512$             | 93.75%  |
| **512 tokens, FP16**            | ~33 MB                          | ~0.5 MB           | 93.75%  |
| **Bandwidth per step**          | Read full K/V                   | Read compressed c | 93.75%  |

**Key Trade-off:** MLA adds small compute overhead (reconstruction) to save large memory bandwidth.

---

## 10. Summary: The KV Cache Story

1. **Problem:** Autoregressive generation requires historical context at each step.

2. **Solution:** Cache K/V instead of recomputing → reduces $O(N^2)$ to $O(N)$.

3. **Two Phases:**
   - **Prefill:** Parallel, build cache, needs causal mask
   - **Decoding:** Sequential, use cache, no causal mask needed

4. **Dimension Flow:**
   - Input: $(B, 1, D_{model})$ per decoding step
   - Q: $(B, H, 1, D_{head})$ - current query only
   - K/V: $(B, H, t, D_{head})$ - all history + current
   - Output: $(B, 1, V)$ - next token probabilities

5. **MLA Optimization:** Compress K/V to latent $c$ → 90% memory savings with minimal compute overhead.

6. **Training Alignment:** SFT with prompt masking ensures model learns Prefill→Decoding behavior.

7. **Why Q Not Cached:** Future queries don't need past queries, only past knowledge (K/V).

This architecture enables modern LLMs to generate long sequences efficiently while maintaining high quality output.