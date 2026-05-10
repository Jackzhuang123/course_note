[TOC]



# Transformer Decoder自回归推理原理

Transformer Decoder 架构的核心逻辑，简单来说：**在自回归推理（Decoding）阶段，Query ($Q_t$) 仅由当前 token 计算，是因为当前 token 是“提问者”，而 KV Cache 中的历史 token 是“知识库”。**

以下是详细的三个层面解释：

### 1. 注意力机制的角色定义 (Role Definition)

在注意力机制 $\text{Attention}(Q, K, V)$ 中，三个矩阵扮演着不同的角色：
*   **Query ($Q$):** 代表 **“当前想要查询什么”**。它是注意力的发起者。
*   **Key ($K$):** 代表 **“历史信息的索引”**。用于被查询。
*   **Value ($V$):** 代表 **“历史信息的实际内容”**。用于被提取。

**在推理的第 $t$ 步：**
*   我们的目标是生成第 $t$ 个位置的 token（或者预测第 $t+1$ 个）。
*   **当前状态**（第 $t$ 个位置的隐藏状态）是发起查询的主体，所以它生成 $Q_t$。
*   **历史信息**（第 $1$ 到 $t$ 个位置的所有 token）是被查询的对象，所以它们提供 $K_{1:t}$ 和 $V_{1:t}$。

**比喻：**
想象你在图书馆写论文（生成 token）。
*   **你 ($Q_t$)**：你脑子里当前的想法（仅由当前状态决定）。
*   **书架上的书 ($K, V$)**：你之前读过的所有资料（历史缓存）。
*   你需要用 **你当前的想法** 去匹配 **书架上的书**，找到相关的信息来完善你的句子。你不需要用“过去的想法”去查询，因为过去的想法已经体现在你现在的状态里了。



### 2. 自回归约束 (Autoregressive Constraint)

Transformer Decoder 遵循 **因果注意力 (Causal Attention)** 原则：
*   **原则：** 预测当前位置 $t$ 时，只能看到位置 $1 \dots t$ 的信息，不能看到 $t+1 \dots$ 的未来信息。
*   **计算流：**
    *   如果在第 $t$ 步推理时，$Q_t$ 依赖于历史 token 的 $K/V$ 重新计算，那就意味着我们需要重复计算历史，这违背了 KV Cache 的初衷。
    *   实际上，$Q_t$ 依赖于 **上一层网络输出给当前 token 的隐藏状态**。虽然这个隐藏状态本身已经包含了之前层传递过来的历史信息，但在 **当前层的注意力计算中**，$Q$ 只需要代表“当前位置的意图”。



### 3. 重要的澄清 (Clarification)

虽然 $Q_t$ 仅由 **当前 token 的隐藏状态** 投影得到，但这 **不代表 $Q_t$ 不包含历史信息**。

*   **层级传递：** 输入到第 $L$ 层 Attention 的隐藏状态 $X_t^{(L)}$，已经是经过第 $L-1$ 层 Attention 处理过的。而第 $L-1$ 层的 Attention 已经让 $X_t^{(L-1)}$ 聚合了 $1 \dots t$ 的信息。
*   **结论：** $Q_t$ 是一个 **已经蕴含了历史上下文信息的“当前意图向量”**。它不需要在当前层再次显式地访问历史来构建自己，它只需要用这个蕴含了上下文的意图，去当前层的 KV Cache 中再次提取更精细的特征。



### 4. 模拟自回归生成过程

让我们模拟自回归生成的第 1 步和第 2 步，看看数据流向。

#### 第 1 步 (生成 Token 1)

*   **输入:** `Start Token`
*   **计算:**
    *   $Q_1 = \text{Proj}_Q(\text{Hidden}_1)$
    *   $K_1, V_1 = \text{Proj}_{KV}(\text{Hidden}_1)$
*   **注意力:** $\text{Attn}(Q_1, K_1, V_1)$
*   **输出:** 生成 Token 1 的 logits。
*   **缓存操作:**
    *   保存 $K_1, V_1$ 到 KV Cache。
    *   **丢弃 $Q_1$** (因为下一步不需要它)。

#### 第 2 步 (生成 Token 2)

*   **输入:** `Token 1` (上一步生成的结果)
*   **计算:**
    *   $Q_2 = \text{Proj}_Q(\text{Hidden}_2)$  <-- **全新的计算**
    *   $K_2, V_2 = \text{Proj}_{KV}(\text{Hidden}_2)$
*   **注意力:** $\text{Attn}(Q_2, \underbrace{[K_1, K_2]}_{\text{Cache + New}}, \underbrace{[V_1, V_2]}_{\text{Cache + New}})$
*   **注意:** 这里用到了 $K_1, V_1$ (从 Cache 读取)，但**完全没用到 $Q_1$**。
*   **缓存操作:**
    *   追加 $K_2, V_2$ 到 KV Cache。
    *   **丢弃 $Q_2$**。

#### 第 3 步 (生成 Token 3)

*   **输入:** `Token 2`
*   **计算:** $Q_3 = \text{Proj}_Q(\text{Hidden}_3)$
*   **注意力:** $\text{Attn}(Q_3, [K_1, K_2, K_3], [V_1, V_2, V_3])$
*   **注意:** 依然只需要 $K_{1:3}, V_{1:3}$，不需要 $Q_1, Q_2$。

**结论：** 第 $t$ 步的计算只依赖 **当前的 $Q_t$** 和 **历史的 $K_{1:t}, V_{1:t}$**。历史的 $Q_{1:t-1}$ 在数学公式中从未出现。

---



### 5. KV Cache 的效率优化 (Efficiency)

这是 KV Cache 存在的根本原因：

*   **如果不这样设计：** 如果 $Q_t$ 也需要像 $K/V$ 一样去访问所有历史数据才能生成，那么每一步推理的计算量就不会是 $O(1)$，而是 $O(N)$，KV Cache 就失去了意义。
*   **这样设计的好处：**
    *   **$Q_t$ 计算：** 仅需当前输入 $X_t$，计算量极小。
    *   **$K_t, V_t$ 计算：** 仅需当前输入 $X_t$，计算后存入 Cache。
    *   **注意力计算：** $Q_t$ (向量) 与 Cache 中所有的 $K$ (矩阵) 做点积。
    *   **结果：** 避免了重新计算所有历史 token 的 $Q, K, V$。

### 

### 6. KV Caching的数学表达

To explain **KV Caching** mathematically, we must first look at the standard **Attention** formula and then see how it is decomposed for a single new token during inference.

In a standard Transformer, the attention for a sequence of length $L$ is:

$$\text{Attention}(Q, K, V) = \text{Softmax}\left(\frac{QK^T}{\sqrt{d_k}}\right)V$$

Where $Q, K, V \in \mathbb{R}^{L \times d}$.

------

#### 1. The Inference Step (Time $t$)

During inference, we are not processing a whole matrix $Q$. We are only processing the **last** token generated. Let’s call the query for the current new token $q_t \in \mathbb{R}^{1 \times d}$.

#### The State of the Cache

At time $t$, our KV Cache already stores all previous keys and values:

- $K_{past} = [k_1, k_2, \dots, k_{t-1}]^T \in \mathbb{R}^{(t-1) \times d}$
- $V_{past} = [v_1, v_2, \dots, v_{t-1}]^T \in \mathbb{R}^{(t-1) \times d}$

#### The Update Step

We compute the key and value for the current token:

$$k_t = x_t W_K, \quad v_t = x_t W_V$$

Then, we **concatenate** them to the existing cache:

$$K_{current} = \begin{bmatrix} K_{past} \\ k_t \end{bmatrix}, \quad V_{current} = \begin{bmatrix} V_{past} \\ v_t \end{bmatrix}$$

Now, $K_{current}$ and $V_{current}$ are both matrices in $\mathbb{R}^{t \times d}$.

------

#### 2. Calculating the New Attention Scores

Now we compute the attention for only the current token $q_t$ against the entire history.

#### The Score Vector ($a_t$)

We calculate the dot product of the current query with all keys in the updated cache:

$$e_t = \frac{q_t K_{current}^T}{\sqrt{d_k}}$$

This results in a row vector $e_t \in \mathbb{R}^{1 \times t}$, where each element $e_{t,i}$ represents the raw score between the current token $t$ and all previous tokens $i \in [1, t]$.

#### The Softmax (Weights)

We apply Softmax to get the attention weights $\alpha_t$:

$$\alpha_t = \text{Softmax}(e_t) = \left[ \frac{\exp(e_{t,1})}{\sum_{j=1}^t \exp(e_{t,j})}, \dots, \frac{\exp(e_{t,t})}{\sum_{j=1}^t \exp(e_{t,j})} \right]$$

------

#### 3. The Weighted Output

The final output vector $o_t$ for this time step is the weighted sum of all values in the cache:

$$o_t = \alpha_t V_{current} = \sum_{i=1}^t \alpha_{t,i} v_i$$

This $o_t \in \mathbb{R}^{1 \times d}$ is the context-aware representation of the new token, which is then passed to the Feed-Forward Network (FFN).

------

#### 4. Why this is efficient (The "Math" of Speed)

Compare the computational complexity of the **Attention** step:

| **Feature**       | **Without Cache (Full Matrix)**                         | **With KV Cache (Vector-Matrix)**                    |
| ----------------- | ------------------------------------------------------- | ---------------------------------------------------- |
| **Q Matrix Size** | $t \times d$                                            | $1 \times d$                                         |
| **Dot Product**   | $(t \times d) \times (d \times t) \rightarrow O(t^2 d)$ | $(1 \times d) \times (d \times t) \rightarrow O(td)$ |
| **V Matrix Mult** | $(t \times t) \times (t \times d) \rightarrow O(t^2 d)$ | $(1 \times t) \times (t \times d) \rightarrow O(td)$ |

**Result:** By caching, we reduce the computational cost per token from quadratic $O(t^2)$ to linear $O(t)$ relative to the sequence length.

假设 $B=1, H=32, D_{head}=128, t=512$:

| 张量        | 维度                | 元素数量 (约) |
| :---------- | :------------------ | :------------ |
| $Q_t$       | $(1, 32, 1, 128)$   | 4K            |
| $K_{cache}$ | $(1, 32, 511, 128)$ | 8.4M          |
| $V_{cache}$ | $(1, 32, 511, 128)$ | 8.4M          |
| $K_{full}$  | $(1, 32, 512, 128)$ | 8.4M          |
| 注意力分数  | $(1, 32, 1, 512)$   | 16K           |

**关键点：** $Q$ 的序列维度永远是 **1**，而 $K, V$ 的序列维度是 **$t$**（当前总长度）。

---

### 总结

| 阶段                 | Query ($Q$) 来源   | Key/Value ($K, V$) 来源     | 原因                               |
| :------------------- | :----------------- | :-------------------------- | :--------------------------------- |
| **Prefill (预填充)** | 所有 Prompt Tokens | 所有 Prompt Tokens          | 并行计算，无 Cache 限制            |
| **Decoding (推理)**  | **仅当前 Token**   | **当前 Token + 历史 Cache** | **自回归生成逻辑 + KV Cache 优化** |

**一句话总结：** 因为推理是“一步步走”的，当前步骤的 **任务** 是由当前状态定义的（所以 $Q$ 来自当前），而完成任务所需的 **背景知识** 存储在历史中（所以 $K, V$ 来自历史缓存）。

---

# Transformer Decoder Inference with KV Cache - Complete PyTorch Implementation

This implementation demonstrates the full inference process with KV caching, including **Prefill** and **Decoding** phases, with clear dimension tracking.

```python
import torch
import torch.nn as nn
import torch.nn.functional as F
import math
from typing import List, Optional, Tuple

# ============================================================================
# 1. ROTARY POSITIONAL EMBEDDING (RoPE)
# ============================================================================

class RotaryEmbedding(nn.Module):
    """RoPE for position encoding"""
    def __init__(self, dim: int, max_seq_len: int = 2048):
        super().__init__()
        self.dim = dim
        inv_freq = 1.0 / (10000 ** (torch.arange(0, dim, 2).float() / dim))
        self.register_buffer('inv_freq', inv_freq)
        self.max_seq_len = max_seq_len
        
    def forward(self, x: torch.Tensor, seq_len: int) -> torch.Tensor:
        """
        Args:
            x: (B, H, T, D_head)
            seq_len: total sequence length for position IDs
        Returns:
            x_rot: (B, H, T, D_head) with RoPE applied
        """
        t = torch.arange(seq_len, device=x.device).type_as(self.inv_freq)
        freqs = torch.einsum('i,j->ij', t, self.inv_freq)
        emb = torch.cat((freqs, freqs), dim=-1).to(x.device)
        
        cos = emb.cos()[None, None, :, :]  # (1, 1, T, D)
        sin = emb.sin()[None, None, :, :]  # (1, 1, T, D)
        
        x_rot = (x * cos) + (self.rotate_half(x) * sin)
        return x_rot

    def rotate_half(self, x: torch.Tensor) -> torch.Tensor:
        x1, x2 = x[..., :x.shape[-1]//2], x[..., x.shape[-1]//2:]
        return torch.cat((-x2, x1), dim=-1)


# ============================================================================
# 2. KV CACHE STRUCTURE
# ============================================================================

class KVCache:
    """
    Manages KV Cache for inference.
    Stores K and V for each layer.
    """
    def __init__(self, batch_size: int, num_heads: int, head_dim: int, 
                 max_seq_len: int, device: torch.device):
        self.batch_size = batch_size
        self.num_heads = num_heads
        self.head_dim = head_dim
        self.max_seq_len = max_seq_len
        self.device = device
        
        # K_cache[layer] = (B, H, max_seq_len, D_head)
        # V_cache[layer] = (B, H, max_seq_len, D_head)
        self.k_cache: List[torch.Tensor] = []
        self.v_cache: List[torch.Tensor] = []
        self.seq_len = 0  # Current sequence length
        
    def initialize(self, num_layers: int):
        """Initialize cache tensors for all layers"""
        for _ in range(num_layers):
            k = torch.zeros(
                (self.batch_size, self.num_heads, self.max_seq_len, self.head_dim),
                device=self.device, dtype=torch.float16
            )
            v = torch.zeros(
                (self.batch_size, self.num_heads, self.max_seq_len, self.head_dim),
                device=self.device, dtype=torch.float16
            )
            self.k_cache.append(k)
            self.v_cache.append(v)
        self.seq_len = 0
        
    def update(self, layer_idx: int, k: torch.Tensor, v: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Update cache with new K, V and return full K, V for attention.
        
        Args:
            layer_idx: layer index
            k: (B, H, T_new, D_head) - new keys
            v: (B, H, T_new, D_head) - new values
        Returns:
            k_full: (B, H, T_total, D_head) - all keys including history
            v_full: (B, H, T_total, D_head) - all values including history
        """
        T_new = k.shape[2]
        
        # Store new K, V in cache at position [seq_len : seq_len + T_new]
        self.k_cache[layer_idx][:, :, self.seq_len:self.seq_len + T_new] = k
        self.v_cache[layer_idx][:, :, self.seq_len:self.seq_len + T_new] = v
        
        # Return full K, V up to current sequence length
        k_full = self.k_cache[layer_idx][:, :, :self.seq_len + T_new]
        v_full = self.v_cache[layer_idx][:, :, :self.seq_len + T_new]
        
        return k_full, v_full
    
    def step(self, num_tokens: int):
        """Advance sequence length after processing"""
        self.seq_len += num_tokens
        
    def clear(self):
        """Reset cache for new sequence"""
        self.seq_len = 0


# ============================================================================
# 3. ATTENTION LAYER WITH KV CACHE SUPPORT
# ============================================================================

class AttentionWithCache(nn.Module):
    """Multi-head Attention with KV Cache support"""
    def __init__(self, d_model: int, num_heads: int, max_seq_len: int = 2048):
        super().__init__()
        self.d_model = d_model
        self.num_heads = num_heads
        self.head_dim = d_model // num_heads
        self.scale = self.head_dim ** -0.5
        
        self.rope = RotaryEmbedding(self.head_dim, max_seq_len)
        
        self.W_q = nn.Linear(d_model, d_model, bias=False)
        self.W_k = nn.Linear(d_model, d_model, bias=False)
        self.W_v = nn.Linear(d_model, d_model, bias=False)
        self.W_out = nn.Linear(d_model, d_model, bias=False)
        
    def forward(self, x: torch.Tensor, kv_cache: Optional[KVCache], 
                layer_idx: int, is_prefill: bool = False) -> torch.Tensor:
        """
        Args:
            x: (B, T, D_model) - input hidden states
            kv_cache: KVCache object (None for prefill without cache)
            layer_idx: current layer index
            is_prefill: whether this is prefill phase
        Returns:
            output: (B, T, D_model) - attention output
        """
        B, T, D = x.shape
        
        # Project Q, K, V
        # x: (B, T, D) → Q,K,V: (B, T, D)
        Q = self.W_q(x)
        K = self.W_k(x)
        V = self.W_v(x)
        
        # Reshape for multi-head
        # (B, T, D) → (B, H, T, D_head)
        Q = Q.view(B, T, self.num_heads, self.head_dim).transpose(1, 2)
        K = K.view(B, T, self.num_heads, self.head_dim).transpose(1, 2)
        V = V.view(B, T, self.num_heads, self.head_dim).transpose(1, 2)
        
        # Apply RoPE
        # For prefill: seq_len = T
        # For decoding: seq_len = kv_cache.seq_len + T
        seq_len_for_rope = kv_cache.seq_len + T if kv_cache else T
        Q = self.rope(Q, seq_len_for_rope)
        K = self.rope(K, seq_len_for_rope)
        
        # Handle KV Cache
        if kv_cache is not None:
            # Update cache and get full K, V
            K, V = kv_cache.update(layer_idx, K, V)
            T_kv = K.shape[2]  # Total sequence length including history
        else:
            T_kv = T
        
        # Causal Mask (only needed for prefill)
        if is_prefill:
            # Create causal mask: (T_kv, T_kv)
            mask = torch.triu(
                torch.ones(T_kv, T_kv, device=x.device, dtype=torch.bool), 
                diagonal=1
            )
            # For prefill, Q and K both have length T
            # Mask shape: (1, 1, T, T)
            mask = mask[:T, :T].unsqueeze(0).unsqueeze(0)
        else:
            # Decoding: Q has length 1, K has length T_kv
            # No causal mask needed (Q can only see past K in cache)
            mask = None
        
        # Scaled Dot-Product Attention
        # Q: (B, H, T_q, D_head), K: (B, H, T_kv, D_head)
        # Scores: (B, H, T_q, T_kv)
        scores = torch.matmul(Q, K.transpose(-2, -1)) * self.scale
        
        if mask is not None:
            scores.masked_fill_(mask, -1e9)
        
        attn_probs = F.softmax(scores, dim=-1)
        
        # Output: (B, H, T_q, D_head)
        output = torch.matmul(attn_probs, V)
        
        # Merge heads and project
        # (B, H, T_q, D_head) → (B, T_q, D)
        output = output.transpose(1, 2).contiguous().view(B, T, D)
        output = self.W_out(output)
        
        return output


# ============================================================================
# 4. TRANSFORMER DECODER LAYER
# ============================================================================

class TransformerDecoderLayer(nn.Module):
    """Single Transformer Decoder Layer"""
    def __init__(self, d_model: int, num_heads: int, d_ff: int, 
                 max_seq_len: int = 2048):
        super().__init__()
        self.attention = AttentionWithCache(d_model, num_heads, max_seq_len)
        self.ffn = nn.Sequential(
            nn.Linear(d_model, d_ff),
            nn.GELU(),
            nn.Linear(d_ff, d_model)
        )
        self.norm1 = nn.LayerNorm(d_model)
        self.norm2 = nn.LayerNorm(d_model)
        
    def forward(self, x: torch.Tensor, kv_cache: Optional[KVCache], 
                layer_idx: int, is_prefill: bool = False) -> torch.Tensor:
        # Attention with residual
        attn_out = self.attention(self.norm1(x), kv_cache, layer_idx, is_prefill)
        x = x + attn_out
        
        # FFN with residual
        ffn_out = self.ffn(self.norm2(x))
        x = x + ffn_out
        
        return x


# ============================================================================
# 5. FULL TRANSFORMER DECODER MODEL
# ============================================================================

class TransformerDecoder(nn.Module):
    """Complete Transformer Decoder with KV Cache Support"""
    def __init__(self, vocab_size: int, d_model: int = 512, num_heads: int = 8, 
                 num_layers: int = 4, d_ff: int = 2048, max_seq_len: int = 2048):
        super().__init__()
        self.vocab_size = vocab_size
        self.d_model = d_model
        self.num_heads = num_heads
        self.num_layers = num_layers
        self.max_seq_len = max_seq_len
        
        self.embed = nn.Embedding(vocab_size, d_model)
        self.layers = nn.ModuleList([
            TransformerDecoderLayer(d_model, num_heads, d_ff, max_seq_len)
            for _ in range(num_layers)
        ])
        self.norm = nn.LayerNorm(d_model)
        self.lm_head = nn.Linear(d_model, vocab_size, bias=False)
        
        # Initialize weights
        self._init_weights()
        
    def _init_weights(self):
        for p in self.parameters():
            if p.dim() > 1:
                nn.init.xavier_uniform_(p)
                
    def forward(self, input_ids: torch.Tensor, kv_cache: Optional[KVCache] = None,
                is_prefill: bool = False) -> torch.Tensor:
        """
        Args:
            input_ids: (B, T) - token IDs
            kv_cache: KVCache object (None for prefill)
            is_prefill: whether this is prefill phase
        Returns:
            logits: (B, T, V) - vocabulary logits
        """
        B, T = input_ids.shape
        
        # Embedding
        # (B, T) → (B, T, D_model)
        x = self.embed(input_ids)
        
        # Pass through all layers
        for layer_idx, layer in enumerate(self.layers):
            x = layer(x, kv_cache, layer_idx, is_prefill)
        
        # Final norm and LM head
        x = self.norm(x)
        # (B, T, D_model) → (B, T, V)
        logits = self.lm_head(x)
        
        return logits
    
    def generate(self, prompt_ids: torch.Tensor, max_new_tokens: int = 50,
                 temperature: float = 1.0, top_k: int = None) -> torch.Tensor:
        """
        Complete generation loop with KV Cache.
        
        Args:
            prompt_ids: (B, T_prompt) - prompt token IDs
            max_new_tokens: maximum tokens to generate
            temperature: sampling temperature
            top_k: top-k sampling
        Returns:
            generated: (B, T_prompt + new_tokens) - full generated sequence
        """
        B, T_prompt = prompt_ids.shape
        device = prompt_ids.device
        
        # Initialize KV Cache
        kv_cache = KVCache(
            batch_size=B,
            num_heads=self.num_heads,
            head_dim=self.d_model // self.num_heads,
            max_seq_len=self.max_seq_len,
            device=device
        )
        kv_cache.initialize(self.num_layers)
        
        # =====================================================================
        # PHASE 1: PREFILL
        # Process entire prompt in parallel, build initial KV Cache
        # =====================================================================
        print(f"\n{'='*60}")
        print(f"PREFILL PHASE")
        print(f"{'='*60}")
        print(f"Input shape: {prompt_ids.shape}")
        print(f"Processing {T_prompt} tokens in parallel...")
        
        with torch.no_grad():
            # Forward pass on full prompt
            # logits: (B, T_prompt, V)
            logits = self.forward(prompt_ids, kv_cache, is_prefill=True)
            
            # Update cache sequence length
            kv_cache.step(T_prompt)
            
            # Get logits for last token only (to predict first new token)
            next_logits = logits[:, -1, :]  # (B, V)
            
            print(f"KV Cache seq_len after prefill: {kv_cache.seq_len}")
            print(f"Cache K shape per layer: {kv_cache.k_cache[0].shape}")
            print(f"Cache V shape per layer: {kv_cache.v_cache[0].shape}")
        
        # =====================================================================
        # PHASE 2: DECODING
        # Generate tokens one-by-one, use KV Cache
        # =====================================================================
        print(f"\n{'='*60}")
        print(f"DECODING PHASE")
        print(f"{'='*60}")
        
        generated_tokens = list(prompt_ids[0].cpu().numpy())
        
        with torch.no_grad():
            for step in range(max_new_tokens):
                # Input is only the last generated token
                # input_token: (B, 1)
                input_token = torch.tensor([[generated_tokens[-1]]], device=device)
                
                # Forward pass with cache
                # logits: (B, 1, V)
                logits = self.forward(input_token, kv_cache, is_prefill=False)
                
                # Update cache sequence length
                kv_cache.step(1)
                
                # Sample next token
                next_logits = logits[:, -1, :] / temperature  # (B, V)
                
                if top_k is not None:
                    indices_to_remove = next_logits < torch.topk(next_logits, top_k)[0][..., -1, None]
                    next_logits[indices_to_remove] = -float('inf')
                
                probs = F.softmax(next_logits, dim=-1)
                next_token = torch.multinomial(probs, num_samples=1)  # (B, 1)
                
                generated_tokens.append(next_token[0, 0].item())
                
                # Print progress
                if step < 10 or step % 10 == 0:
                    print(f"Step {step+1:3d}: Token {next_token[0,0].item():5d}, "
                          f"Cache seq_len: {kv_cache.seq_len:4d}, "
                          f"Input shape: {input_token.shape}, "
                          f"Logits shape: {logits.shape}")
                
                # Check for EOS (assume token 0 is EOS for demo)
                if next_token[0, 0].item() == 0:
                    print(f"\n[EOS] generated at step {step+1}")
                    break
        
        print(f"\nGeneration complete. Total tokens: {len(generated_tokens)}")
        print(f"Final KV Cache seq_len: {kv_cache.seq_len}")
        
        return torch.tensor([generated_tokens], device=device)


# ============================================================================
# 6. DEMONSTRATION & DIMENSION TRACKING
# ============================================================================

def demonstrate_kv_cache_inference():
    """Complete demonstration of KV Cache inference with dimension tracking"""
    
    print("\n" + "="*80)
    print("TRANSFORMER DECODER INFERENCE WITH KV CACHE - DIMENSION DEMONSTRATION")
    print("="*80)
    
    # Configuration
    vocab_size = 1000
    d_model = 512
    num_heads = 8
    head_dim = d_model // num_heads  # 64
    num_layers = 4
    batch_size = 1
    prompt_length = 16
    max_new_tokens = 10
    
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"\nDevice: {device}")
    print(f"Model Config: d_model={d_model}, heads={num_heads}, head_dim={head_dim}")
    print(f"Prompt Length: {prompt_length}, Max New Tokens: {max_new_tokens}")
    
    # Create model
    model = TransformerDecoder(
        vocab_size=vocab_size,
        d_model=d_model,
        num_heads=num_heads,
        num_layers=num_layers,
        max_seq_len=512
    ).to(device)
    model.eval()
    
    # Create dummy prompt
    prompt_ids = torch.randint(1, vocab_size, (batch_size, prompt_length)).to(device)
    
    print("\n" + "-"*80)
    print("DIMENSION FLOW THROUGH INFERENCE")
    print("-"*80)
    
    # Initialize cache
    kv_cache = KVCache(
        batch_size=batch_size,
        num_heads=num_heads,
        head_dim=head_dim,
        max_seq_len=512,
        device=device
    )
    kv_cache.initialize(num_layers)
    
    print(f"\n1. INPUT (Prefill):")
    print(f"   prompt_ids.shape = {prompt_ids.shape}")
    print(f"   Expected: (B={batch_size}, T={prompt_length})")
    
    print(f"\n2. EMBEDDING:")
    print(f"   After embed: (B={batch_size}, T={prompt_length}, D={d_model})")
    
    print(f"\n3. ATTENTION LAYER (Prefill):")
    print(f"   Q, K, V shape: (B={batch_size}, H={num_heads}, T={prompt_length}, D_head={head_dim})")
    print(f"   Attention Scores: (B={batch_size}, H={num_heads}, T={prompt_length}, T={prompt_length})")
    print(f"   Causal Mask: APPLIED (triangular)")
    print(f"   Output: (B={batch_size}, T={prompt_length}, D={d_model})")
    
    print(f"\n4. KV CACHE AFTER PREFILL:")
    print(f"   K_cache per layer: (B={batch_size}, H={num_heads}, max_seq=512, D_head={head_dim})")
    print(f"   Active seq_len: {prompt_length}")
    print(f"   Memory per layer: {batch_size * num_heads * prompt_length * head_dim * 2 * 2 / 1024:.2f} KB (FP16)")
    
    print(f"\n5. DECODING STEP (t = {prompt_length + 1}):")
    print(f"   Input token: (B={batch_size}, T=1)")
    print(f"   Q shape: (B={batch_size}, H={num_heads}, T=1, D_head={head_dim})")
    print(f"   K_new, V_new: (B={batch_size}, H={num_heads}, T=1, D_head={head_dim})")
    print(f"   K_cache (full): (B={batch_size}, H={num_heads}, T={prompt_length+1}, D_head={head_dim})")
    print(f"   Attention Scores: (B={batch_size}, H={num_heads}, T=1, T={prompt_length+1})")
    print(f"   Causal Mask: NOT NEEDED (Q only sees cached K)")
    print(f"   Output: (B={batch_size}, T=1, D={d_model})")
    print(f"   Logits: (B={batch_size}, T=1, V={vocab_size})")
    
    print(f"\n6. MEMORY COMPARISON:")
    total_seq = prompt_length + max_new_tokens
    cache_memory_standard = (batch_size * num_heads * total_seq * head_dim * 2 * 2) / (1024*1024)
    print(f"   Standard MHA Cache ({total_seq} tokens): {cache_memory_standard:.2f} MB")
    print(f"   Without Cache (recompute each step): Would be {max_new_tokens}x slower")
    
    # Run actual generation
    print(f"\n{'='*80}")
    print("RUNNING ACTUAL GENERATION")
    print(f"{'='*80}")
    
    generated = model.generate(prompt_ids, max_new_tokens=max_new_tokens, temperature=1.0)
    
    print(f"\nFinal Output Shape: {generated.shape}")
    print(f"Expected: (B={batch_size}, T={prompt_length + max_new_tokens})")
    
    return model, kv_cache


# ============================================================================
# 7. MLA VARIANT (Optional - Shows Compression)
# ============================================================================

class MLALayer(nn.Module):
    """MLA Layer with Latent Cache Compression"""
    def __init__(self, d_model: int, num_heads: int, d_latent: int, max_seq_len: int = 2048):
        super().__init__()
        self.num_heads = num_heads
        self.head_dim = d_model // num_heads
        self.d_latent = d_latent
        self.scale = self.head_dim ** -0.5
        
        self.rope = RotaryEmbedding(self.head_dim, max_seq_len)
        
        # Compression
        self.W_down = nn.Linear(d_model, d_latent, bias=False)
        self.W_uk = nn.Linear(d_latent, d_model, bias=False)
        self.W_uv = nn.Linear(d_latent, d_model, bias=False)
        
        # Decoupled Query
        self.W_q_direct = nn.Linear(d_model, d_model, bias=False)
        self.W_q_latent = nn.Linear(d_latent, d_model, bias=False)
        
        self.W_out = nn.Linear(d_model, d_model, bias=False)
        
    def forward(self, x: torch.Tensor, latent_cache: List[torch.Tensor],
                layer_idx: int, is_prefill: bool = False) -> torch.Tensor:
        B, T, D = x.shape
        
        # Compress to latent
        c = self.W_down(x)  # (B, T, D_latent)
        
        # Reconstruct K, V
        K = self.W_uk(c).view(B, T, self.num_heads, self.head_dim).transpose(1, 2)
        V = self.W_uv(c).view(B, T, self.num_heads, self.head_dim).transpose(1, 2)
        
        # Query (decoupled)
        Q_direct = self.W_q_direct(x)
        Q_latent = self.W_q_latent(c)
        Q = (Q_direct + Q_latent).view(B, T, self.num_heads, self.head_dim).transpose(1, 2)
        
        # RoPE
        seq_len = len(latent_cache[layer_idx]) + T if latent_cache else T
        Q = self.rope(Q, seq_len)
        K = self.rope(K, seq_len)
        
        # Handle cache
        if latent_cache:
            # Append new latent to cache
            latent_cache[layer_idx].append(c)  # Store (B, 1, D_latent)
            
            # Reconstruct full K, V from all latent
            c_full = torch.cat(latent_cache[layer_idx], dim=1)  # (B, T_total, D_latent)
            K = self.W_uk(c_full).view(B, -1, self.num_heads, self.head_dim).transpose(1, 2)
            V = self.W_uv(c_full).view(B, -1, self.num_heads, self.head_dim).transpose(1, 2)
            K = self.rope(K, K.shape[2])
            
            T_kv = K.shape[2]
        else:
            latent_cache.append([c])
            T_kv = T
        
        # Attention (no causal mask for decoding)
        scores = torch.matmul(Q, K.transpose(-2, -1)) * self.scale
        attn_probs = F.softmax(scores, dim=-1)
        output = torch.matmul(attn_probs, V)
        
        output = output.transpose(1, 2).contiguous().view(B, T, D)
        return self.W_out(output), c


# ============================================================================
# 8. RUN DEMONSTRATION
# ============================================================================

if __name__ == "__main__":
    # Set random seed for reproducibility
    torch.manual_seed(42)
    
    # Run the complete demonstration
    model, kv_cache = demonstrate_kv_cache_inference()
    
    print("\n" + "="*80)
    print("KEY TAKEAWAYS")
    print("="*80)
    print("""
    1. KV CACHE STRUCTURE:
       - Stores K, V for all layers: (B, H, max_seq_len, D_head)
       - Avoids recomputing historical K, V at each step
    
    2. TWO PHASES:
       - Prefill: Process prompt in parallel, build cache, apply causal mask
       - Decoding: Process one token at a time, use cache, no causal mask needed
    
    3. DIMENSION FLOW:
       - Input: (B, T, D_model) → Prefill: T=prompt, Decoding: T=1
       - Q: (B, H, T_q, D_head) → T_q=1 in decoding
       - K, V: (B, H, T_kv, D_head) → T_kv grows with each step
       - Output: (B, T_q, V) → Decoding: (B, 1, V)
    
    4. WHY Q NOT CACHED:
       - Q represents "current query" - only needed for current step
       - K, V represent "historical knowledge" - needed for all future steps
    
    5. MEMORY SAVINGS:
       - Without cache: O(N²) computation per step
       - With cache: O(N) computation, but O(N) memory
       - MLA: Compresses K, V to latent c → 90% memory reduction
    
    6. TRAINING-INFERENCE ALIGNMENT:
       - SFT with prompt masking matches Prefill (no loss) + Decoding (loss)
       - Special tokens (<eos>) learned during SFT control generation stopping
    """)
```

## Key Features of This Implementation

### 1. **Complete KV Cache Management**
- `KVCache` class handles storage and retrieval
- Tracks sequence length automatically
- Supports both prefill and decoding phases

### 2. **Clear Dimension Tracking**
- Every tensor shape is documented in comments
- Print statements show dimension flow during execution
- Easy to follow the (B, H, T, D) transitions

### 3. **Two-Phase Inference**
- **Prefill**: Parallel processing, causal mask applied, builds initial cache
- **Decoding**: Sequential processing, no causal mask, uses cache

### 4. **MLA Variant Included**
- Shows how latent compression works
- Demonstrates 90% memory savings potential

### 5. **Educational Output**
- Prints cache sizes, sequence lengths, and shapes at each step
- Shows memory calculations for understanding optimization impact

### 6. **Production-Ready Patterns**
- Uses `torch.no_grad()` for inference
- Supports temperature and top-k sampling
- Handles EOS token detection

Run this code to see the complete inference process with KV caching in action!