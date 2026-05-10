# Step 4 Decoder Block Implementation

To wrap up discussion of step 1 to step 3,  let's take a look of how to implement the overall architecture.

---

[TOC]

Here is a clean, modular approach to building the **Decoder Block** (often called the Transformer Decoder Layer).

------

### 1. The Architecture Breakdown

A standard decoder-only block consists of two primary sub-layers:

1. **Masked Multi-Head Self-Attention:** Ensures the model only looks at previous tokens.
2. **Position-wise Feed-Forward Network (FFN):** Processes the representation independently at each position.
3. **Add & Norm:** Residual connections followed by Layer Normalization for stability.

------

### 2. Implementation Using PyTorch

We will use PyTorch for this implementation.

Python

```
import torch
import torch.nn as nn
import torch.nn.functional as F

class DecoderBlock(nn.Module):
    def __init__(self, d_model, n_head, d_ff, dropout=0.1):
        super().__init__()
        
        # 1. Masked Multi-Head Attention
        self.masked_attn = nn.MultiheadAttention(d_model, n_head, batch_first=True)
        
        # 2. FFN
        self.ffn = nn.Sequential(
            nn.Linear(d_model, d_ff),
            nn.GELU(),
            nn.Linear(d_ff, d_model)
        )
        
        # 3. Normalization & Dropout
        self.norm1 = nn.LayerNorm(d_model)
        self.norm2 = nn.LayerNorm(d_model)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x, mask=None):
        # Attention sub-layer
        attn_out, _ = self.masked_attn(x, x, x, attn_mask=mask, is_causal=True)
        x = self.norm1(x + self.dropout(attn_out))
        
        # FFN sub-layer
        ffn_out = self.ffn(x)
        x = self.norm2(x + self.dropout(ffn_out))
        
        return x
```

------

### 3. Key Concepts & Tips

- **The Mask:** In decoder-only models, you must prevent the model from "cheating" by seeing the future. Setting `is_causal=True` in `nn.MultiheadAttention` handles this automatically by applying a lower-triangular mask.
- **Layer Norm Placement:** The code above uses **Post-LN** (standard). If you encounter training instability (common in deep stacks), consider **Pre-LN**, where you apply `LayerNorm` *before* the attention and FFN blocks. Most modern LLMs use Pre-LN.
- **The FFN Expansion:** Note that `d_ff` is typically $4 \times d_{model}$. This expansion gives the model the "workspace" needed to store knowledge.
- **Residual Connections ($x + Sublayer(x)$):** These are non-negotiable. They allow gradients to flow through the deep stack without vanishing.

------

### 4. Vibe Coding: Prompting for Iteration

When "vibe coding" (using an AI assistant to help you write code iteratively), use these prompt strategies to keep your logic clean:

**To refine the architecture:**

> "I have the base decoder block. Can we refactor this to use Pre-LN instead of Post-LN, and explain why this improves gradient stability during early training?"

**To add complexity:**

> "I want to add Rotary Positional Embeddings (RoPE) to the attention mechanism. Can you integrate a RoPE function into my `DecoderBlock` without breaking the current forward pass?"

**To debug:**

> "My loss is not decreasing. Can you provide a snippet to add a forward hook to my block that prints the mean and variance of the activations after the LayerNorm? I want to check for exploding gradients."

------

### Pro-Tips for Success

1. **Shapes are everything:** Always print `x.shape` inside the `forward` pass during development to ensure your `[batch, seq_len, d_model]` dimensions are consistent.
2. **Initialization:** Use `nn.init.xavier_uniform_` or the default PyTorch initializations. Poor initialization is the #1 cause of "loss = NaN."
3. **Precision:** Start with `float32` for debugging. Only move to `bfloat16` once you confirm the model is learning.

----



## Implementation from Scratch

Building each components from the "metal" is the best way to demystify the Transformer. Let’s break it down into the core building blocks.

------

### 1. Multi-Head Attention (The "Thinking" Mechanism)

We need to project inputs into Queries ($Q$), Keys ($K$), and Values ($V$). The causal mask ensures position $i$ can only attend to $0 \dots i$.

Python

```
import torch
import torch.nn as nn
import math

class CustomAttention(nn.Module):
    def __init__(self, d_model, n_head):
        super().__init__()
        self.d_model, self.n_head = d_model, n_head
        self.head_dim = d_model // n_head
        self.w_qkv = nn.Linear(d_model, 3 * d_model)
        self.w_out = nn.Linear(d_model, d_model)

    def forward(self, x):
        B, T, C = x.shape
        qkv = self.w_qkv(x) # [B, T, 3*C]
        q, k, v = qkv.chunk(3, dim=-1)
        
        # Reshape for multi-head: [B, T, n_head, head_dim] -> [B, n_head, T, head_dim]
        q = q.view(B, T, self.n_head, self.head_dim).transpose(1, 2)
        k = k.view(B, T, self.n_head, self.head_dim).transpose(1, 2)
        v = v.view(B, T, self.n_head, self.head_dim).transpose(1, 2)

        # Scaled Dot-Product Attention
        attn = (q @ k.transpose(-2, -1)) * (1.0 / math.sqrt(self.head_dim))
        
        # Apply Causal Mask (Lower triangular matrix)
        mask = torch.tril(torch.ones(T, T)).view(1, 1, T, T).to(x.device)
        attn = attn.masked_fill(mask == 0, float('-inf'))
        attn = F.softmax(attn, dim=-1)
        
        out = (attn @ v).transpose(1, 2).contiguous().view(B, T, C)
        return self.w_out(out)
```

------

### 2. Layer Normalization

Layer Norm normalizes across the `d_model` dimension for each token independently, keeping the activations stable.

Python

```
class CustomLayerNorm(nn.Module):
    def __init__(self, d_model, eps=1e-5):
        super().__init__()
        self.gamma = nn.Parameter(torch.ones(d_model))
        self.beta = nn.Parameter(torch.zeros(d_model))
        self.eps = eps

    def forward(self, x):
        mean = x.mean(dim=-1, keepdim=True)
        var = x.var(dim=-1, keepdim=True, unbiased=False)
        return self.gamma * (x - mean) / torch.sqrt(var + self.eps) + self.beta
```

------

#### Tips for your "From Scratch" Journey

- **Dimensionality Check:** When writing your `transpose` operations in Multi-Head Attention, track the shape carefully. The transition from `[B, T, C]` to `[B, n_head, T, head_dim]` is the most common place for bugs.
- **The Mask:** The `masked_fill` with `-inf` is critical. If you accidentally use a small number (like -100), the softmax won't zero out the future tokens correctly, leading to "leaky" attention.
- **Initialization:** If you build these from scratch, remember that `nn.Linear` layers in PyTorch initialize with specific schemes. If you use `nn.Parameter` for weights instead, you **must** manually initialize them (e.g., Kaiming or Xavier initialization), or your model will fail to converge.

#### Vibe Coding Prompt Idea

To practice implementing this, try this prompt with your AI:

> "I have implemented the individual components for a Transformer decoder. Can you act as a senior researcher and help me construct the full `DecoderStack` class using these modules? Also, please write a small forward pass check with a dummy input tensor of shape `(2, 4, 32)` to ensure the dimensions remain stable throughout the entire pass."

---

### 3. Decoder Model

To wrap up your `CustomLinear`, `CustomAttention`, `CustomLayerNorm`, and `CustomFFN` into a full Transformer Decoder, you need to create a **Decoder Block** (often called a Transformer Layer) and then stack those blocks into a **Transformer Model**.

#### 1. The Decoder Block (The "Stackable" Unit)

This unit connects your sub-layers using residual connections and normalization.

Python

```
class DecoderBlock(nn.Module):
    def __init__(self, d_model, n_head, d_ff):
        super().__init__()
        # Use your custom components
        self.attn = CustomAttention(d_model, n_head)
        self.ln1 = CustomLayerNorm(d_model)
        self.ffn = CustomFFN(d_model, d_ff)
        self.ln2 = CustomLayerNorm(d_model)

    def forward(self, x):
        # Residual connection 1: Attention
        x = x + self.attn(self.ln1(x))
        # Residual connection 2: FFN
        x = x + self.ffn(self.ln2(x))
        return x
```

------

#### 2. The Complete Decoder Model

This module handles the input embeddings, the stack of decoder blocks, and the final linear "head" that predicts the next token.

Python

```
class DecoderModel(nn.Module):
    def __init__(self, vocab_size, d_model, n_head, d_ff, n_layers):
        super().__init__()
        self.token_emb = nn.Embedding(vocab_size, d_model)
        # Stacking the blocks using your custom sequential logic
        self.layers = CustomSequential(*[
            DecoderBlock(d_model, n_head, d_ff) for _ in range(n_layers)
        ])
        self.final_head = LanguageHead(d_model, vocab_size)

    def forward(self, idx):
        x = self.token_emb(idx)
        x = self.layers(x)
        logits = self.final_head(x)
        return logits
```

------

#### 3. Key Points for your Implementation

- **Residual Flow:** Notice `x = x + sublayer(norm(x))`. This is **Pre-LN** architecture. It is mathematically easier to train than Post-LN because the "identity" path (the `x +`) is cleaner, allowing gradients to flow unimpeded through the stack.
- **The Embedding Layer:** You don't need to build this from scratch; `nn.Embedding` is just a lookup table that maps token integers to vectors.
- **The Logits:** The `final_head` outputs unnormalized scores (logits). To get probabilities for token prediction, you would apply `F.softmax(logits, dim=-1)` during inference.

------

#### 4. Vibe Coding Tips: The "Test-Driven" Workflow

When you are implementing the full model, don't write it all at once. Use a **Test-Driven Development (TDD)** vibe:

1. **Start with the shape:** Create a dummy input `x = torch.randint(0, vocab_size, (1, 10))`.
2. **Step through manually:** Print the shape after every layer in your `forward` pass. If the shape changes unexpectedly, you've found your bug.
3. **Check the output:** The final output should have shape `(1, 10, vocab_size)`. If it does, your matrix multiplication dimensions are correct.

**Prompting Tip for Iteration:**

> "I have assembled the `DecoderBlock` and `DecoderModel`. Can you provide a code snippet for a 'Sanity Check' loop? I want to run a tiny bit of data through the model and see if the loss decreases after one backpropagation step. This will help me confirm my weight updates are working."

This will confirm that your `CustomLinear` layer is correctly registering gradients and updating weights!

---



Numpy-only Implementation 

Moving to **NumPy-only** implementation is the ultimate way to prove you understand the underlying linear algebra. Without PyTorch's `autograd`, you are responsible for two things:

1. **The Forward Pass:** Manually calculating the dot products and softmax.
2. **The Backward Pass:** Manually calculating the gradients for every weight and input.

Here is how you implement the core layers using nothing but NumPy.

------

### 1. NumPy Layer Norm

Layer Norm is a great starting point because it involves mean and variance, which have specific derivative rules.

Python

```
import numpy as np

class NumpyLayerNorm:
    def __init__(self, d_model, eps=1e-5):
        self.gamma = np.ones(d_model)
        self.beta = np.zeros(d_model)
        self.eps = eps

    def forward(self, x):
        self.x = x # Save for backward
        self.mean = x.mean(axis=-1, keepdims=True)
        self.var = x.var(axis=-1, keepdims=True)
        self.x_hat = (x - self.mean) / np.sqrt(self.var + self.eps)
        return self.gamma * self.x_hat + self.beta

    def backward(self, grad_output):
        # The derivation for LayerNorm backward is mathematically involved
        # but follows the chain rule through mean and variance.
        N, D = grad_output.shape
        d_gamma = np.sum(grad_output * self.x_hat, axis=0)
        d_beta = np.sum(grad_output, axis=0)
        
        dx_hat = grad_output * self.gamma
        d_var = np.sum(dx_hat * (self.x - self.mean) * -0.5 * (self.var + self.eps)**-1.5, axis=-1, keepdims=True)
        d_mean = np.sum(dx_hat * -1 / np.sqrt(self.var + self.eps), axis=-1, keepdims=True) + d_var * np.mean(-2 * (self.x - self.mean), axis=-1, keepdims=True)
        
        dx = (dx_hat / np.sqrt(self.var + self.eps)) + (d_var * 2 * (self.x - self.mean) / D) + (d_mean / D)
        return dx, d_gamma, d_beta
```

------

### 2. NumPy Multi-Head Attention (Simplified)

For NumPy, we focus on the **Causal Masked Attention**. The key difference is handling the 4D tensors (Batch, Head, Seq, Dim) using `np.transpose` and `np.matmul`.

Python

```
class NumpyAttention:
    def __init__(self, d_model, n_head):
        self.n_head = n_head
        self.head_dim = d_model // n_head
        # Weights (Simplified: assuming weights are already trained/provided)
        self.W_q = np.random.randn(d_model, d_model) / np.sqrt(d_model)
        self.W_k = np.random.randn(d_model, d_model) / np.sqrt(d_model)
        self.W_v = np.random.randn(d_model, d_model) / np.sqrt(d_model)

    def forward(self, x):
        B, T, C = x.shape
        # Linear projections
        Q = x @ self.W_q
        K = x @ self.W_k
        V = x @ self.W_v

        # Reshape for multi-head: (B, n_head, T, head_dim)
        Q = Q.reshape(B, T, self.n_head, self.head_dim).transpose(0, 2, 1, 3)
        K = K.reshape(B, T, self.n_head, self.head_dim).transpose(0, 2, 1, 3)
        V = V.reshape(B, T, self.n_head, self.head_dim).transpose(0, 2, 1, 3)

        # Scaled Dot-Product
        scores = (Q @ K.transpose(0, 1, 3, 2)) / np.sqrt(self.head_dim)
        
        # Causal Mask
        mask = np.tril(np.ones((T, T)))
        scores = np.where(mask == 0, -1e9, scores)
        
        # Softmax
        exp_scores = np.exp(scores - np.max(scores, axis=-1, keepdims=True))
        probs = exp_scores / np.sum(exp_scores, axis=-1, keepdims=True)
        
        # Context
        out = probs @ V
        # Re-assemble heads
        out = out.transpose(0, 2, 1, 3).reshape(B, T, C)
        return out
```

------

### 3. Tips for NumPy Implementation

- **Numerical Stability:** Notice `scores - np.max(scores)` in the Softmax. This prevents `np.exp()` from overflowing into `inf`.
- **The Mask:** In NumPy, we use `np.where` with a very large negative number (like `-1e9`) instead of `-inf` to avoid calculation errors during the exponential phase of softmax.
- **Broadcasting:** NumPy is extremely powerful with broadcasting, but it can also be silent about shape errors. Always verify your shapes after a `transpose` operation.

### Vibe Coding: The "Numpy-Check" Prompt

Since you are working without PyTorch's safety net, use this prompt to verify your math:

> "I've written a NumPy implementation of Masked Multi-Head Attention. Can you write a small script that takes a fixed input $X$, runs it through my NumPy version, and then runs the same $X$ through a PyTorch `nn.MultiheadAttention` with the *exact same weights*? I need to verify that the outputs are identical to at least 5 decimal places."

This "Cross-Framework Verification" is how you ensure your scratch-built engine is actually working.

---



## Implementation on GPU

Developing a NumPy-only implementation for the GPU is a bit of a paradox, because the standard `numpy` library is hardcoded to run on the CPU (using BLAS/LAPACK backends). However, as of 2026, there are three distinct ways to achieve "NumPy-style" coding that executes on CUDA without relying on heavy frameworks like PyTorch or TensorFlow.

------

### 1. The "Drop-In" Replacement: **CuPy**

CuPy is the industry standard for what you are looking for. It mirrors the NumPy API nearly 1:1 but handles the CUDA memory allocation and kernel execution under the hood.



**Implementation Tip:** You can write "Agnostic Code" that works on both CPU and GPU by detecting the library at runtime.



Python

```
import numpy as np
try:
    import cupy as cp
    xp = cp  # xp stands for 'any-package'
except ImportError:
    xp = np

def forward_pass(x):
    # This code works on GPU if x is a cupy array, or CPU if it's numpy
    # No changes to the logic are required!
    return xp.maximum(0, x) 

# To move data to GPU:
# x_gpu = cp.asarray(x_cpu)
```

------

### 2. The "From Metal" Approach: **Numba `@cuda.jit`**

If your goal is to understand how CUDA actually works (threads, blocks, and shared memory) without leaving Python, **Numba** is the way to go. It compiles your Python code into actual CUDA kernels at runtime.

**Key Difference:** Unlike NumPy, CUDA kernels don't `return` values. You must pass in an "out" array (the destination buffer) and calculate the unique thread index manually.



Python

```
from numba import cuda
import numpy as np

@cuda.jit
def fast_add_kernel(x, y, out):
    # Calculate unique thread index in the 1D grid
    idx = cuda.grid(1)
    
    # Check boundary to avoid memory errors
    if idx < x.size:
        out[idx] = x[idx] + y[idx]

# Usage:
n = 100000
x = np.ones(n)
y = np.ones(n)
out = np.zeros(n)

# Move to GPU memory
d_x = cuda.to_device(x)
d_y = cuda.to_device(y)
d_out = cuda.device_array_like(d_x)

# Launch kernel with [blocks, threads-per-block]
threads_per_block = 256
blocks_per_grid = (n + (threads_per_block - 1)) // threads_per_block
fast_add_kernel[blocks_per_grid, threads_per_block](d_x, d_y, d_out)

# Copy results back to CPU
result = d_out.copy_to_host()
```

------

### 3. The Modern Professional Way: **NVIDIA `cuda-cccl`**

Released/matured recently, the **CUDA Core Compute Libraries (CCCL)** for Python allow you to use high-performance primitives (like `reduce`, `scan`, and `transform`) directly on NumPy-like arrays. This is the "middle ground" between high-level CuPy and low-level Numba. It allows for **Explicit Kernel Fusion**, meaning you can combine multiple operations into a single GPU pass to save memory bandwidth.

------

### Summary Table: Which one should you use?

| **Approach** | **Level** | **Best For...**                                              |
| ------------ | --------- | ------------------------------------------------------------ |
| **CuPy**     | High      | Rapidly porting your existing `Decoder` logic to GPU.        |
| **Numba**    | Low       | Understanding thread-level parallelism and memory management. |
| **CCCL**     | Mid       | Performance-critical production code with custom logic.      |

------

### Vibe Coding Tip for GPU Work

GPU debugging is notoriously difficult because errors often just return `CUDA_ERROR_ILLEGAL_ADDRESS` without telling you where. Use this prompt style:

> "I am converting my NumPy Attention layer to a Numba CUDA kernel. Can you help me calculate the `grid` and `block` dimensions for a 3D tensor of shape `(Batch, Heads, Seq)`? Also, please add a bounds check to prevent the kernels from accessing memory outside the array."

** rewrite your `CustomAttention` forward pass using CuPy for a immediate 10-50x speedup**

