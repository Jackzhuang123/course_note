# Step 2 Multi-head Casual Attention Stack

Building a decoder-only Transformer block is the quintessential "rite of passage" in modern NLP. You are essentially building the engine that powers models like GPT.

Here is a clean, modular approach to building the **Decoder Block** (often called the Transformer Decoder Layer).

----

[TOC]



------



## 1. The Architecture Breakdown

A standard decoder-only block consists of two primary sub-layers:

1. **Masked Multi-Head Self-Attention:** Ensures the model only looks at previous tokens.
2. **Position-wise Feed-Forward Network (FFN):** Processes the representation independently at each position.
3. **Add & Norm:** Residual connections followed by Layer Normalization for stability.

<img src="D:\Users\zlg\bjtu\AI Framework\2026-spring\class 2\onclass\decoder_attention.png" alt="decoder_attention" style="zoom:50%;" />

------



## 2. Causal Self-Attention Forward Pass  Formulas

In a decoder, we use a **mask** to ensure a token only attends to previous tokens.

1. **Project Q, K, V:**

   $Q = hW_Q, \quad K = hW_K, \quad V = hW_V$

2. **Calculate Scaled Dot-Product Attention:**

   $$\text{Attention}(Q, K, V) = \text{softmax}\left(\frac{QK^T + M}{\sqrt{d_k}}\right)V$$

   - $M$ is the mask ($-\infty$ for future tokens, $0$ for past).
   - $d_k$ is the dimension of the keys.

### Step C: Feed-Forward Network (FFN)

Each position is processed independently through two linear layers with a non-linearity (typically ReLU or SwigLU).

$$\text{FFN}(x) = \sigma(xW_1 + b_1)W_2 + b_2$$

### Step D: Residual Connections & Layer Norm

Each sub-layer (Attention and FFN) is wrapped in a residual connection and normalized:

$$h_{next} = \text{LayerNorm}(h + \text{SubLayer}(h))$$

---



## 3, Visualize Attention Forward Pass flow with sample data

To visualize the forward pass with a sequence length ($L$) of **8**, a model dimension ($d_{model}$) of **8**, and **2** heads, we must track the tensor transformations carefully.

#### 1. The Setup

- **Batch ($B$):** 1
- **Sequence ($L$):** 8
- **Embedding ($d_{model}$):** 8
- **Heads ($H$):** 2
- **Head Dimension ($d_h$):** $8 / 2 = 4$

#### 2. The Data Flow Trace

| **Step**          | **Operation**          | **Tensor Shape (B,L,H,dh)** | **Notes**                                |
| ----------------- | ---------------------- | --------------------------- | ---------------------------------------- |
| **Input**         | Embedding              | $(1, 8, 8)$                 | The raw sequence of 8 tokens.            |
| **Project**       | Linear $W_Q, W_K, W_V$ | $(1, 8, 8)$                 | Each token remains 8D.                   |
| **Split/Reshape** | Multi-Head Reshape     | $(1, 8, 2, 4)$              | We split the 8D into 2 heads of 4D each. |
| **Transpose**     | Prepare for Attn       | $(1, 2, 8, 4)$              | Swapping axes for parallel head calc.    |

#### 3. The Attention Calculation

Now we compute the attention scores. We take our Query $(1, 2, 8, 4)$ and Key $(1, 2, 8, 4)$ matrices:

1. **Dot Product ($QK^T$):** We multiply $Q$ by the transpose of $K$ (swapping the last two dimensions: $4 \times 8$).

   $$(1, 2, 8, 4) \times (1, 2, 4, 8) = (1, 2, 8, 8)$$

   - **Result:** Each head now has an $8 \times 8$ matrix representing the attention score between all 8 positions.

2. **Causal Mask:** We apply a mask to the $8 \times 8$ matrix where all values above the diagonal are set to $-\infty$. This ensures token 5 cannot "see" tokens 6, 7, or 8.

3. **Softmax:** We compute the softmax row-wise. The resulting $8 \times 8$ matrix contains the weights.

4. **Value Multiplication:** We multiply the weights $(1, 2, 8, 8)$ by the Values $(1, 2, 8, 4)$:

   $$(1, 2, 8, 8) \times (1, 2, 8, 4) = (1, 2, 8, 4)$$

   - Each head now has an $8 \times 4$ output.

#### 4. Final Aggregation

- **Concat:** We transpose and reshape the $(1, 2, 8, 4)$ back into $(1, 8, 8)$.
- **Feed-Forward:** The resulting $(1, 8, 8)$ tensor passes through the FFN, maintaining the $(1, 8, 8)$ shape, before heading to the next layer or final output projection.

------

#### Vibe Prompt for Implementation

If you want to verify these dimensions in code, use this prompt to generate a test script:

> "Write a PyTorch script for a Transformer block where `d_model=8`, `num_heads=2`, and `seq_len=8`. Create a dummy input tensor `x = torch.randn(1, 8, 8)`. Inside the `forward` pass, print the `.shape` of the tensors before and after the `reshape` to `(B, L, H, d_h)`, after the `transpose` to `(B, H, L, d_h)`, and after the final `matmul` to prove the output dimensions are correct."

---

Here is a PyTorch implementation follows the above dimension flow we discussed: **Batch (B=1)**, **Sequence (L=8)**, **Model Dim (D=8)**, and **Heads (H=2)**.

Python

```
import torch
import torch.nn as nn
import torch.nn.functional as F

class SimpleAttentionHead(nn.Module):
    def __init__(self, d_model, num_heads):
        super().__init__()
        self.d_model = d_model
        self.num_heads = num_heads
        self.d_h = d_model // num_heads
        
        self.W_q = nn.Linear(d_model, d_model)
        self.W_k = nn.Linear(d_model, d_model)
        self.W_v = nn.Linear(d_model, d_model)
        self.out = nn.Linear(d_model, d_model)

    def forward(self, x):
        B, L, D = x.shape
        
        # 1. Project and Reshape: (B, L, D) -> (B, L, H, d_h)
        q = self.W_q(x).view(B, L, self.num_heads, self.d_h)
        k = self.W_k(x).view(B, L, self.num_heads, self.d_h)
        v = self.W_v(x).view(B, L, self.num_heads, self.d_h)
        
        # 2. Transpose for MatMul: (B, H, L, d_h)
        q = q.transpose(1, 2)
        k = k.transpose(1, 2)
        v = v.transpose(1, 2)
        print(f"Post-transpose shape: {q.shape}")
        
        # 3. Attention Scores: (B, H, L, d_h) @ (B, H, d_h, L) -> (B, H, L, L)
        scores = torch.matmul(q, k.transpose(-2, -1)) / (self.d_h**0.5)
        
        # 4. Causal Masking
        mask = torch.tril(torch.ones(L, L)).view(1, 1, L, L)
        scores = scores.masked_fill(mask == 0, float('-inf'))
        
        attn = F.softmax(scores, dim=-1)
        
        # 5. Weighted Sum: (B, H, L, L) @ (B, H, L, d_h) -> (B, H, L, d_h)
        out = torch.matmul(attn, v)
        
        # 6. Concatenate Heads: (B, L, D)
        out = out.transpose(1, 2).contiguous().view(B, L, D)
        return self.out(out)

# Verification
x = torch.randn(1, 8, 8)
model = SimpleAttentionHead(d_model=8, num_heads=2)
output = model(x)
print(f"Final output shape: {output.shape}")
```

#### Why this code works:

- **`.transpose(1, 2)`:** This is the magic step. It moves the `Heads` dimension to the second position so that PyTorch's `matmul` treats them as a batch dimension, allowing both heads to compute in parallel.
- **`.contiguous()`:** After transposing, the memory layout in the tensor is no longer linear. We call `.contiguous()` to reorder the data in memory so `.view()` (which reshapes the tensor) can successfully merge the heads back into the original `d_model` size.

---



## 4, Layer Normalization

To implement **Layer Normalization (LN)** correctly, it is essential to understand that it operates on the last dimension of the tensor, independently for each token. Given our sequence length $L$ and model dimension $D$, LN transforms an input vector $x \in \mathbb{R}^D$ into a normalized output $y \in \mathbb{R}^D$.

### 1. The Core Formulas

For an input vector $x$ of dimension $D$, the normalization is defined by these steps:

**Step A: Calculate Mean ($\mu$)**

$$\mu = \frac{1}{D} \sum_{i=1}^{D} x_i$$

**Step B: Calculate Variance ($\sigma^2$)**

$$\sigma^2 = \frac{1}{D} \sum_{i=1}^{D} (x_i - \mu)^2$$

**Step C: Normalize**

$$\hat{x}_i = \frac{x_i - \mu}{\sqrt{\sigma^2 + \epsilon}}$$

*(Where $\epsilon$ is a small constant like $1e-5$ to prevent division by zero).*

**Step D: Scale and Shift (The Learnable Parameters)**

$$y_i = \gamma_i \hat{x}_i + \beta_i$$

Where $\gamma$ (gain) and $\beta$ (bias) are learnable parameters of dimension $D$.



------

### 2. Implementation Trace

If you are building this from scratch, you must ensure your normalization is restricted to the feature dimension ($D$).

Python

```
import torch

def manual_layer_norm(x, gamma, beta, eps=1e-5):
    # x shape: (Batch, Seq_Len, D)
    mean = x.mean(dim=-1, keepdim=True)
    var = x.var(dim=-1, keepdim=True, unbiased=False)
    
    # Normalize
    x_hat = (x - mean) / torch.sqrt(var + eps)
    
    # Scale and Shift
    return gamma * x_hat + beta
```

### 3. Key Observations for your Architecture

- **Dimension Awareness:** Since your $D=8$, both $\gamma$ and $\beta$ are vectors of size **8**.
- **Independence:** Because the statistics ($\mu, \sigma^2$) are calculated per token, the normalization does not "leak" information from one token to another in the sequence. This is why it is used in both decoders and encoders.
- **Backward Pass Impact:** During backpropagation, the gradients $\frac{\partial L}{\partial \mu}$ and $\frac{\partial L}{\partial \sigma^2}$ must be calculated. This is why manual implementation is tricky; the derivative of the variance depends on the mean, which depends on the input itself.

----

### 4. Layer Normalization flow with data sample

To understand **Layer Normalization** in this context, remember that it operates **independently per token** across the feature dimension ($d_{model} = 8$).

Given our shape $(B, L, D) = (1, 8, 8)$:

1. **For each token** (out of 8), we calculate the mean and variance of its 8 features.
2. **Normalization:** We subtract the mean and divide by the standard deviation.
3. **Learnable Parameters:** We multiply by a gain ($\gamma$) and add a bias ($\beta$), both of size $d_{model} = 8$.

### Numerical Trace (One Token Example)

Let's look at **Token 1**, which is an 8D vector:

$x_1 = [0.1, 0.5, -0.2, 0.8, 0.3, -0.1, 0.0, 0.2]$

1. **Mean ($\mu$):**

   $\mu = \frac{0.1 + 0.5 - 0.2 + 0.8 + 0.3 - 0.1 + 0.0 + 0.2}{8} = \frac{1.6}{8} = 0.2$

2. **Variance ($\sigma^2$):**

   Subtract 0.2 from each element, square it, sum, and divide by 8.

   $\sigma^2 \approx 0.10$

3. **Normalize:**

   $\hat{x} = \frac{x_1 - 0.2}{\sqrt{0.1 + \epsilon}}$

4. **Scale and Shift:**

   $y = \gamma \odot \hat{x} + \beta$

### The Code Implementation

This ensures the normalization happens *only* across the last dimension ($D=8$), not across the sequence length ($L=8$).

Python

```
import torch
import torch.nn as nn

# LayerNorm dimensions: normalized_shape is the dimension over which to normalize
ln = nn.LayerNorm(normalized_shape=8)

# Dummy sequence: (1, 8, 8)
x = torch.randn(1, 8, 8)

# LayerNorm output is (1, 8, 8)
y = ln(x)

print(f"Input mean across features: {x.mean(dim=-1)}")
print(f"Output mean across features: {y.mean(dim=-1)}") 
# Should be near 0
```

### Why this is critical for the backward pass

When you backpropagate, the gradient flows through the normalization. Because $\mu$ and $\sigma^2$ are functions of the inputs, the derivative of LayerNorm is mathematically intense. It involves the Jacobian of the normalization function, which ensures that the weights ($\gamma, \beta$) and the input features are updated consistently. If you implement this from scratch, you'll see why `torch.nn.LayerNorm` is much faster than doing it manually—it optimizes the parallel calculation of these statistics across the batch and sequence.

----



## 5. Position-wise Feed-Forward Network (FFN)

![ffn](D:\Users\zlg\bjtu\AI Framework\2026-spring\class 2\onclass\ffn.png)

In a Transformer, the **Position-wise Feed-Forward Network (FFN)** acts as the "processing engine." While Self-Attention mixes information *between* tokens (spatial/temporal dependency), the FFN processes each token *independently* to refine its representation.

------

### 1. Forward Formulas

The FFN consists of two linear transformations with a non-linearity in between, usually implemented as a Gated Linear Unit (GLU) or standard ReLU.

For an input $x \in \mathbb{R}^{d_{model}}$:

1. **Expansion:** $h = \sigma(x W_1 + b_1)$
2. **Projection:** $y = h W_2 + b_2$

In modern models (like Llama), this is often replaced by a SwiGLU variant:

$$FFN(x) = (Swish(x W_1) \otimes (x W_3)) W_2$$

*(Where $\otimes$ is element-wise multiplication).*

------

### 2. Why FFN in the Attention Stack?

- **Key-Value Memory:** Research suggests that FFNs act as "key-value memories." The first layer $W_1$ acts as a pattern detector, and the second layer $W_2$ retrieves or constructs the output features based on those patterns.
- **Non-Linearity:** Self-Attention is a linear operation (a weighted average). The FFN introduces the **non-linearity** ($ReLU/Swish$) necessary to approximate complex functions, allowing the model to "reason" about the data it just collected during the attention phase.

------

### 3. How to Decide FFN Dimension?

- **The 4x Rule:** The original "Attention is All You Need" paper set the hidden dimension to $4 \times d_{model}$.
- **The "Vibe" Adjustment:** In smaller/modern models, this is often compressed to $8/3 \times d_{model}$ to accommodate SwiGLU or other gating mechanisms, balancing compute efficiency with model capacity.

------

### 4. Visual Flow & Dimensions

Assuming your setup: $B=1, L=8, d_{model}=8$, and $d_{ff}=32$ (the 4x rule).

| **Operation**  | **Input Shape** | **Transformation** | **Output Shape** |
| -------------- | --------------- | ------------------ | ---------------- |
| **Linear 1**   | $(1, 8, 8)$     | Weights $(8, 32)$  | $(1, 8, 32)$     |
| **Activation** | $(1, 8, 32)$    | ReLU/Swish         | $(1, 8, 32)$     |
| **Linear 2**   | $(1, 8, 32)$    | Weights $(32, 8)$  | $(1, 8, 8)$      |

------

### 5. Implementation Code

Python

```
import torch
import torch.nn as nn

class PositionWiseFFN(nn.Module):
    def __init__(self, d_model, d_ff):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(d_model, d_ff),
            nn.GELU(), # Modern non-linearity
            nn.Linear(d_ff, d_model)
        )
        
    def forward(self, x):
        # x: (Batch, Seq, d_model)
        return self.net(x)

# Verification with your dimensions
d_model = 8
d_ff = 32
x = torch.randn(1, 8, 8)
ffn = PositionWiseFFN(d_model, d_ff)
output = ffn(x)
print(f"Output shape: {output.shape}") # Should be (1, 8, 8)
```

### Vibe Tips for Implementation

- **Initialization:** FFN layers are sensitive. Always use `nn.init.kaiming_uniform_` or similar to prevent signal collapse in deep stacks.
- **Layer Norm:** Always place the LayerNorm *before* (Pre-LN) or *after* (Post-LN) the FFN and Attention sub-blocks to prevent gradient explosion.
- **Debugging:** If you suspect your FFN is causing issues, print the `std` of the output. If it stays close to 1, your weights are likely initialized well.

---

### 6. Activation Function: ReLU, GLU, SwiGLU

In the Transformer Feed-Forward Network (FFN), the activation function isn't just a simple switch; it’s a mechanism to "gate" information. Think of it as a filter that decides which features identified by the first layer are important enough to pass to the next.

------

#### 1. ReLU (Rectified Linear Unit)

The classic approach. It simply zeroes out negative values.

- **Formula:** $ReLU(x) = \max(0, x)$

- **The Vibe:** Simple, efficient, but prone to "dying neurons" if the weights push values into the negative region too often.

- **Implementation:**

  Python

  ```
  x = torch.relu(x)
  ```

------

#### 2. GLU (Gated Linear Unit)

GLU introduces a "gate" that controls the flow of information. It splits the input into two paths: one that processes data and one that acts as a signal (a gate).

- **Formula:** $GLU(x, W, V, b, c) = \sigma(xW + b) \otimes (xV + c)$
  - $\sigma$ is the sigmoid function.
  - $\otimes$ is the element-wise (Hadamard) product.
- **How it works:** $xW + b$ is compressed by the sigmoid, which outputs values between 0 and 1. This acts as a percentage of how much information from the second branch $(xV + c)$ should be passed through.

------

#### 3. SwiGLU

This is the "gold standard" in modern LLMs like Llama. It replaces the sigmoid gate with the **Swish** activation function. Swish is smoother than ReLU and allows small negative values, which helps gradient flow.

- **Formula:** $SwiGLU(x, W, V) = Swish(xW) \otimes (xV)$
  - $Swish(x) = x \cdot \sigma(\beta x)$
- **The Vibe:** It captures the benefits of gating (from GLU) and the superior non-linear properties of Swish.

------

#### 4. Implementation Comparison

When implementing these in an FFN block, the key difference is that **GLU/SwiGLU layers require two weight matrices ($W$ and $V$)** for the expansion phase instead of one.

Python

```
import torch
import torch.nn as nn
import torch.nn.functional as F

class SwiGLU(nn.Module):
    def __init__(self, d_model, d_ff):
        super().__init__()
        # W1 and W3 correspond to the two paths of the gate
        self.w1 = nn.Linear(d_model, d_ff)
        self.w3 = nn.Linear(d_model, d_ff)
        self.w2 = nn.Linear(d_ff, d_model) # Final projection

    def forward(self, x):
        # SwiGLU: (Swish(xW) * xV)W2
        return self.w2(F.silu(self.w1(x)) * self.w3(x))
```

------

#### 5. Summary Table for Implementation

| **Function** | **Complexity** | **Gating?** | **Best Use Case**         |
| ------------ | -------------- | ----------- | ------------------------- |
| **ReLU**     | Low            | No          | Baseline, light models    |
| **GLU**      | Medium         | Yes         | Older gated architectures |
| **SwiGLU**   | High           | Yes         | Modern SOTA (Llama, etc.) |

##### Why use SwiGLU over ReLU?

1. **Differentiability:** Because ReLU has a sharp corner at 0, its derivative is discontinuous, which can cause erratic gradient updates. Swish/SwiGLU is smooth everywhere.
2. **Information Retention:** ReLU deletes information (anything $<0$). Gated units like SwiGLU can "scale" or "dampen" information rather than deleting it, allowing the model to recover if it makes an incorrect initial decision.

---



#### 6. SwiGLU forward  and back pass flow

To understand SwiGLU, imagine it as a "smart gate." Instead of just passing data through a non-linearity, we split the information into two paths: one to act as a **filter/gate**, and one to be the **content**.

##### 1. The SwiGLU Forward Formula

For input $x \in \mathbb{R}^{d_{model}}$, we define three projection matrices: $W, V \in \mathbb{R}^{d_{model} \times d_{ff}}$.

1. **Split Path:** * Gate branch: $g = \text{Swish}(x W)$
   - Value branch: $v = x V$
2. **Gating:** $z = g \otimes v$
3. **Final Projection:** $y = z W_2$ (where $W_2 \in \mathbb{R}^{d_{ff} \times d_{model}}$)

------

##### 2. Numerical Data Trace

- **Dimensions:** $d_{model} = 2, d_{ff} = 2$ (miniature for clarity).
- **Input $x$:** $[0.5, -0.5]$

**Step A: Projection (Weights)**

Let $W = \begin{pmatrix} 1 & 0 \\ 0 & 1 \end{pmatrix}, V = \begin{pmatrix} 0.5 & 0.5 \\ -0.5 & 0.5 \end{pmatrix}$

- $xW = [0.5, -0.5]$
- $Swish(xW) = xW \cdot \sigma(xW) \approx [0.5 \cdot 0.62, -0.5 \cdot 0.38] = [0.31, -0.19]$
- $xV = [0.5, 0.0]$

**Step B: Gating ($\otimes$)**

- $z = [0.31, -0.19] \otimes [0.5, 0.0] = [0.155, 0.0]$

------

##### 3. The Backward Pass (Gradients)

This is where SwiGLU shines because the gate makes the function "smooth." To update the weights, we use the chain rule. If $L$ is the loss, for the gate branch $g = \text{Swish}(xW)$:

- **Gradient of Swish:** $\text{Swish}'(x) = \text{Swish}(x) + \sigma(x)(1 - \text{Swish}(x))$
- **Gradient w.r.t $W$:** $\frac{\partial L}{\partial W} = x^T (\frac{\partial L}{\partial z} \otimes v \otimes \text{Swish}'(xW))$
- **Gradient w.r.t $V$:** $\frac{\partial L}{\partial V} = x^T (\frac{\partial L}{\partial z} \otimes g)$

------

##### 4. Implementation Code

Python

```
import torch
import torch.nn as nn
import torch.nn.functional as F

class SwiGLU(nn.Module):
    def __init__(self, d_model, d_ff):
        super().__init__()
        # W and V matrices
        self.w = nn.Linear(d_model, d_ff)
        self.v = nn.Linear(d_model, d_ff)
        self.w2 = nn.Linear(d_ff, d_model)

    def forward(self, x):
        # Swish(xW) * (xV)
        return self.w2(F.silu(self.w(x)) * self.v(x))

# Verification
d_model, d_ff = 8, 32
x = torch.randn(1, 4, d_model) # Sequence of 4
layer = SwiGLU(d_model, d_ff)
out = layer(x)
print(f"Input shape: {x.shape}, Output shape: {out.shape}")
```

##### Why the backward pass works better

In standard FFNs, ReLU causes gradients to vanish if the input is negative. In SwiGLU, because the gating branch $(xV)$ can be positive or negative, and the Swish gate is differentiable and non-zero even for negative inputs, the network maintains a "gradient highway." This is why deep LLMs using SwiGLU (like Llama) are much easier to train to convergence than old ReLU-based transformers.

