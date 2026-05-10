# Implementing a Decoder-Only Transformer from Scratch: A Layer-by-Layer Guide 



[TOC]

In this article, we'll build a decoder‑only transformer (like GPT) entirely from scratch using PyTorch. Each core component—Layer Normalization, Causal Masked Attention, and SwiGLU FFN—is implemented as a custom `torch.autograd.Function`, meaning we manually define the forward pass and the backward pass (the derivatives). This gives you complete control and deep insight into how gradients flow through the network.

We'll go layer by layer, presenting:

1. **Forward formulas** and the required derivatives.
2. **Implementation key points** – the essential details to get right.
3. **Verifying tips & vibe coding prompts** – how to test correctness and intuitive ways to think about the layer.
4. The complete PyTorch code for that component.

Finally, we'll assemble everything into a full `DecoderOnlyTransformer` class with training and inference methods.

---

## 1. Layer Normalization

Layer normalisation normalises the input across the feature dimension, then applies a learnable scale and shift.

### Forward Formulas

Given an input tensor $ x \in \mathbb{R}^{... \times d} $ (any number of leading dimensions, last dimension = $ d $), we compute:

$$
\mu = \frac{1}{d}\sum_{j=1}^{d} x_j \quad\text{(mean)},\qquad
\sigma^2 = \frac{1}{d}\sum_{j=1}^{d} (x_j - \mu)^2 \quad\text{(variance)}.
$$

Then normalise:

$$
\hat{x} = \frac{x - \mu}{\sqrt{\sigma^2 + \epsilon}}.
$$

Finally, apply learnable parameters $ \gamma $ (weight) and $ \beta $ (bias):

$$
y = \gamma \odot \hat{x} + \beta.
$$

All operations are element‑wise with broadcasting.

### Derivatives for Backward

We need $ \frac{\partial L}{\partial x} $, $ \frac{\partial L}{\partial \gamma} $, $ \frac{\partial L}{\partial \beta} $.  
Let $ N = d $ (the feature dimension) and $ \sigma = \sqrt{\sigma^2 + \epsilon} $.

Define the vector $ \hat{x} $. The gradient from the top layer is $ \frac{\partial L}{\partial y} $ (denoted `grad_output`).

First,
$$
\frac{\partial L}{\partial \gamma} = \sum \left( \frac{\partial L}{\partial y} \odot \hat{x} \right),\qquad
\frac{\partial L}{\partial \beta} = \sum \frac{\partial L}{\partial y},
$$
where the sum is over all dimensions except the feature dimension (i.e., batch and sequence).

For $ \frac{\partial L}{\partial x} $, we apply the chain rule through the normalisation:

$$
\frac{\partial L}{\partial \hat{x}} = \frac{\partial L}{\partial y} \odot \gamma.
$$

Now we need the derivatives of $ \hat{x} $ with respect to $ x $. Using the definitions of $ \mu $ and $ \sigma $:

$$
\frac{\partial \hat{x}_i}{\partial x_j} = \frac{1}{\sigma}\left( \delta_{ij} - \frac{1}{N} - \frac{(x_i - \mu)(x_j - \mu)}{N \sigma^2} \right),
$$
where $ \delta_{ij} $ is 1 if $ i=j $ else 0. In practice, we avoid this explicit Jacobian and use the following vectorised form:

$$
\frac{\partial L}{\partial x} = \frac{1}{\sigma} \left( \frac{\partial L}{\partial \hat{x}} - \frac{1}{N} \mathbf{1}\cdot \text{sum}\!\left(\frac{\partial L}{\partial \hat{x}}\right) - \frac{1}{N} \hat{x} \cdot \text{sum}\!\left( \frac{\partial L}{\partial \hat{x}} \odot \hat{x} \right) \right).
$$

A more numerically stable and simpler way is to compute intermediate terms:

- $ d\hat{x} = \frac{\partial L}{\partial \hat{x}} $
- $ d\sigma = \sum \left( d\hat{x} \odot (x-\mu) \right) \cdot \left( -\frac{1}{2} \sigma^{-3} \right) $
- $ d\mu = -\sum d\hat{x} \cdot \frac{1}{\sigma} + d\sigma \cdot \frac{-2}{N} \sum (x-\mu) $
- Then $ dx = \frac{d\hat{x}}{\sigma} + d\sigma \cdot \frac{2(x-\mu)}{N} + \frac{d\mu}{N} $

This is exactly what we implemented in the custom autograd function.

### Implementation Key Points

- **Mean and variance**: Use `keepdim=True` to preserve the dimension for broadcasting. For variance, set `unbiased=False` because we want the population variance (divide by N, not N-1).
- **Epsilon**: Add a small epsilon before sqrt to avoid division by zero. Save it in `ctx` for backward (though not strictly needed).
- **Saved tensors**: Save `x`, `mean`, `var`, `weight` for backward. The bias is not needed.
- **Gradient sums**: When computing `grad_weight` and `grad_bias`, sum over all dimensions except the last (feature). Use `dim=tuple(range(grad_output.dim() - 1))` to handle any number of leading dimensions.
- **Numerical stability**: In backward, compute `sigma = torch.sqrt(var + eps)` again (do not reuse the forward's sigma because it might not have been saved). This ensures consistency.

### Verifying Tips & Vibe Coding Prompts

- **Numerical check**: Use `torch.autograd.gradcheck` with random inputs to verify your backward pass matches PyTorch’s finite difference approximation. Set `eps=1e-3` and `atol=1e-4`.
- **Vibe coding prompt**: “Think of layer norm as re‑centering and re‑scaling each feature vector independently, then applying a learned per‑feature scale and shift. The backward pass must account for the fact that mean and variance depend on all features, so gradients flow through these statistics.”
- **Test with simple case**: Create a small tensor (e.g., shape (2,3)) and compare your output and gradients against `nn.LayerNorm`. Use `torch.allclose` with a generous tolerance.

### Code

```python
import torch
import torch.nn as nn
import math

class LayerNormFunction(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, weight, bias, eps=1e-5):
        mean = x.mean(dim=-1, keepdim=True)
        var = x.var(dim=-1, keepdim=True, unbiased=False)
        x_hat = (x - mean) / torch.sqrt(var + eps)
        y = weight * x_hat + bias
        ctx.save_for_backward(x, mean, var, weight)
        ctx.eps = eps
        return y

    @staticmethod
    def backward(ctx, grad_output):
        x, mean, var, weight = ctx.saved_tensors
        eps = ctx.eps
        N = x.shape[-1]
        sigma = torch.sqrt(var + eps)

        grad_x_hat = grad_output * weight

        grad_var = (grad_x_hat * (x - mean) * -0.5 * (var + eps) ** -1.5).sum(dim=-1, keepdim=True)
        grad_mean = (grad_x_hat * -1.0 / sigma).sum(dim=-1, keepdim=True) + \
                    grad_var * (-2.0 * (x - mean)).mean(dim=-1, keepdim=True)

        grad_x = grad_x_hat / sigma + grad_var * 2.0 * (x - mean) / N + grad_mean / N

        grad_weight = (grad_output * (x - mean) / sigma).sum(dim=tuple(range(grad_output.dim() - 1)))
        grad_bias = grad_output.sum(dim=tuple(range(grad_output.dim() - 1)))

        return grad_x, grad_weight, grad_bias, None


class LayerNorm(nn.Module):
    def __init__(self, d_model, eps=1e-5):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(d_model))
        self.bias = nn.Parameter(torch.zeros(d_model))
        self.eps = eps

    def forward(self, x):
        return LayerNormFunction.apply(x, self.weight, self.bias, self.eps)
```

---

## 2. Causal Masked Attention

We implement scaled dot‑product attention with a causal mask (no looking ahead). The forward pass takes **Q**, **K**, **V** (already projected) and returns the attended output.

### Forward Formulas

Let $ Q, K, V \in \mathbb{R}^{B \times T \times d_k} $.  
Compute scores:

$$
S = \frac{Q K^\top}{\sqrt{d_k}} \quad \in \mathbb{R}^{B \times T \times T}.
$$

Apply causal mask: set $ S_{ij} = -\infty $ for $ j > i $ (so that softmax gives zero attention to future positions).  
Then softmax row‑wise:

$$
A = \text{softmax}(S) \quad\text{(applied along last dimension)}.
$$

Finally:

$$
O = A V \quad \in \mathbb{R}^{B \times T \times d_v}.
$$

### Derivatives for Backward

We need $ \frac{\partial L}{\partial Q}, \frac{\partial L}{\partial K}, \frac{\partial L}{\partial V} $.

Let $ dO $ be the gradient w.r.t. output (from top). Then:

$$
\frac{\partial L}{\partial V} = A^\top dO.
$$

For $ \frac{\partial L}{\partial A} $:

$$
\frac{\partial L}{\partial A} = dO \, V^\top.
$$

Now backprop through softmax. Let $ S $ be the pre‑softmax scores (with mask). The softmax mapping is $ A = \text{softmax}(S) $. The gradient w.r.t. $ S $ is:

$$
\frac{\partial L}{\partial S} = A \odot \left( \frac{\partial L}{\partial A} - \mathbf{1} \cdot \text{sum}\!\left( \frac{\partial L}{\partial A} \odot A, \text{dim}=-1, \text{keepdim} \right) \right).
$$

Then backprop through the scaling and matmul:

$$
\frac{\partial L}{\partial Q} = \left( \frac{\partial L}{\partial S} \cdot \frac{1}{\sqrt{d_k}} \right) K, \qquad
\frac{\partial L}{\partial K} = \left( \frac{\partial L}{\partial S}^\top \cdot \frac{1}{\sqrt{d_k}} \right) Q.
$$

(All matrix multiplications are batched.)

### Implementation Key Points

- **Mask creation**: Use `torch.triu(..., diagonal=1)` to generate an upper‑triangular matrix of `-inf`. Ensure the mask is on the same device as Q.
- **Scale factor**: Compute `scale = 1.0 / math.sqrt(d_k)` and pass it to the function (or compute inside). Save it for backward.
- **Saved tensors**: Save `Q`, `K`, `V`, `attn` (the softmax output) for backward. Do not save `scores` because it can be recomputed from Q,K if needed, but we don't need it.
- **Backward formulas**: Be careful with transposes. The dimensions must match exactly. Use `keepdim=True` in sums for softmax gradient.
- **Mask gradient**: The mask is not part of the computation graph; it has no gradient. So we ignore it in backward.

### Verifying Tips & Vibe Coding Prompts

- **Numerical check**: `gradcheck` works even with the mask, but you must ensure that the mask is not applied in a way that introduces non‑differentiable points. Since `-inf` leads to zero after softmax, the gradient through those positions is zero—this is fine.
- **Vibe coding prompt**: “Attention is like a fuzzy dictionary lookup: Q asks a question, K are the keys, V are the values. The causal mask ensures the model can’t peek into the future—like writing a story one word at a time, only using previous words.”
- **Test with small dimensions**: Run a forward pass with random Q,K,V and compare with a manual implementation (using `F.scaled_dot_product_attention` with a mask) to verify outputs. Then compare gradients using `torch.autograd.gradcheck`.

### Code

```python
class CausalAttentionFunction(torch.autograd.Function):
    @staticmethod
    def forward(ctx, Q, K, V, scale=None):
        if scale is None:
            scale = 1.0 / math.sqrt(Q.size(-1))
        scores = torch.matmul(Q, K.transpose(-2, -1)) * scale
        seq_len = Q.size(1)
        mask = torch.triu(torch.ones(seq_len, seq_len, device=Q.device) * float('-inf'), diagonal=1)
        scores = scores + mask
        attn = torch.softmax(scores, dim=-1)
        output = torch.matmul(attn, V)
        ctx.save_for_backward(Q, K, V, attn)
        ctx.scale = scale
        return output

    @staticmethod
    def backward(ctx, grad_output):
        Q, K, V, attn = ctx.saved_tensors
        scale = ctx.scale

        grad_V = torch.matmul(attn.transpose(-2, -1), grad_output)
        grad_attn = torch.matmul(grad_output, V.transpose(-2, -1))

        # Backprop through softmax
        grad_scores = attn * (grad_attn - (grad_attn * attn).sum(dim=-1, keepdim=True))

        grad_Q = torch.matmul(grad_scores * scale, K)
        grad_K = torch.matmul(grad_scores.transpose(-2, -1) * scale, Q)

        return grad_Q, grad_K, grad_V, None


class CausalAttention(nn.Module):
    def __init__(self, d_model, d_k, d_v=None):
        super().__init__()
        if d_v is None:
            d_v = d_k
        self.d_k = d_k
        self.d_v = d_v
        self.W_Q = nn.Linear(d_model, d_k, bias=False)
        self.W_K = nn.Linear(d_model, d_k, bias=False)
        self.W_V = nn.Linear(d_model, d_v, bias=False)

    def forward(self, x):
        Q = self.W_Q(x)
        K = self.W_K(x)
        V = self.W_V(x)
        return CausalAttentionFunction.apply(Q, K, V)
```

---

## 3. SwiGLU Feed‑Forward Network

SwiGLU (from the PaLM paper) is a gated linear unit with Swish activation. It consists of two linear layers with a split and gating.

### Forward Formulas

Input $ x \in \mathbb{R}^{... \times d_{\text{model}}} $.

First linear (expand to $ 2 \times d_{\text{ff}} $):

$$
h = x W_1^\top + b_1, \quad W_1 \in \mathbb{R}^{2d_{\text{ff}} \times d_{\text{model}}},\ b_1 \in \mathbb{R}^{2d_{\text{ff}}}.
$$

Split $ h $ into two halves along the last dimension:

$$
\text{gate}, \text{value} = \text{chunk}(h, 2, \text{dim}=-1) \quad \text{each of size } d_{\text{ff}}.
$$

Apply SiLU (Swish) to the value: $ \text{value} \cdot \sigma(\text{value}) $, where $ \sigma $ is the sigmoid.

Then gate:

$$
\text{gated} = \text{gate} \odot \text{silu\_value}.
$$

Finally, project back to model dimension:

$$
y = \text{gated} \, W_2^\top + b_2, \quad W_2 \in \mathbb{R}^{d_{\text{model}} \times d_{\text{ff}}},\ b_2 \in \mathbb{R}^{d_{\text{model}}}.
$$

### Derivatives for Backward

We need gradients w.r.t. $ x, W_1, b_1, W_2, b_2 $.

Let $ dL/dy $ (grad_output) be given.

**Second linear:**

$$
\frac{\partial L}{\partial \text{gated}} = dL/dy \cdot W_2, \quad
\frac{\partial L}{\partial W_2} = (dL/dy)^\top \cdot \text{gated}, \quad
\frac{\partial L}{\partial b_2} = \sum dL/dy.
$$

(All sums over batch/sequence dimensions, and transposes accordingly.)

**Gating operation:** $ \text{gated} = \text{gate} \odot \text{silu\_value} $.

$$
\frac{\partial L}{\partial \text{gate}} = \frac{\partial L}{\partial \text{gated}} \odot \text{silu\_value}, \quad
\frac{\partial L}{\partial \text{silu\_value}} = \frac{\partial L}{\partial \text{gated}} \odot \text{gate}.
$$

Now backprop through SiLU. Let $ v = \text{value} $, $ s = \sigma(v) $, then $ \text{silu\_value} = v \cdot s $.  
Derivative:

$$
\frac{d}{dv}(v \cdot s) = s + v \cdot s \cdot (1 - s).
$$

Thus:

$$
\frac{\partial L}{\partial \text{value}} = \frac{\partial L}{\partial \text{silu\_value}} \odot \left( s + v \cdot s \cdot (1 - s) \right).
$$

Now combine `grad_gate` and `grad_value` into a single gradient for the hidden vector:

$$
\frac{\partial L}{\partial h} = \text{concat}(\frac{\partial L}{\partial \text{gate}}, \frac{\partial L}{\partial \text{value}}) \quad \text{along last dimension}.
$$

**First linear:** $ h = x W_1^\top + b_1 $.

$$
\frac{\partial L}{\partial x} = \frac{\partial L}{\partial h} \cdot W_1, \quad
\frac{\partial L}{\partial W_1} = (\frac{\partial L}{\partial h})^\top \cdot x, \quad
\frac{\partial L}{\partial b_1} = \sum \frac{\partial L}{\partial h}.
$$

### Implementation Key Points

- **Parameter shapes**: `w1` is `(2*d_ff, d_model)`, `w2` is `(d_model, d_ff)`. This is the transpose of the usual linear layer convention, but we handle it by using `.T` in the matmul. Make sure the dimensions align.
- **Splitting**: `torch.chunk(h, 2, dim=-1)` splits evenly along the last dimension. Ensure `h.size(-1)` is even.
- **SiLU**: `value * torch.sigmoid(value)` is numerically stable. Do not use `F.silu` because we need the exact derivative in backward.
- **Saved tensors**: Save `x`, `w1`, `w2`, `gate`, `value`, `silu_value`, `gated`. All are needed for backward.
- **Gradient sums**: When computing `grad_w2` and `grad_w1`, sum over batch and sequence dimensions using `.sum(dim=0)`. This assumes the first dimensions are batch and sequence; for more general shapes, use `dim=tuple(range(grad_output.dim() - 2))` but here we keep it simple.

### Verifying Tips & Vibe Coding Prompts

- **Numerical check**: `gradcheck` is essential here because the chain is long. Test with small dimensions (e.g., d_model=4, d_ff=2) and multiple random inputs.
- **Vibe coding prompt**: “SwiGLU is like a smart gate: the gate decides how much of the transformed value to let through. It’s more expressive than a simple ReLU because the gate is learned and depends on the input.”
- **Compare with standard FFN**: You can verify by setting up a simple test where you compare your SwiGLU against a manual implementation using `F.linear` and `F.silu` and check gradients with `torch.autograd.gradcheck`.

### Code

```python
class SwiGLUFunction(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, w1, b1, w2, b2):
        hidden = torch.matmul(x, w1.T) + b1
        d_ff = w2.size(1)          # w2 shape [d_model, d_ff] => d_ff
        gate, value = hidden.chunk(2, dim=-1)
        silu_value = value * torch.sigmoid(value)
        gated = gate * silu_value
        out = torch.matmul(gated, w2.T) + b2
        ctx.save_for_backward(x, w1, w2, gate, value, silu_value, gated)
        return out

    @staticmethod
    def backward(ctx, grad_output):
        x, w1, w2, gate, value, silu_value, gated = ctx.saved_tensors

        # Grad for second linear
        grad_gated = torch.matmul(grad_output, w2)                 # [*, d_ff]
        grad_w2 = torch.matmul(grad_output.transpose(-2, -1), gated).sum(dim=0)  # [d_model, d_ff]
        grad_b2 = grad_output.sum(dim=tuple(range(grad_output.dim() - 1)))       # [d_model]

        # Grad through gating
        grad_gate = grad_gated * silu_value
        grad_silu = grad_gated * gate

        # Grad through SiLU
        s = torch.sigmoid(value)
        grad_value = grad_silu * (s + value * s * (1 - s))

        # Combine to form grad_hidden
        grad_hidden = torch.cat([grad_gate, grad_value], dim=-1)   # [*, 2*d_ff]

        # Grad for first linear
        grad_x = torch.matmul(grad_hidden, w1)                     # [*, d_model]
        grad_w1 = torch.matmul(grad_hidden.transpose(-2, -1), x).sum(dim=0)  # [2*d_ff, d_model]
        grad_b1 = grad_hidden.sum(dim=tuple(range(grad_hidden.dim() - 1)))    # [2*d_ff]

        return grad_x, grad_w1, grad_b1, grad_w2, grad_b2


class SwiGLU(nn.Module):
    def __init__(self, d_model, d_ff):
        super().__init__()
        self.w1 = nn.Parameter(torch.empty(2 * d_ff, d_model))
        self.b1 = nn.Parameter(torch.zeros(2 * d_ff))
        self.w2 = nn.Parameter(torch.empty(d_model, d_ff))
        self.b2 = nn.Parameter(torch.zeros(d_model))
        nn.init.xavier_uniform_(self.w1)
        nn.init.xavier_uniform_(self.w2)

    def forward(self, x):
        return SwiGLUFunction.apply(x, self.w1, self.b1, self.w2, self.b2)
```

---

## 4. Decoder Layer

The decoder layer wraps the attention and FFN sub‑layers with pre‑normalisation and residual connections.

### Structure

Given input $ x $, the forward pass is:

$$
x' = x + \text{Attention}(\text{LayerNorm}(x))
$$
$$
x'' = x' + \text{FFN}(\text{LayerNorm}(x'))
$$

All components have been implemented above, so the decoder layer is simply a container.

### Gradient Flow

Because of the residual connections, gradients flow directly from output to input without passing through the sub‑layers. In the backward pass, the gradient at the output is simply added to the gradient coming from the sub‑layer’s backward.

### Implementation Key Points

- **Pre‑norm**: Apply layer norm before each sub‑layer, not after. This stabilises training.
- **Residual connections**: Add the output of the sub‑layer to the original input. This creates a direct gradient highway.
- **No custom autograd needed**: The module can be a regular `nn.Module` because the sub‑modules already have custom autograd functions.

### Verifying Tips & Vibe Coding Prompts

- **Numerical check**: You can test a single layer by comparing against a reference implementation built from standard PyTorch layers (e.g., `nn.LayerNorm`, `nn.MultiheadAttention` with causal mask, and a SwiGLU using `nn.Linear` and `F.silu`). Compare outputs and gradients.
- **Vibe coding prompt**: “The decoder layer is like a sandwich: norm, then attention, then residual; norm, then FFN, then residual. The residuals allow gradients to skip the layers, making training deep networks easier.”
- **Test with random data**: Create a small model with one layer, run a forward pass, and check that the output shape is correct. Then do a backward pass and ensure no gradients are `None`.

### Code

```python
class DecoderLayer(nn.Module):
    def __init__(self, d_model, d_k, d_ff):
        super().__init__()
        self.attn = CausalAttention(d_model, d_k)
        self.norm1 = LayerNorm(d_model)
        self.ffn = SwiGLU(d_model, d_ff)
        self.norm2 = LayerNorm(d_model)

    def forward(self, x):
        attn_out = self.attn(self.norm1(x))
        x = x + attn_out
        ffn_out = self.ffn(self.norm2(x))
        x = x + ffn_out
        return x
```

---

## 5. Full Decoder‑Only Transformer

Finally, we stack multiple decoder layers, add token and positional embeddings, and an output projection.

### Forward

Input: token ids of shape `(batch, seq_len)`.

1. Embed tokens: `token_embed(x)` → `(batch, seq_len, d_model)`.
2. Add positional embeddings (learned): `pos_embed(positions)`.
3. Pass through `num_layers` decoder layers.
4. Final layer norm.
5. Linear projection to vocabulary size.

### Training and Inference

We also provide two convenience methods:

- `train_step(batch, optimizer, criterion)` – performs one optimisation step.
- `generate(prompt, max_new_tokens, temperature, top_k)` – autoregressive generation with sampling.

### Implementation Key Points

- **Positional embeddings**: Use learned embeddings; create positions tensor with `torch.arange(seq_len).unsqueeze(0)`.
- **Max sequence length**: Ensure input does not exceed `max_seq_len`; crop in generation if needed.
- **Output projection**: Linear layer without bias (commonly used). The logits are of shape `(batch, seq_len, vocab_size)`.
- **Training step**: Use `criterion` that combines logits and targets. Flatten logits to `(batch*seq_len, vocab_size)` and targets to `(batch*seq_len)`.
- **Generation**: Use a loop, feeding the entire sequence each time. For efficiency, you could cache keys/values, but we keep it simple. Temperature and top‑k sampling add randomness.

### Verifying Tips & Vibe Coding Prompts

- **Numerical check**: Train on a tiny dataset (e.g., copy task) and verify loss decreases. Use gradient checking on the whole model with a small input.
- **Vibe coding prompt**: “The full transformer is like a stack of decoder layers that read the sequence so far and predict the next token. The embeddings give each token a meaning and a position; the layers transform these representations; the final projection turns them into probabilities over the vocabulary.”
- **Test generation**: After a few training steps, generate a sequence from a random prompt. It should produce something (maybe garbage, but not crash).

### Code

```python
class DecoderOnlyTransformer(nn.Module):
    def __init__(self, vocab_size, d_model, d_k, d_ff, num_layers, max_seq_len):
        super().__init__()
        self.token_embed = nn.Embedding(vocab_size, d_model)
        self.pos_embed = nn.Embedding(max_seq_len, d_model)
        self.layers = nn.ModuleList([DecoderLayer(d_model, d_k, d_ff) for _ in range(num_layers)])
        self.ln_final = LayerNorm(d_model)
        self.out_proj = nn.Linear(d_model, vocab_size)
        self.max_seq_len = max_seq_len

    def forward(self, x):
        seq_len = x.size(1)
        positions = torch.arange(0, seq_len, device=x.device).unsqueeze(0)
        x = self.token_embed(x) + self.pos_embed(positions)

        for layer in self.layers:
            x = layer(x)

        x = self.ln_final(x)
        logits = self.out_proj(x)
        return logits

    def train_step(self, batch, optimizer, criterion):
        self.train()
        input_ids, target_ids = batch
        optimizer.zero_grad()
        logits = self(input_ids)
        loss = criterion(logits.view(-1, logits.size(-1)), target_ids.view(-1))
        loss.backward()
        optimizer.step()
        return loss.item()

    @torch.no_grad()
    def generate(self, prompt, max_new_tokens, temperature=1.0, top_k=None):
        self.eval()
        if isinstance(prompt, list):
            prompt = torch.tensor([prompt], device=next(self.parameters()).device)
        generated = prompt.clone()
        for _ in range(max_new_tokens):
            if generated.size(1) > self.max_seq_len:
                input_seq = generated[:, -self.max_seq_len:]
            else:
                input_seq = generated

            logits = self(input_seq)
            next_token_logits = logits[:, -1, :] / temperature

            if top_k is not None:
                values, indices = torch.topk(next_token_logits, top_k)
                mask = torch.full_like(next_token_logits, float('-inf'))
                mask.scatter_(1, indices, values)
                next_token_logits = mask

            probs = torch.softmax(next_token_logits, dim=-1)
            next_token = torch.multinomial(probs, num_samples=1)
            generated = torch.cat([generated, next_token], dim=1)
        return generated
```

---

## Conclusion

We have built a complete decoder‑only transformer where every mathematical operation’s forward and backward pass is explicitly defined. By implementing custom autograd functions, we will gain a deep understanding of gradient flow and have full control over the training dynamics. 
