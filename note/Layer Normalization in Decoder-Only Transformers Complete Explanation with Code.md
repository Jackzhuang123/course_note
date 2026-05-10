## Layer Normalization in Decoder-Only Transformers: Complete Explanation with Code

---

### 📐 1. What is Layer Normalization?

**Layer Normalization** normalizes activations across the **feature dimension** (not batch dimension like BatchNorm).

**Purpose**:
- Stabilizes training by reducing internal covariate shift
- Accelerates convergence
- Enables deeper networks
- Makes training less sensitive to learning rate

---

### 🧮 2. Mathematical Formulation

Given input tensor $X$ with shape $(B, L, d)$:

#### Step 1: Compute Mean and Variance
For each position independently (across the feature dimension $d$):

$$
\mu_i = \frac{1}{d} \sum_{j=1}^{d} x_{ij}
$$

$$
\sigma_i^2 = \frac{1}{d} \sum_{j=1}^{d} (x_{ij} - \mu_i)^2
$$

Where:
- $i$ indexes positions (batch × sequence)
- $j$ indexes features (hidden dimension)

#### Step 2: Normalize
$$
\hat{x}_{ij} = \frac{x_{ij} - \mu_i}{\sqrt{\sigma_i^2 + \epsilon}}
$$

#### Step 3: Scale and Shift (Learnable Parameters)
$$
y_{ij} = \gamma_j \cdot \hat{x}_{ij} + \beta_j
$$

Where:
- $\gamma$ (gamma): Learnable scale parameter, shape $(d)$
- $\beta$ (beta): Learnable shift parameter, shape $(d)$
- $\epsilon$: Small constant for numerical stability (typically $10^{-5}$)

---

### 📊 3. Complete Decoder Layer Architecture with Dimensions

Let's trace through **one complete decoder layer** with concrete dimensions:

#### Setup Parameters
```python
B = 2      # Batch size
L = 4      # Sequence length
d = 8      # Hidden dimension (d_model)
d_k = 4    # Key/Query dimension
d_v = 4    # Value dimension
```

---

### 🔄 4. Step-by-Step Flow with Matrix Dimensions

#### **INPUT**: Token Embeddings + Positional Encoding
```
Shape: (B, L, d) = (2, 4, 8)

Example:
X = [
  [[0.1, 0.2, ..., 0.8],   # Token 1 of seq 1
   [0.9, 0.8, ..., 0.2],   # Token 2 of seq 1
   [0.5, 0.5, ..., 0.5],   # Token 3 of seq 1
   [0.2, 0.4, ..., 0.4]],  # Token 4 of seq 1
  
  [[0.3, 0.1, ..., 0.7],   # Token 1 of seq 2
   [0.8, 0.6, ..., 0.3],   # Token 2 of seq 2
   [0.4, 0.4, ..., 0.4],   # Token 3 of seq 2
   [0.1, 0.3, ..., 0.5]]   # Token 4 of seq 2
]
```

---

#### **STEP 1**: First LayerNorm (Before Attention)

```python
# LayerNorm computes mean/variance across dimension d (last dim)
# For each position (B×L positions total), normalize the d features

# Mean for position (0,0): μ₀₀ = mean([0.1, 0.2, ..., 0.8])
# Variance for position (0,0): σ₀₀² = var([0.1, 0.2, ..., 0.8])

# Normalize each position independently
X_norm = LayerNorm(X)

# Output shape remains: (2, 4, 8)
# Each of the 2×4=8 positions has its 8 features normalized to ~N(0,1)
```

**Matrix Operation**:
```
For each i in [0, B×L):
  μ[i] = mean(X[i, :])           # scalar
  σ²[i] = var(X[i, :])           # scalar
  X_norm[i, :] = (X[i, :] - μ[i]) / sqrt(σ²[i] + ε)
  X_norm[i, :] = γ * X_norm[i, :] + β  # learnable scale/shift
```

---

#### **STEP 2**: Causal Self-Attention

##### 2.1 Project to Q, K, V
```python
# Learnable weight matrices
W_Q: (d, d_k) = (8, 4)
W_K: (d, d_k) = (8, 4)
W_V: (d, d_v) = (8, 4)

# Projections
Q = X_norm @ W_Q  # (2, 4, 8) @ (8, 4) → (2, 4, 4)
K = X_norm @ W_K  # (2, 4, 8) @ (8, 4) → (2, 4, 4)
V = X_norm @ W_V  # (2, 4, 8) @ (8, 4) → (2, 4, 4)
```

##### 2.2 Compute Attention Scores
```python
# QKᵀ computation
scores = Q @ K.transpose(-2, -1)  # (2, 4, 4) @ (2, 4, 4)ᵀ → (2, 4, 4)

# Shape breakdown:
# For each batch (2):
#   Q[b]: (4, 4)  - 4 queries × 4 dimensions
#   K[b]ᵀ: (4, 4) - 4 keys × 4 dimensions (transposed)
#   scores[b]: (4, 4) - each query's score with each key
```

##### 2.3 Apply Causal Mask
```python
# Causal mask: lower triangular matrix
mask = torch.tril(torch.ones(L, L))  # (4, 4)

# Apply mask (set future positions to -inf)
masked_scores = scores.masked_fill(mask == 0, float('-inf'))
# Shape: (2, 4, 4)
```

##### 2.4 Softmax → Attention Weights
```python
weights = softmax(masked_scores / sqrt(d_k), dim=-1)
# Shape: (2, 4, 4)

# Each row sums to 1.0
# Example weights[0, 2, :]: [0.1, 0.2, 0.7, 0.0]
#   → Token 2 attends 10% to token 0, 20% to token 1, 70% to itself
```

##### 2.5 Weighted Sum of Values
```python
attention_output = weights @ V
# (2, 4, 4) @ (2, 4, 4) → (2, 4, 4)

# For each position i:
#   output[i] = Σⱼ weights[i,j] × V[j]
```

---

#### **STEP 3**: Residual Connection (Add Input)

```python
# Add original normalized input (before attention projections)
# This is "pre-norm" architecture (modern standard)

attention_output = attention_output + X_norm
# (2, 4, 4) + (2, 4, 8) → Wait! Dimension mismatch!

# Correction: In practice, d_k = d_v = d for simplicity in decoder-only
# Let's assume d_k = d_v = d = 8 for this example

# Recompute with d_k = d_v = d = 8:
W_Q: (8, 8), W_K: (8, 8), W_V: (8, 8)
Q, K, V: (2, 4, 8)
attention_output: (2, 4, 8)

attention_output = attention_output + X_norm
# (2, 4, 8) + (2, 4, 8) → (2, 4, 8) ✅
```

---

#### **STEP 4**: Second LayerNorm (Before FFN)

```python
# Normalize the attention output
ffn_input = LayerNorm(attention_output)
# Shape: (2, 4, 8)

# Again, computes mean/variance across dimension 8 for each position
```

---

#### **STEP 5**: Feed-Forward Network (FFN)

##### 5.1 First Linear Layer (Expand)
```python
# Expand to 4× hidden dimension (standard configuration)
W1: (d, 4*d) = (8, 32)
b1: (32,)

hidden = gelu(ffn_input @ W1 + b1)
# (2, 4, 8) @ (8, 32) → (2, 4, 32)
```

##### 5.2 Second Linear Layer (Compress)
```python
W2: (4*d, d) = (32, 8)
b2: (8,)

ffn_output = hidden @ W2 + b2
# (2, 4, 32) @ (32, 8) → (2, 4, 8)
```

---

#### **STEP 6**: Residual Connection (Add Input)

```python
layer_output = ffn_output + ffn_input
# (2, 4, 8) + (2, 4, 8) → (2, 4, 8)
```

---

### 📐 5. Complete Dimension Summary Table

| Step   | Operation      | Input Shape           | Output Shape          | Learnable Params       |
| ------ | -------------- | --------------------- | --------------------- | ---------------------- |
| **0**  | Input          | -                     | (B, L, d) = (2, 4, 8) | -                      |
| **1**  | LayerNorm 1    | (2, 4, 8)             | (2, 4, 8)             | γ: (8,), β: (8,)       |
| **2a** | Q Projection   | (2, 4, 8)             | (2, 4, 8)             | W_Q: (8, 8)            |
| **2b** | K Projection   | (2, 4, 8)             | (2, 4, 8)             | W_K: (8, 8)            |
| **2c** | V Projection   | (2, 4, 8)             | (2, 4, 8)             | W_V: (8, 8)            |
| **2d** | QKᵀ            | (2, 4, 8) × (2, 8, 4) | (2, 4, 4)             | -                      |
| **2e** | Mask + Softmax | (2, 4, 4)             | (2, 4, 4)             | -                      |
| **2f** | Weighted Sum   | (2, 4, 4) × (2, 4, 8) | (2, 4, 8)             | -                      |
| **3**  | Residual (Add) | (2, 4, 8) + (2, 4, 8) | (2, 4, 8)             | -                      |
| **4**  | LayerNorm 2    | (2, 4, 8)             | (2, 4, 8)             | γ: (8,), β: (8,)       |
| **5a** | FFN Linear 1   | (2, 4, 8)             | (2, 4, 32)            | W1: (8, 32), b1: (32,) |
| **5b** | GELU           | (2, 4, 32)            | (2, 4, 32)            | -                      |
| **5c** | FFN Linear 2   | (2, 4, 32)            | (2, 4, 8)             | W2: (32, 8), b2: (8,)  |
| **6**  | Residual (Add) | (2, 4, 8) + (2, 4, 8) | (2, 4, 8)             | -                      |

---

### 🧪 6. Complete Python Implementation

```python
import torch
import torch.nn as nn
import torch.nn.functional as F

class LayerNorm(nn.Module):
    """Layer Normalization with learnable parameters"""
    def __init__(self, normalized_shape, eps=1e-5):
        super().__init__()
        self.eps = eps
        
        # Learnable scale and shift parameters
        self.gamma = nn.Parameter(torch.ones(normalized_shape))
        self.beta = nn.Parameter(torch.zeros(normalized_shape))
    
    def forward(self, x):
        """
        x: (B, L, d)
        Returns: (B, L, d)
        """
        # Compute mean and variance across feature dimension (last dim)
        mean = x.mean(dim=-1, keepdim=True)  # (B, L, 1)
        var = x.var(dim=-1, keepdim=True, unbiased=False)  # (B, L, 1)
        
        # Normalize
        x_norm = (x - mean) / torch.sqrt(var + self.eps)  # (B, L, d)
        
        # Scale and shift
        output = self.gamma * x_norm + self.beta  # (B, L, d)
        
        return output

class CausalSelfAttention(nn.Module):
    """Causal self-attention with masked attention"""
    def __init__(self, d_model, n_heads):
        super().__init__()
        assert d_model % n_heads == 0
        
        self.d_model = d_model
        self.n_heads = n_heads
        self.d_k = d_model // n_heads
        
        # Projections
        self.W_Q = nn.Linear(d_model, d_model)
        self.W_K = nn.Linear(d_model, d_model)
        self.W_V = nn.Linear(d_model, d_model)
        self.W_O = nn.Linear(d_model, d_model)
        
        # Causal mask (will be created on first forward pass)
        self.register_buffer('mask', None)
    
    def forward(self, x):
        """
        x: (B, L, d)
        Returns: (B, L, d)
        """
        B, L, d = x.shape
        
        # Create causal mask if not exists
        if self.mask is None or self.mask.shape[0] != L:
            self.mask = torch.tril(torch.ones(L, L)).to(x.device)
        
        # Project to Q, K, V
        Q = self.W_Q(x)  # (B, L, d)
        K = self.W_K(x)  # (B, L, d)
        V = self.W_V(x)  # (B, L, d)
        
        # Reshape for multi-head attention: (B, L, d) → (B, L, n_heads, d_k)
        Q = Q.view(B, L, self.n_heads, self.d_k).transpose(1, 2)  # (B, n_heads, L, d_k)
        K = K.view(B, L, self.n_heads, self.d_k).transpose(1, 2)  # (B, n_heads, L, d_k)
        V = V.view(B, L, self.n_heads, self.d_k).transpose(1, 2)  # (B, n_heads, L, d_k)
        
        # Compute attention scores
        scores = torch.matmul(Q, K.transpose(-2, -1)) / torch.sqrt(torch.tensor(self.d_k, dtype=torch.float32))
        # (B, n_heads, L, d_k) @ (B, n_heads, d_k, L) → (B, n_heads, L, L)
        
        # Apply causal mask
        mask = self.mask.unsqueeze(0).unsqueeze(0)  # (1, 1, L, L)
        scores = scores.masked_fill(mask == 0, float('-inf'))
        
        # Softmax
        weights = F.softmax(scores, dim=-1)  # (B, n_heads, L, L)
        
        # Weighted sum of values
        output = torch.matmul(weights, V)  # (B, n_heads, L, d_k)
        
        # Reshape back: (B, n_heads, L, d_k) → (B, L, d)
        output = output.transpose(1, 2).contiguous().view(B, L, d)
        
        # Final projection
        output = self.W_O(output)  # (B, L, d)
        
        return output

class FeedForward(nn.Module):
    """Two-layer feed-forward network"""
    def __init__(self, d_model, d_ff=None):
        super().__init__()
        d_ff = d_ff or 4 * d_model
        
        self.linear1 = nn.Linear(d_model, d_ff)
        self.linear2 = nn.Linear(d_ff, d_model)
    
    def forward(self, x):
        """
        x: (B, L, d)
        Returns: (B, L, d)
        """
        x = self.linear1(x)  # (B, L, d_ff)
        x = F.gelu(x)       # (B, L, d_ff)
        x = self.linear2(x) # (B, L, d)
        return x

class DecoderLayer(nn.Module):
    """Single decoder layer with pre-normalization"""
    def __init__(self, d_model, n_heads, d_ff=None):
        super().__init__()
        
        # Pre-normalization architecture (modern standard)
        self.norm1 = LayerNorm(d_model)
        self.attention = CausalSelfAttention(d_model, n_heads)
        
        self.norm2 = LayerNorm(d_model)
        self.ffn = FeedForward(d_model, d_ff)
    
    def forward(self, x):
        """
        x: (B, L, d)
        Returns: (B, L, d)
        """
        # Sub-layer 1: Causal self-attention with residual connection
        x = x + self.attention(self.norm1(x))
        
        # Sub-layer 2: Feed-forward network with residual connection
        x = x + self.ffn(self.norm2(x))
        
        return x

# Example usage
B, L, d_model = 2, 4, 8
n_heads = 2

# Create layer
decoder_layer = DecoderLayer(d_model, n_heads)

# Input: token embeddings + positional encoding
x = torch.randn(B, L, d_model)

# Forward pass
output = decoder_layer(x)

print(f"Input shape:  {x.shape}")      # torch.Size([2, 4, 8])
print(f"Output shape: {output.shape}") # torch.Size([2, 4, 8])
```

---

### 📊 7. LayerNorm vs BatchNorm Comparison

| Property                   | LayerNorm                              | BatchNorm                      |
| -------------------------- | -------------------------------------- | ------------------------------ |
| **Normalization Axis**     | Feature dimension (last dim)           | Batch dimension                |
| **Input Shape**            | (B, L, d) → normalize across d         | (B, L, d) → normalize across B |
| **Position Dependency**    | Each position normalized independently | All positions share statistics |
| **Batch Size Sensitivity** | Works with batch size = 1              | Requires large batch size      |
| **Sequence Length**        | Handles variable lengths               | Fixed statistics per feature   |
| **Use in Transformers**    | ✅ Standard                             | ❌ Rarely used                  |

---

### 🎯 Complete Dimension Flow Summary

```
INPUT EMBEDDINGS
    ↓ (B, L, d)
LayerNorm 1
    ↓ (B, L, d)
Q, K, V Projections
    ↓ (B, L, d) each
QKᵀ + Mask + Softmax
    ↓ (B, L, L)
Weighted Sum (× V)
    ↓ (B, L, d)
Residual Connection (+ input)
    ↓ (B, L, d)
LayerNorm 2
    ↓ (B, L, d)
FFN Linear 1 (expand)
    ↓ (B, L, 4d)
GELU
    ↓ (B, L, 4d)
FFN Linear 2 (compress)
    ↓ (B, L, d)
Residual Connection (+ input)
    ↓ (B, L, d)
OUTPUT
```

> 🚀 **Remember**: LayerNorm normalizes **across features** (dimension $d$) for **each position independently**, enabling stable training of deep transformer networks.