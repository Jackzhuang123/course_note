## Complete Decoder Layer Architecture with GPT-3 Dimensions (175B Model)

---

![Figure 15. The GPT-1 architecture without Task Classifier head (left) and the GPT-2 architecture (right) [3].](https://towardsdatascience.com/wp-content/uploads/2025/01/16GS2P6dpoWjMQkjDTN0cmA.png)

### 📐 GPT-3 175B Configuration

| Parameter                | Value  | Description                      |
| ------------------------ | ------ | -------------------------------- |
| **Layers (L)**           | 96     | Total decoder layers stacked     |
| **Hidden Dimension (d)** | 12,288 | Model dimension (d_model)        |
| **Attention Heads**      | 96     | Multi-head attention heads       |
| **d_k = d_v**            | 128    | Per-head dimension (12,288 ÷ 96) |
| **FFN Intermediate**     | 49,152 | 4 × d_model                      |
| **Vocabulary Size**      | 50,257 | GPT-2/3 tokenizer vocab          |
| **Max Context**          | 2,048  | Maximum sequence length          |
| **Parameters**           | 175B   | Total trainable parameters       |

---

### 🔄 Complete Architecture Flow with Dimensions

Let's trace through **one complete forward pass** with realistic dimensions:

#### Setup Parameters
```python
B = 8        # Batch size (typical training batch)
L = 1024     # Sequence length (half of max context)
d = 12288    # Hidden dimension (d_model)
n_heads = 96 # Attention heads
d_k = 128    # Per-head dimension (d // n_heads)
d_ff = 49152 # FFN intermediate dimension (4*d)
vocab_size = 50257
```

---

### 📊 Step-by-Step Dimension Flow

#### **STEP 0**: Input Token IDs

```python
# Raw input: tokenized text sequences
input_ids = torch.randint(0, vocab_size, (B, L))
# Shape: (8, 1024)

# Example batch:
# [
#   [1542, 312, 4567, ..., 8901],  # Sequence 1 (1024 tokens)
#   [2341, 567, 1234, ..., 7890],  # Sequence 2
#   ... (8 sequences total)
# ]
```

---

#### **STEP 1**: Token Embedding Lookup

```python
# Embedding matrix: vocab_size × d_model
W_embed = nn.Embedding(vocab_size, d)  # (50257, 12288)

# Lookup embeddings for each token
embeddings = W_embed(input_ids)
# Shape: (8, 1024, 12288)

# Each token ID → 12,288-dimensional vector
# Example: token ID 1542 → embedding vector [0.023, -0.045, ..., 0.012] (12288 dims)
```

**Parameter Count**: `50257 × 12288 ≈ 618M parameters`

---

#### **STEP 2**: Positional Encoding (RoPE in GPT-3)

```python
# Rotary Positional Embeddings (RoPE)
# Applied via rotation matrices, not additive

# For each position p and head dimension d_k:
#   Rotate query/key vectors by angle θ = p / 10000^(2i/d_k)

# Result: Position information injected via rotation
# Shape remains: (8, 1024, 12288)
```

**Key Point**: RoPE rotates Q/K vectors in complex space, preserving relative position information without adding parameters.

---

#### **STEP 3**: First Decoder Layer - LayerNorm 1

```python
# LayerNorm normalizes across feature dimension (d=12288)
# For each of B×L = 8×1024 = 8192 positions independently

# Compute mean and variance across 12,288 features per position
# μ[i] = mean(embeddings[i, :]) for i in [0, 8192)
# σ²[i] = var(embeddings[i, :]) for i in [0, 8192)

x_norm = LayerNorm(embeddings)
# Shape: (8, 1024, 12288)

# Learnable parameters:
#   γ (gamma): (12288,) - scale
#   β (beta):  (12288,) - shift
```

**Parameter Count**: `2 × 12288 = 24,576 parameters per LayerNorm`  
**Total for 96 layers**: `96 × 2 × 12288 ≈ 2.36M parameters`

---

#### **STEP 4**: Q, K, V Projections

```python
# Three separate linear projections
W_Q = nn.Linear(d, d)  # (12288, 12288)
W_K = nn.Linear(d, d)  # (12288, 12288)
W_V = nn.Linear(d, d)  # (12288, 12288)

Q = W_Q(x_norm)  # (8, 1024, 12288)
K = W_K(x_norm)  # (8, 1024, 12288)
V = W_V(x_norm)  # (8, 1024, 12288)
```

**Reshape for Multi-Head Attention**:
```python
# Split into 96 heads, each with 128 dimensions
Q = Q.view(B, L, n_heads, d_k).transpose(1, 2)  # (8, 96, 1024, 128)
K = K.view(B, L, n_heads, d_k).transpose(1, 2)  # (8, 96, 1024, 128)
V = V.view(B, L, n_heads, d_k).transpose(1, 2)  # (8, 96, 1024, 128)

# Shape breakdown per head:
#   Batch: 8 sequences
#   Heads: 96 independent attention heads
#   SeqLen: 1024 tokens
#   HeadDim: 128 features per head
```

**Parameter Count**: `3 × 12288 × 12288 ≈ 453M parameters per layer`  
**Total for 96 layers**: `96 × 453M ≈ 43.5B parameters`

---

#### **STEP 5**: Attention Computation

##### 5.1 Compute QKᵀ Scores

```python
# Matrix multiplication per head
scores = torch.matmul(Q, K.transpose(-2, -1))
# (8, 96, 1024, 128) @ (8, 96, 128, 1024) → (8, 96, 1024, 1024)

# For each of 8 batches × 96 heads:
#   Compute 1024×1024 attention score matrix
#   Each element [i,j] = Q[i] • K[j] (dot product of 128-dim vectors)
```

**Memory**: `8 × 96 × 1024 × 1024 × 4 bytes ≈ 3.0 GB` (FP32)

##### 5.2 Scale Scores

```python
scores = scores / torch.sqrt(torch.tensor(d_k, dtype=torch.float32))
# d_k = 128 → scale by 1/√128 ≈ 1/11.31 ≈ 0.088

# Prevents softmax saturation for large d_k
```

##### 5.3 Apply Causal Mask

```python
# Create lower-triangular causal mask
mask = torch.tril(torch.ones(L, L))  # (1024, 1024)

# Apply to all batches and heads
scores = scores.masked_fill(mask == 0, float('-inf'))
# Future positions (j > i) get -inf → softmax → 0

# Example for token at position 500:
#   Can attend to positions 0-500 (inclusive)
#   Cannot attend to positions 501-1023 (masked)
```

##### 5.4 Softmax → Attention Weights

```python
weights = F.softmax(scores, dim=-1)
# Shape: (8, 96, 1024, 1024)

# Each row sums to 1.0
# Example: weights[b, h, 500, :] = [0.001, 0.002, ..., 0.015, 0, 0, ..., 0]
#   → Token 500 attends to previous tokens with learned weights
```

##### 5.5 Weighted Sum of Values

```python
output = torch.matmul(weights, V)
# (8, 96, 1024, 1024) @ (8, 96, 1024, 128) → (8, 96, 1024, 128)

# For each position i:
#   output[i] = Σⱼ weights[i,j] × V[j]
#   = Weighted average of all previous value vectors
```

##### 5.6 Reshape Back to Original Shape

```python
output = output.transpose(1, 2).contiguous().view(B, L, d)
# (8, 96, 1024, 128) → (8, 1024, 96, 128) → (8, 1024, 12288)

# Concatenate all 96 heads back into single 12,288-dim vector per position
```

##### 5.7 Output Projection

```python
W_O = nn.Linear(d, d)  # (12288, 12288)
output = W_O(output)  # (8, 1024, 12288)

# Projects concatenated heads back to model dimension
```

**Parameter Count**: `12288 × 12288 ≈ 151M parameters per layer`  
**Total for 96 layers**: `96 × 151M ≈ 14.5B parameters`

---

#### **STEP 6**: First Residual Connection

```python
# Add normalized input (pre-norm architecture)
attention_output = output + x_norm
# (8, 1024, 12288) + (8, 1024, 12288) → (8, 1024, 12288)

# Residual connection enables gradient flow through entire network
```

---

#### **STEP 7**: Second LayerNorm (Before FFN)

```python
ffn_input = LayerNorm(attention_output)
# Shape: (8, 1024, 12288)

# Same LayerNorm parameters as Step 3 (separate instance)
```

---

#### **STEP 8**: Feed-Forward Network (FFN)

##### 8.1 First Linear Layer (Expand)

```python
W1 = nn.Linear(d, d_ff)  # (12288, 49152)
b1 = nn.Parameter(torch.zeros(d_ff))  # (49152,)

hidden = W1(ffn_input) + b1
# (8, 1024, 12288) @ (12288, 49152) → (8, 1024, 49152)

# Expand from 12,288 to 49,152 dimensions (4× expansion)
```

##### 8.2 GELU Activation

```python
hidden = F.gelu(hidden)
# (8, 1024, 49152) → (8, 1024, 49152)

# GELU(x) = x × Φ(x) where Φ is Gaussian CDF
# Smooth approximation of ReLU with better gradient properties
```

##### 8.3 Second Linear Layer (Compress)

```python
W2 = nn.Linear(d_ff, d)  # (49152, 12288)
b2 = nn.Parameter(torch.zeros(d))  # (12288,)

ffn_output = W2(hidden) + b2
# (8, 1024, 49152) @ (49152, 12288) → (8, 1024, 12288)

# Compress back to original 12,288 dimensions
```

**Parameter Count**: `(12288 × 49152 + 49152) + (49152 × 12288 + 12288) ≈ 1.21B parameters per layer`  
**Total for 96 layers**: `96 × 1.21B ≈ 116B parameters`

---

#### **STEP 9**: Second Residual Connection

```python
layer_output = ffn_output + ffn_input
# (8, 1024, 12288) + (8, 1024, 12288) → (8, 1024, 12288)

# Output of one complete decoder layer
```

---

#### **STEP 10**: Stack All 96 Layers

```python
# Repeat Steps 3-9 for all 96 layers
x = embeddings + positional_encoding

for layer_idx in range(96):
    # Each layer transforms (8, 1024, 12288) → (8, 1024, 12288)
    x = decoder_layer(x)

# After 96 layers:
# Shape still: (8, 1024, 12288)
# But representations are now highly contextualized
```

---

#### **STEP 11**: Final LayerNorm

```python
x = LayerNorm(x)
# Shape: (8, 1024, 12288)

# Final normalization before output projection
```

---

#### **STEP 12**: LM Head (Output Projection)

```python
# Project to vocabulary size
W_out = nn.Linear(d, vocab_size, bias=False)  # (12288, 50257)

logits = W_out(x)
# (8, 1024, 12288) @ (12288, 50257) → (8, 1024, 50257)

# Each position now has logits over entire vocabulary
# logits[b, i, :] = unnormalized probabilities for next token at position i
```

**Parameter Count**: `12288 × 50257 ≈ 618M parameters`  
*(Often tied with embedding weights: W_out = W_embedᵀ)*

---

### 📐 Complete Dimension Summary Table

| Step   | Operation           | Input Shape                              | Output Shape        | Parameters (Per Layer) |
| ------ | ------------------- | ---------------------------------------- | ------------------- | ---------------------- |
| **0**  | Input Token IDs     | -                                        | (8, 1024)           | -                      |
| **1**  | Token Embedding     | (8, 1024)                                | (8, 1024, 12288)    | 618M (shared)          |
| **2**  | Positional Encoding | (8, 1024, 12288)                         | (8, 1024, 12288)    | 0 (RoPE)               |
| **3**  | LayerNorm 1         | (8, 1024, 12288)                         | (8, 1024, 12288)    | 24.6K                  |
| **4a** | Q Projection        | (8, 1024, 12288)                         | (8, 96, 1024, 128)  | 151M                   |
| **4b** | K Projection        | (8, 1024, 12288)                         | (8, 96, 1024, 128)  | 151M                   |
| **4c** | V Projection        | (8, 1024, 12288)                         | (8, 96, 1024, 128)  | 151M                   |
| **5a** | QKᵀ Scores          | (8, 96, 1024, 128) × (8, 96, 128, 1024)  | (8, 96, 1024, 1024) | -                      |
| **5b** | Scale + Mask        | (8, 96, 1024, 1024)                      | (8, 96, 1024, 1024) | -                      |
| **5c** | Softmax             | (8, 96, 1024, 1024)                      | (8, 96, 1024, 1024) | -                      |
| **5d** | Weighted Sum        | (8, 96, 1024, 1024) × (8, 96, 1024, 128) | (8, 96, 1024, 128)  | -                      |
| **5e** | Reshape + W_O       | (8, 96, 1024, 128)                       | (8, 1024, 12288)    | 151M                   |
| **6**  | Residual (Add)      | (8, 1024, 12288) + (8, 1024, 12288)      | (8, 1024, 12288)    | -                      |
| **7**  | LayerNorm 2         | (8, 1024, 12288)                         | (8, 1024, 12288)    | 24.6K                  |
| **8a** | FFN Linear 1        | (8, 1024, 12288)                         | (8, 1024, 49152)    | 604M                   |
| **8b** | GELU                | (8, 1024, 49152)                         | (8, 1024, 49152)    | -                      |
| **8c** | FFN Linear 2        | (8, 1024, 49152)                         | (8, 1024, 12288)    | 604M                   |
| **9**  | Residual (Add)      | (8, 1024, 12288) + (8, 1024, 12288)      | (8, 1024, 12288)    | -                      |
| **10** | Stack 96 Layers     | (8, 1024, 12288)                         | (8, 1024, 12288)    | 1.81B × 96             |
| **11** | Final LayerNorm     | (8, 1024, 12288)                         | (8, 1024, 12288)    | 24.6K                  |
| **12** | LM Head             | (8, 1024, 12288)                         | (8, 1024, 50257)    | 618M                   |

---

### 📊 Parameter Breakdown for GPT-3 175B

| Component                 | Parameters per Layer | Total (96 layers) | Percentage |
| ------------------------- | -------------------- | ----------------- | ---------- |
| **Attention (QKV + W_O)** | 604M                 | 57.9B             | 33.1%      |
| **FFN (W1 + W2)**         | 1,208M               | 115.9B            | 66.2%      |
| **LayerNorm (×2)**        | 49K                  | 4.7M              | 0.003%     |
| **Embeddings**            | -                    | 618M              | 0.35%      |
| **LM Head**               | -                    | 618M              | 0.35%      |
| **TOTAL**                 | -                    | **~175B**         | **100%**   |

**Key Insight**: FFN layers dominate parameter count (~66%), not attention!

---

### 🧪 Complete Python Implementation with GPT-3 Dimensions

```python
import torch
import torch.nn as nn
import torch.nn.functional as F

class GPT3LayerNorm(nn.Module):
    """LayerNorm with learnable parameters"""
    def __init__(self, d_model, eps=1e-5):
        super().__init__()
        self.eps = eps
        self.gamma = nn.Parameter(torch.ones(d_model))
        self.beta = nn.Parameter(torch.zeros(d_model))
    
    def forward(self, x):
        mean = x.mean(dim=-1, keepdim=True)
        var = x.var(dim=-1, keepdim=True, unbiased=False)
        x_norm = (x - mean) / torch.sqrt(var + self.eps)
        return self.gamma * x_norm + self.beta

class GPT3Attention(nn.Module):
    """Multi-head causal self-attention with GPT-3 dimensions"""
    def __init__(self, d_model=12288, n_heads=96):
        super().__init__()
        assert d_model % n_heads == 0
        
        self.d_model = d_model
        self.n_heads = n_heads
        self.d_k = d_model // n_heads  # 128
        
        # Q, K, V projections
        self.W_Q = nn.Linear(d_model, d_model, bias=True)
        self.W_K = nn.Linear(d_model, d_model, bias=True)
        self.W_V = nn.Linear(d_model, d_model, bias=True)
        
        # Output projection
        self.W_O = nn.Linear(d_model, d_model, bias=True)
        
        # Causal mask (created on first forward)
        self.register_buffer('mask', None)
    
    def forward(self, x):
        B, L, d = x.shape
        
        # Create causal mask if needed
        if self.mask is None or self.mask.shape[0] != L:
            self.mask = torch.tril(torch.ones(L, L)).to(x.device)
        
        # Project to Q, K, V
        Q = self.W_Q(x)  # (B, L, d)
        K = self.W_K(x)  # (B, L, d)
        V = self.W_V(x)  # (B, L, d)
        
        # Reshape for multi-head: (B, L, d) → (B, n_heads, L, d_k)
        Q = Q.view(B, L, self.n_heads, self.d_k).transpose(1, 2)
        K = K.view(B, L, self.n_heads, self.d_k).transpose(1, 2)
        V = V.view(B, L, self.n_heads, self.d_k).transpose(1, 2)
        
        # Compute attention scores
        scores = torch.matmul(Q, K.transpose(-2, -1)) / torch.sqrt(torch.tensor(self.d_k, dtype=torch.float32))
        # (B, 96, 1024, 128) @ (B, 96, 128, 1024) → (B, 96, 1024, 1024)
        
        # Apply causal mask
        mask = self.mask.unsqueeze(0).unsqueeze(0)  # (1, 1, L, L)
        scores = scores.masked_fill(mask == 0, float('-inf'))
        
        # Softmax
        weights = F.softmax(scores, dim=-1)  # (B, 96, 1024, 1024)
        
        # Weighted sum of values
        output = torch.matmul(weights, V)  # (B, 96, 1024, 128)
        
        # Reshape back: (B, 96, 1024, 128) → (B, 1024, 12288)
        output = output.transpose(1, 2).contiguous().view(B, L, d)
        
        # Final projection
        output = self.W_O(output)  # (B, 1024, 12288)
        
        return output

class GPT3FeedForward(nn.Module):
    """Two-layer FFN with 4× expansion (GPT-3 config)"""
    def __init__(self, d_model=12288, d_ff=49152):
        super().__init__()
        self.linear1 = nn.Linear(d_model, d_ff, bias=True)
        self.linear2 = nn.Linear(d_ff, d_model, bias=True)
    
    def forward(self, x):
        x = self.linear1(x)      # (B, L, 12288) → (B, L, 49152)
        x = F.gelu(x)           # (B, L, 49152)
        x = self.linear2(x)      # (B, L, 49152) → (B, L, 12288)
        return x

class GPT3DecoderLayer(nn.Module):
    """Single GPT-3 decoder layer with pre-normalization"""
    def __init__(self, d_model=12288, n_heads=96, d_ff=49152):
        super().__init__()
        
        # Pre-normalization architecture
        self.norm1 = GPT3LayerNorm(d_model)
        self.attention = GPT3Attention(d_model, n_heads)
        
        self.norm2 = GPT3LayerNorm(d_model)
        self.ffn = GPT3FeedForward(d_model, d_ff)
    
    def forward(self, x):
        # Sub-layer 1: Attention with residual
        x = x + self.attention(self.norm1(x))
        
        # Sub-layer 2: FFN with residual
        x = x + self.ffn(self.norm2(x))
        
        return x

class GPT3Model(nn.Module):
    """Complete GPT-3 175B architecture"""
    def __init__(
        self,
        vocab_size=50257,
        d_model=12288,
        n_layers=96,
        n_heads=96,
        max_seq_len=2048
    ):
        super().__init__()
        
        self.vocab_size = vocab_size
        self.d_model = d_model
        self.n_layers = n_layers
        
        # Input embedding
        self.embed = nn.Embedding(vocab_size, d_model)
        
        # Positional encoding (simplified - GPT-3 uses RoPE)
        self.pos_encoding = nn.Embedding(max_seq_len, d_model)
        
        # Stack of decoder layers
        self.layers = nn.ModuleList([
            GPT3DecoderLayer(d_model, n_heads, 4 * d_model)
            for _ in range(n_layers)
        ])
        
        # Final layer norm
        self.final_norm = GPT3LayerNorm(d_model)
        
        # LM head (output projection)
        self.lm_head = nn.Linear(d_model, vocab_size, bias=False)
        
        # Weight tying: embedding weights = output weights transpose
        self.lm_head.weight = self.embed.weight
    
    def forward(self, input_ids):
        """
        input_ids: (B, L) - token IDs
        Returns: (B, L, vocab_size) - logits
        """
        B, L = input_ids.shape
        
        # Step 1: Token embeddings
        x = self.embed(input_ids)  # (B, L, 12288)
        
        # Step 2: Positional encoding
        positions = torch.arange(L, device=input_ids.device).unsqueeze(0)
        x = x + self.pos_encoding(positions)  # (B, L, 12288)
        
        # Step 3: Stack of decoder layers
        for layer_idx, layer in enumerate(self.layers):
            x = layer(x)  # Each layer: (B, L, 12288) → (B, L, 12288)
        
        # Step 4: Final normalization
        x = self.final_norm(x)  # (B, L, 12288)
        
        # Step 5: Output projection
        logits = self.lm_head(x)  # (B, L, 50257)
        
        return logits

# Example usage
model = GPT3Model()

# Input: batch of 8 sequences, each 1024 tokens
input_ids = torch.randint(0, 50257, (8, 1024))

# Forward pass
logits = model(input_ids)

print(f"Input shape:  {input_ids.shape}")      # torch.Size([8, 1024])
print(f"Output shape: {logits.shape}")         # torch.Size([8, 1024, 50257])
print(f"Total params: {sum(p.numel() for p in model.parameters())/1e9:.1f}B")
# Output: Total params: 175.1B
```

---

### 🎯 Key Takeaways: GPT-3 Dimension Flow

```
INPUT TOKENS
    ↓ (8, 1024)
EMBEDDING LOOKUP
    ↓ (8, 1024, 12288)
POSITIONAL ENCODING (RoPE)
    ↓ (8, 1024, 12288)
┌─────────────────────────────────────────────────┐
│  REPEAT 96× (Decoder Layers)                    │
│                                                 │
│  LayerNorm 1                                    │
│    ↓ (8, 1024, 12288)                           │
│  Q, K, V Projections                            │
│    ↓ (8, 96, 1024, 128) each                    │
│  QKᵀ + Scale + Mask + Softmax                   │
│    ↓ (8, 96, 1024, 1024)                        │
│  Weighted Sum (× V)                             │
│    ↓ (8, 96, 1024, 128)                         │
│  Reshape + W_O                                  │
│    ↓ (8, 1024, 12288)                           │
│  Residual (+ input)                             │
│    ↓ (8, 1024, 12288)                           │
│  LayerNorm 2                                    │
│    ↓ (8, 1024, 12288)                           │
│  FFN Linear 1 (expand 4×)                       │
│    ↓ (8, 1024, 49152)                           │
│  GELU                                           │
│    ↓ (8, 1024, 49152)                           │
│  FFN Linear 2 (compress)                        │
│    ↓ (8, 1024, 12288)                           │
│  Residual (+ input)                             │
│    ↓ (8, 1024, 12288)                           │
└─────────────────────────────────────────────────┘
FINAL LAYERNORM
    ↓ (8, 1024, 12288)
LM HEAD (vocab projection)
    ↓ (8, 1024, 50257)
LOGITS (next token probabilities)
```

---

### 💡 Critical Observations

1. **Dimension Preservation**: Every layer maintains `(B, L, 12288)` shape—only internal computations expand temporarily
2. **Parameter Distribution**: FFN layers (66%) > Attention (33%) > LayerNorm (negligible)
3. **Multi-Head Parallelism**: 96 heads process independently, each with 128 dimensions
4. **Residual Connections**: Enable training of 96-layer deep network without vanishing gradients
5. **Pre-Norm Architecture**: Normalization before each sub-layer (modern standard for stability)

> 🚀 **GPT-3's secret**: Massive scale (175B params) + deep stack (96 layers) + wide hidden dimension (12,288) + massive FFN capacity (49,152) = unprecedented language understanding and generation capability.