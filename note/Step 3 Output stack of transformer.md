# Step 3 Output stack of transformer

The "Output Stack" (or LM Head)  is considered as the bridge between **meaning** (internal hidden states) and **symbols** (your vocabulary).

## 1. The Geometry of the Output Stack

Your Transformer is essentially a complex "feature extractor." After all the layers, each token in your sequence has been transformed into a context-aware vector of size $d_{model} = 8$.

The Output Stack consists of two distinct components that operate sequentially:

#### Part A: The Linear Projection

This is where the dimension shift happens. You take your tensor of shape $(B, L, D)$ and project it into "Logit Space" of size $(B, L, V)$.

- **Weights Matrix ($W_{out}$):** This matrix has the shape $(D, V)$.
- **Operation:** $Z = H_{final} \cdot W_{out} + b$
- **Resulting Dimensions:** $(B, L, 8) \times (8, 50000) \rightarrow (B, L, 50000)$



**Key take a way:**

Before this projection, your data is "semantic"—it describes the *meaning* of the input. After this projection, your data is "symbolic"—it describes the *likelihood* of the next physical word to be generated. The linear layer is the bridge that converts internal "meaning" into external "predictions."

---

#### How the Linear Projection Works

You have a hidden state vector $h \in \mathbb{R}^{D}$. You want to map this to a score for every word in your vocabulary $V$.

The weight matrix $W_{out}$ of your `Linear` layer has the shape **$(D \times V)$**.

- **The Transformation:** $z = h \cdot W_{out} + b$
- **The "Key" Insight:** In the weight matrix $W_{out}$, **each column is a learned vector representing a specific word in your vocabulary.**

When you perform the dot product between your hidden state $h$ and a specific column $i$ in $W_{out}$:

- If your hidden state $h$ "points in the same direction" as the word vector for "cat," the dot product is high (large positive logit).
- If it points in the opposite direction, the dot product is low (large negative logit).

**Essentially, the linear layer is just performing a massive "similarity search" between your current hidden state and every word in your dictionary simultaneously.**

The term "logits" stands for the **raw, unnormalized output scores** produced by the model before it is passed through a probability function (like Softmax).

- **The "Vibe":** Think of logits as the model's "confidence levels" for every single word in your dictionary.
- **The Value:** A logit can be any real number (e.g., -5.2, 0.0, 12.4). If the logit for the word "cat" is $12.4$ and the logit for "dog" is $-5.2$, the model is essentially "screaming" that the next word is probably "cat."

---

#### Part B: The Probability Mapping (Softmax)

This maps the raw scores ($Z$) to a probability distribution ($P$). It is applied to the last dimension ($V$).

- **Operation:** $P_{b, l, v} = \text{Softmax}(Z_{b, l, v})$
- **Resulting Dimensions:** Remains $(B, L, 50000)$, but now every value is between $0$ and $1$, and the sum across the $50,000$ indices equals $1.0$.

------

## 2. Why this structure?

1. **The Projection ($D \rightarrow V$):** The model doesn't "know" words; it only knows vectors. The weight matrix $W_{out}$ acts as a "decoder ring." Each column in $W_{out}$ is essentially a learned representation of a specific token in your vocabulary. When the final hidden state aligns closely with a specific column (via dot product), the logit for that token spikes.
2. **The Softmax ($V \rightarrow$ Selection):** We need a differentiable way to pick the "best" token. Softmax forces the model to be decisive by pushing the highest logit toward $1.0$ and others toward $0$.

------

## 3. Data Flow Example ($D=8, V=3$)

Let's trace one token's journey through the output stack:

1. **Hidden State ($H$):** The Transformer gives us $[0.1, -0.5, 0.2, 0.8, 0.1, -0.3, 0.4, 0.5]$ (8D vector).
2. **Weights ($W_{out}$):** A $(8 \times 3)$ matrix where each column corresponds to a word:
   - Col 0 ("the"): $[0.1, 0.2, ...]$
   - Col 1 ("cat"): $[0.5, -0.1, ...]$
   - Col 2 ("sat"): $[-0.2, 0.4, ...]$
3. **Logits ($Z$):** We perform the dot product. Say we get $[2.1, 0.5, -1.2]$.
4. **Softmax ($P$):** We exponentiate and normalize:
   - $e^{2.1} \approx 8.16$
   - $e^{0.5} \approx 1.65$
   - $e^{-1.2} \approx 0.30$
   - **Probabilities:** $\approx [0.81, 0.16, 0.03]$. The model is 81% confident the next word is "the".

------

## 4. Vibe Implementation Tip: Weight Tying

If you want to be "pro," implement **Weight Tying**. You can set your output layer to use the *transpose* of your input embedding layer:

Python

```
# Instead of a separate W_out
self.lm_head = nn.Linear(d_model, vocab_size, bias=False)
self.lm_head.weight = self.embedding.weight # Sharing weights!
```

- **Why:** This forces the model to learn a representation that works for both *identifying* the input token and *predicting* the output token. It reduces memory usage significantly.

---



## 5. Implementation tips

To implement the Output Stack (often called the `LMHead`), you need to take the final hidden state of your transformer and map it to the vocabulary size.

Here is the implementation, the dimensions, and the flow.

### 1. The Implementation

In PyTorch, the "Output Stack" is effectively just a linear projection followed by an optional Log-Softmax (if you are calculating loss).

Python

```
import torch
import torch.nn as nn
import torch.nn.functional as F

class LMHead(nn.Module):
    def __init__(self, d_model, vocab_size, tie_weights=False, embedding_layer=None):
        super().__init__()
        # Project from hidden dimension (D) to vocabulary size (V)
        self.linear = nn.Linear(d_model, vocab_size, bias=False)
        
        # Pro-Tip: Weight Tying (linking head weights to embedding weights)
        if tie_weights:
            assert embedding_layer is not None, "Need embedding layer to tie weights."
            self.linear.weight = embedding_layer.weight

    def forward(self, x):
        # x is (B, L, D)
        logits = self.linear(x) # (B, L, V)
        return logits

# Example Usage:
B, L, D, V = 1, 8, 8, 3 # Batch=1, Seq=8, Hidden=8, Vocab=3
x = torch.randn(B, L, D)
head = LMHead(D, V)
logits = head(x)
print(f"Logits shape: {logits.shape}") # Expected: (1, 8, 3)
```

------

### 2. Dimension Logic: Why this works

- **Input `(B, L, D)`:** Your model has "thought" about the context of the 8 tokens and represented each one as a vector of size 8.
- **Weights `(D, V)`:** The linear layer contains a matrix of size $8 \times 3$. Each of the 3 columns represents a "word" in your vocabulary.
- **Output `(B, L, V)`:** By performing a dot product between your 8D context vector and the 3D vocabulary "keys," you get 3 scalar scores (logits) for every token position.

------

### 3. The Forward & Back Pass Logic

#### Forward Pass

1. **Project:** $Z = H \cdot W_{out}^T$ (where $Z$ is the logits).
2. **Probability:** $P = \text{Softmax}(Z)$.
3. **Loss:** $Loss = -\sum y \cdot \log(P)$.
   - *Note: PyTorch's `nn.CrossEntropyLoss` combines `LogSoftmax` and `NLLLoss` for better numerical stability.*

#### Backward Pass

1. **Error Calculation:** When you compute the loss, the gradient $\frac{\partial Loss}{\partial Z}$ tells you how much each logit contributed to the error.

2. **Backprop to Weights:** The gradient for the linear layer weights is:

   $$\frac{\partial Loss}{\partial W_{out}} = H^T \cdot \frac{\partial Loss}{\partial Z}$$

3. **Backprop to Model:** The gradient for the hidden states $H$ (which flows back into your transformer blocks) is:

   $$\frac{\partial Loss}{\partial H} = \frac{\partial Loss}{\partial Z} \cdot W_{out}$$

------

### 4. Implementation Tips

- **Weight Tying:** If your vocabulary is large (e.g., 50k tokens), your weights take up a massive amount of VRAM. Tying the weights of the input embedding and the output head (as shown in the code above) saves this memory and often improves performance by forcing the model to share representations.
- **Logit Scaling:** If you find your model is too "confident" (always picking the same word) or too "random," consider dividing the logits by a **temperature parameter** before softmax: `logits / temperature`.
- **Numerical Stability:** Always use `nn.CrossEntropyLoss` rather than manually calculating `softmax` followed by `log`. The internal implementation of `CrossEntropyLoss` uses the "log-sum-exp" trick to prevent the math from exploding (overflowing) when values are very large.

