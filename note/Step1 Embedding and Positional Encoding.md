# Step1 Embedding and Positional Encoding



# Decoder only Vanilla Transformer Implementation From Scratch



## Training Phase

## 1, Preparing the input data: Embedding and Positional Encoding



### Math: Input Embedding & Positional Encoding

The input tokens $x$ are converted into continuous vectors. Since Transformers have no inherent sense of order, we add positional encodings ($P$).

$$h_0 = XW_e + P$$

Where $W_e$ is the embedding matrix and $h_0$ is a stream with the initial hidden state.

###### ** be aware that $h_0$ is in fact a sequence entered into the attention block compared with the hidden state for RNN or LSTM**



### Data Example:

To see exactly how the numbers flow, let’s trace a tiny batch of data through the code I provided.

Assume our Transformer has these "hyperparameters":

- **Vocabulary Size:** 10 (words like "the", "robot", "pizza", etc.)
- **$d_{model}$ (Embedding Dimension):** 4
- **Max Sequence Length:** 100

------

##### 1. The Input (Token IDs)

We start with a batch of 1 sentence. The sentence is: **"Robot eats pizza."**

After tokenization, these words are converted to their integer IDs from our vocabulary.

- **Input Tensor $x$:** `[[5, 2, 9]]`
- **Shape:** `(Batch: 1, Seq_Len: 3)`

------

##### 2. The Word Embedding Lookup

The model looks at its `nn.Embedding` matrix. Each ID picks out a 4-dimensional row.

- **ID 5 (Robot):** `[1.0, 0.0, -1.0, 0.5]`
- **ID 2 (Eats):** `[0.2, 1.5, -0.1, -0.5]`
- **ID 9 (Pizza):** `[-0.5, 0.0, 1.2, 0.8]`

**The Math (Scaling):** We multiply these by $\sqrt{d_{model}}$ (which is $\sqrt{4} = 2$) to keep the signal strong.

- **Scaled "Robot":** `[2.0, 0.0, -2.0, 1.0]`

------

##### 3. The Positional Encoding (The "Map")

The model pulls the first 3 rows from its pre-calculated Sine/Cosine table (the `pe` buffer). These values are constant and represent "Position 0", "Position 1", and "Position 2".

- **Pos 0:** `[0.00, 1.00, 0.00, 1.00]`
- **Pos 1:** `[0.84, 0.54, 0.01, 0.99]`
- **Pos 2:** `[0.91, -0.42, 0.02, 0.99]`

------

##### 4. The Final Addition (The Initial State)

The "Initial State" for your Transformer is simply the element-wise sum of the Word Embedding and the Positional Encoding.

| **Token** | **Scaled Embedding**     | **+** | **Positional Encoding**     | **=** | **Final Input Vector**       |
| --------- | ------------------------ | ----- | --------------------------- | ----- | ---------------------------- |
| **Robot** | `[2.0, 0.0, -2.0, 1.0]`  | +     | `[0.00, 1.00, 0.00, 1.00]`  | =     | `[2.00, 1.00, -2.00, 2.00]`  |
| **Eats**  | `[0.4, 3.0, -0.2, -1.0]` | +     | `[0.84, 0.54, 0.01, 0.99]`  | =     | `[1.24, 3.54, -0.19, -0.01]` |
| **Pizza** | `[-1.0, 0.0, 2.4, 1.6]`  | +     | `[0.91, -0.42, 0.02, 0.99]` | =     | `[-0.09, -0.42, 2.42, 2.59]` |

------

##### What just happened?

If you look at the **Final Input Vector** for "Robot," it contains two types of information mixed together:

1. **The "What":** The original numbers (2.0, 0.0...) that tell the model this is a mechanical entity.
2. **The "Where":** The nudge from the sine wave (0.0, 1.0...) that tells the model this entity is at the very beginning of the sentence.

This 3x4 matrix is what you now pass into your first **Decoder Block**.

##### Vibe Coding Tip

When verifying your code, you can ask your AI:

> "I've implemented the embedding and PE. Can you provide a small test script that passes a dummy tensor of shape (1, 3) through the module and prints the output values? I want to make sure the addition of the positional encoding is happening correctly."

---



### Implementation for this step:

For a Decoder-only Transformer (like GPT), your "start" is actually the **Embedding Layer** and the **Positional Encoding**.

------

### 1. The Code: Embedding and Positional Encoding

In a from-scratch implementation (using PyTorch style), here is how you prepare your initial representation.

Python

```
import torch
import torch.nn as nn
import math

class TransformerInput(nn.Module):
    def __init__(self, vocab_size, d_model, max_len=5000):
        super().__init__()
        # 1. Word Embedding Layer: Maps token IDs to vectors
        self.embedding = nn.Embedding(vocab_size, d_model)
        
        # 2. Positional Encoding: A fixed buffer of sine/cosine values
        pe = torch.zeros(max_len, d_model)
        position = torch.arange(0, max_len, dtype=torch.float).unsqueeze(1)
        div_term = torch.exp(torch.arange(0, d_model, 2).float() * (-math.log(10000.0) / d_model))
        
        pe[:, 0::2] = torch.sin(position * div_term)
        pe[:, 1::2] = torch.cos(position * div_term)
        
        # register_buffer ensures pe is moved to GPU with the model but not trained
        self.register_buffer('pe', pe.unsqueeze(0))

    def forward(self, x):
        # x shape: (batch_size, seq_len)
        # Add word embeddings and positional encodings
        x = self.embedding(x) * math.sqrt(x.size(-1)) # Scaling for stability
        x = x + self.pe[:, :x.size(1)]
        return x
```

### 2. Code Explanation

- **`nn.Embedding`**: Think of this as a huge lookup table. If your vocabulary size is 50,000 and `d_model` is 512, this is a $50,000 \times 512$ matrix. When you pass in a word ID, it pulls out that specific row.
- **`div_term`**: This creates the frequencies for the sine and cosine waves. It ensures that each dimension of the embedding has a different "wavelength," allowing the model to distinguish between position 1 and position 2.
- **`register_buffer`**: Since positional encoding is a mathematical formula and not a parameter the model needs to "learn" via gradients, we register it as a buffer.
- **`math.sqrt(d_model)`**: We multiply the embeddings by the square root of the dimension. This makes the embeddings larger in magnitude than the positional encodings, preventing the position signal from overwhelming the semantic meaning.

------

### 3. "Vibe Coding" Prompts

If you are using an LLM (like Cursor, Claude, or ChatGPT) to help you build this, you want to be specific about the shapes and the logic. Here are the prompts to get this specific part done:

**Prompt 1 (The Embedding):**

> "Write a PyTorch class for the input layer of a Decoder-only Transformer. I need a standard word embedding layer that takes a vocabulary size of 50257 and a d_model of 768. Make sure to scale the embeddings by the square root of d_model in the forward pass."

**Prompt 2 (The Positional Encoding):**

> "Add a sinusoidal Positional Encoding to my Transformer input class. It should support a max sequence length of 1024. Use register_buffer so it's not a trainable parameter. The forward pass should add the encoding to the word embeddings based on the current sequence length."

**Prompt 3 (The 'Vibe' Check):**

> "I'm building a GPT-style model from scratch. Can you create a module that handles the initial token-to-vector transformation, including both learned embeddings and fixed sine/cosine positional encodings? Ensure the output shape is (batch, seq_len, d_model)."

------

### 4. Custom Embedding Layer

To implement your own embedding layer from scratch, you essentially need to manage a **weight matrix** manually. Instead of letting `nn.Embedding` handle the lookup, you will create a parameter and use **tensor indexing** to grab the correct rows.

Here is how you build it and how to prompt an AI to help you refine it.

------

#### 1. The Code: Custom Embedding Layer

This implementation replaces `nn.Embedding` by using a raw `nn.Parameter`.

Python

```
import torch
import torch.nn as nn

class MyCustomEmbedding(nn.Module):
    def __init__(self, vocab_size, d_model):
        super().__init__()
        # Initialize the 'Library' of vectors with random values
        # We divide by d_model to keep the initial variance small
        self.weights = nn.Parameter(torch.randn(vocab_size, d_model) * 0.01)
        
    def forward(self, x):
        """
        x: Tensor of token IDs with shape (batch_size, seq_len)
        """
        # Manual lookup: x acts as an index into the rows of our weight matrix
        # This is equivalent to: [self.weights[token_id] for token_id in x]
        embeddings = self.weights[x] 
        
        return embeddings
```

------

#### 2. "Vibe Coding" Prompts

Since you are likely using an AI coding assistant to iterate, use these prompts to ensure the implementation is robust.

**The "Build It" Prompt:**

> "I want to implement a manual Embedding layer in PyTorch without using `nn.Embedding`. Create a class that initializes a `nn.Parameter` matrix of shape (vocab_size, d_model) and uses tensor indexing in the forward pass to retrieve vectors. Use a small standard deviation for weight initialization."

**The "Efficiency" Prompt:**

> "Rewrite my custom embedding layer to use `torch.gather` or simple indexing. Also, add a 'padding_idx' functionality so that the vector at index 0 always remains a vector of zeros and doesn't get updated during training."

**The "Verification" Prompt:**

> "I have a custom embedding class and a standard `nn.Embedding`. Write a test script that initializes both with the same weights, passes the same input tensor through both, and asserts that the outputs are identical using `torch.allclose`."

------

#### 3. Critical Tips for Implementation

#### **Weight Initialization is Key**

If you initialize your weights too large, your model will struggle to converge. Standard practice is to use **Xavier/Glorot Initialization** or a small normal distribution.

- **Tip:** Use `torch.randn(vocab_size, d_model) * (d_model ** -0.5)` to keep values stable.

#### **Handling the "Padding" Token**

In real datasets, sentences have different lengths. We usually pad short sentences with `0`. You don't want the model to learn a "meaning" for the number zero.

- **Tip:** In your `forward` pass, you can manually zero out the first row of your weights every time, or use a mask.

#### **Memory vs. Speed**

Using `self.weights[x]` is very fast in PyTorch because it's optimized at the C++ level. However, if your vocabulary is massive (e.g., 100k+ words), this matrix will take up a lot of VRAM.

- **Tip:** Ensure your `d_model` is a power of 2 (like 128, 256, 512) for better GPU alignment.

------



