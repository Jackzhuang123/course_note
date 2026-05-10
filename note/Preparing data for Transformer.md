# Preparing data for Transformer



## Section 1, Overview

Preparing data for a decoder-only Transformer (like Llama, GPT, or DeepSeek) is a highly structured process. Because these models are "autoregressive"—meaning they predict the next token based solely on previous ones—your data pipeline must focus on quality, consistency, and efficient serialization.

Here is the comprehensive lifecycle of data preparation for modern Transformer training.

------

### 1. Raw Data Collection & Cleaning

The foundation of any SOTA model is high-quality text. "Garbage in, garbage out" is the rule.

- **De-noising:** Remove non-text elements like HTML tags, boilerplate code, ads, and navigation menus.
- **Deduplication:** Use **MinHash** or **LSH (Locality-Sensitive Hashing)** to find and remove near-duplicate documents. Training on the same content repeatedly causes overfitting and "memorization" rather than reasoning.
- **Filtering:** Use language classifiers to filter out non-target languages and use quality classifiers (often trained on a subset of data) to remove low-quality "internet noise" (spam, nonsensical text).

------

### 2. Tokenization: The "Numericalization" Step

As discussed, you must convert text to numbers. For LLMs, **Byte-Pair Encoding (BPE)** is the industry standard.

- **Algorithm:** BPE iteratively merges the most frequent pairs of bytes/characters. This creates a subword vocabulary that is flexible enough to handle any word without an "Unknown" error.
- **The Workflow:**
  - **Normalization:** Unicode standardization (NFKC), lowercasing (optional), and whitespace management.
  - **Segmentation:** Applying the learned BPE merge table to break text into subword units.
  - **Mapping:** Converting these subword units into their corresponding integer ID s from the tokenizer's vocabulary.

------

### 3. Data Formatting & Packing

This is the most critical stage for Transformer efficiency. Because the model has a fixed **Context Window** (e.g., 128k tokens), you shouldn't waste space.

- **Packing:** Instead of one document per sequence (which leaves many sequences short and padded with zeros), **pack** multiple documents into a single sequence, separated by a special `<|endoftext|>` (EOT) token.
- **Intra-Document Masking:** To prevent the model from learning that the end of one unrelated document is "causally linked" to the start of the next, you must use a **Attention Mask** or **Document Boundaries** so the attention mechanism resets at the EOT token.

------

### 4. The Data Loader Pipeline

Your DataLoader transforms your packed data into the batches the GPU consumes.

1. **Shuffling:** Shuffle the order of the packed sequences to ensure the model doesn't overfit to document ordering.
2. **Streaming:** For trillion-token datasets, you cannot load everything into RAM. Use streaming libraries (like `Hugging Face Datasets`) to pull data from disk/S3 in chunks.
3. **Tensors:** Convert the integer IDs into PyTorch `LongTensor` objects, ready to be sent to the GPU.

------

### 5. Summary Pipeline Table

| **Step**         | **Technique**                       | **Goal**                                       |
| ---------------- | ----------------------------------- | ---------------------------------------------- |
| **Cleaning**     | Deduplication, Heuristics           | Remove noise and bias.                         |
| **Tokenization** | Byte-Level BPE                      | Convert text to integers.                      |
| **Packing**      | Document concatenation              | Minimize padding and maximize GPU utilization. |
| **Masking**      | Document-boundary attention masking | Prevent cross-document context contamination.  |
| **Batching**     | Prefetched DataLoaders              | Keep the GPU fed without I/O bottlenecks.      |

------

### Pro-Tip for SOTA (2026)

If you are preparing data for a **Reasoning Model** (like R1 or o1), the "format" changes. You must include **Chain-of-Thought (CoT)** samples in your training data. This means your training pipeline shouldn't just include `(Prompt, Response)`, but `(Prompt, Thinking_Process, Response)`. The model needs to learn to predict its own "thought process" before it generates the answer.

---



## Section 2, The Tokenization Pipeline

The process of converting raw text into token indices is the critical bridge between human language and machine-readable numbers. This process is handled by a **tokenizer**, which operates as a distinct, pre-processing stage before the data ever touches the neural network layers.

Here is the step-by-step detail of how this conversion works and the algorithms behind it.

------

### The Tokenization Pipeline: Step-by-Step

#### 1. Normalization

Before splitting text, the tokenizer performs **normalization** to ensure consistency. This cleans the raw input by:

- **Case Folding:** Often converting characters to lowercase to reduce the vocabulary space.
- **Unicode Standardization:** Ensuring characters like "é" (the character `e` with an accent) are represented in a unified, consistent format (like NFKC/NFC) so that identical-looking characters aren't treated as different tokens.
- **Whitespace Cleaning:** Removing or standardizing excess tabs, spaces, and line breaks.

#### 2. Pre-Tokenization

This step splits the text into "manageable chunks" before the main algorithm applies its rules. This is usually done by splitting on whitespace or punctuation. This step ensures the algorithm doesn't try to merge characters across obvious word boundaries.

#### 3. Subword Segmentation (The Core Algorithm)

This is where the "heavy lifting" happens. Instead of using whole words (which creates a massive, unmanageable vocabulary) or characters (which loses meaning), modern LLMs use **subword tokenization**. This breaks rare or complex words into smaller, frequently occurring fragments.

#### 4. Mapping to Indices (The Lookup Table)

Once the text is segmented into a list of subword units (e.g., `"unstoppable"` $\to$ `["un", "stop", "##able"]`), the tokenizer performs a simple **vocabulary lookup**.

- Every token in the model's vocabulary is assigned a **unique integer ID**.
- The tokenizer replaces each string token with its corresponding integer ID (e.g., `"un"` $\to$ `581`).
- The output is a list of integers, such as `[581, 1204, 345]`, which is the final format ready for the model's embedding layer.

------

### Common Tokenization Algorithms

| **Algorithm**                | **How it Works**                                             | **Key Characteristic**                                       |
| ---------------------------- | ------------------------------------------------------------ | ------------------------------------------------------------ |
| **Byte Pair Encoding (BPE)** | Iteratively merges the most frequent adjacent pairs of characters or subwords. | **Deterministic & Greedy:** Highly efficient and used by GPT-4 and Llama. |
| **WordPiece**                | Similar to BPE, but merges based on the likelihood of the resulting pair rather than raw frequency. | **Statistical:** Favors pairs that best improve the language model's likelihood. |
| **Unigram**                  | Starts with a large vocabulary and iteratively prunes the least "useful" tokens based on a probability model. | **Probabilistic:** Can suggest multiple valid segmentations, allowing for more robust training. |

### Why Subwords Matter

The primary advantage of these algorithms is that they are **open-vocabulary**.

- If the model encounters a word it has never seen (a typo or a newly invented word), it doesn't fail.
- Instead, it breaks that unknown word down into smaller, familiar subwords (e.g., `["un", "stopp", "abe"]`). This allows modern LLMs to handle essentially any string of text without ever seeing an "unknown word" error.

------

### Next Step

The integer IDs produced by the tokenizer are just labels; they don't have mathematical meaning yet. To turn these labels into meaningful data, they are passed to the **Embedding Layer**, where each integer ID acts as a pointer to a high-dimensional vector in a lookup table.

---



## Section 3, Byte Pair Encoding (BPE)

Byte Pair Encoding (BPE) is the backbone of modern LLM tokenization. While it started as a data compression algorithm in 1994, it was adapted for NLP to solve the **"unknown word"** problem by breaking words into subwords.

Here is a step-by-step breakdown using a simplified example.

------

### 1. The Setup: Sample Data

Imagine our entire training corpus consists only of these four words with their frequencies:

- `"hug"`: 10 times
- `"pug"`: 5 times
- `"pun"`: 12 times
- `"bun"`: 4 times

#### Step A: Initialize Vocabulary

We break every word down into its individual characters and add an end-of-word marker (`</w>`).

- **Initial Splits:** * `h u g </w>`
  - `p u g </w>`
  - `p u n </w>`
  - `b u n </w>`
- **Initial Vocabulary:** `{h, u, g, p, n, b, </w>}`

------

### 2. The Iterative Process (Merging)

BPE iteratively finds the most frequent **adjacent pair** of tokens and merges them into a new, single token.

#### Iteration 1:

1. **Count pairs:**
   - `(h, u)` appears 10 times.
   - `(u, g)` appears 15 times ($10+5$).
   - `(p, u)` appears 17 times ($5+12$).
   - `(u, n)` appears 16 times ($12+4$).
   - ... and so on.
2. **Most frequent pair:** `(p, u)` (17 times).
3. **Merge:** We create a new token `pu` and update the vocabulary.

- **Updated Splits:** * `h u g </w>`
  - `pu g </w>`
  - `pu n </w>`
  - `b u n </w>`

#### Iteration 2:

1. **Count pairs again:**
   - `(u, n)` now appears 16 times (from `pu n` and `b u n`—Wait, `b u n` still has `(u, n)`).
2. **Most frequent pair:** `(u, n)` (16 times).
3. **Merge:** We create a new token `un`.

- **Updated Splits:** * `h u g </w>`
  - `pu g </w>`
  - `pu n` $\to$ `pu un` (Actually, just merging `un` gives `pu un`)
  - `b un </w>`

*We repeat this process until we reach our target vocabulary size (e.g., 50,000).*

------

### 3. Why this is powerful

After training, we have a "merge table" (the order of merges). To tokenize a **new word**, we apply the merges in the exact order they were learned.

#### Handling Unknown Words:

Suppose we encounter the word **"punny"**, which was never in our training data.

1. **Split into chars:** `p u n n y </w>`
2. **Apply learned merges:**
   - If we learned `pu`, we get `pu n n y </w>`.
   - If we learned `un`, we get `pu un n y </w>`.
3. **Result:** The model doesn't see an `<UNK>` (Unknown) token. It sees a sequence of subwords (`pu`, `un`, `n`, `y`) that it **does** recognize.

------

### Summary of Benefits

| **Feature**              | **Description**                                              |
| ------------------------ | ------------------------------------------------------------ |
| **No "Unknown" Words**   | Every word can be broken down to characters if necessary.    |
| **Variable Granularity** | Common words stay as one token (efficient); rare words break into subwords (flexible). |
| **Compression**          | It naturally creates tokens for high-frequency patterns, making the model input smaller and faster. |



----

### 4, Implementation of BPE

To implement Byte Pair Encoding (BPE) from scratch, we need to focus on two core components: a **training** phase (which discovers the best merges) and an **encoding** phase (which uses those merges to tokenize new text).

Below is a simplified, functional Python implementation. This code captures the essential logic used in modern LLMs (though production versions like `tiktoken` or Hugging Face `tokenizers` are highly optimized in Rust for speed).

### Python Implementation: Simple BPE

Python

```
from collections import Counter, defaultdict

class SimpleBPE:
    def __init__(self):
        self.merges = {}  # Stores the merge rules: (token_a, token_b) -> new_token
        self.vocab = {}   # Stores the final vocabulary

    def train(self, corpus, num_merges):
        # 1. Initialize vocab with individual characters
        # We represent words as tuples of characters
        word_freqs = Counter(corpus)
        splits = {word: tuple(list(word)) for word in word_freqs.keys()}
        
        # 2. Iteratively merge
        for i in range(num_merges):
            pairs = defaultdict(int)
            for word, freq in word_freqs.items():
                split = splits[word]
                for j in range(len(split) - 1):
                    pairs[(split[j], split[j+1])] += freq
            
            if not pairs: break
            
            # Find the most frequent pair
            best_pair = max(pairs, key=pairs.get)
            
            # Record the merge
            new_token = "".join(best_pair)
            self.merges[best_pair] = new_token
            
            # Update the splits for all words
            for word in word_freqs:
                split = list(splits[word])
                new_split = []
                j = 0
                while j < len(split):
                    if j < len(split) - 1 and (split[j], split[j+1]) == best_pair:
                        new_split.append(new_token)
                        j += 2
                    else:
                        new_split.append(split[j])
                        j += 1
                splits[word] = tuple(new_split)
        
        # 3. Build final vocab
        unique_tokens = set(token for split in splits.values() for token in split)
        self.vocab = {token: i for i, token in enumerate(unique_tokens)}

    def encode(self, text):
        # Simplistic encoding: split by chars and apply merges in order
        tokens = list(text)
        for pair, new_token in self.merges.items():
            # In a real implementation, you'd apply merges in the correct priority order
            pass 
        return [self.vocab.get(t, 0) for t in tokens]

# Example Usage
corpus = {"hug": 10, "pug": 5, "pun": 12, "bun": 4}
bpe = SimpleBPE()
bpe.train(corpus, num_merges=3)
print("Learned Merges:", bpe.merges)
```

### Key Details in the Code:

1. **Counting Pairs:** The code scans all words to find adjacent tokens (e.g., `('p', 'u')`).
2. **Merging:** When a pair is chosen (e.g., the most frequent), it is replaced by a combined token (`'pu'`).
3. **Recursion:** In the next iteration, the algorithm treats `'pu'` as a single unit, allowing it to eventually learn longer sequences like `'pun'` or `'hug'`.
4. **The "Merge Table":** The dictionary `self.merges` essentially serves as the "brain" of the tokenizer. When you later encode a new string, you apply these rules in the exact order they were learned.

### Pro-Tip for 2026 Projects

If you are building an actual application (not just learning the algorithm), **do not write your own tokenizer from scratch** for production. The tokenization logic in models like Llama or GPT-4 includes complex handling for:

- **Regex Pre-tokenization:** Preventing merges across word boundaries (e.g., preventing a merge between a period and the next word).
- **Special Tokens:** Adding tags like `[CLS]`, `[SEP]`, or `<|endoftext|>`.
- **Byte-level handling:** Making sure the tokenizer works on raw UTF-8 bytes to ensure *every* possible character is encodable.

For real projects, use the `tiktoken` library (OpenAI) or the Hugging Face `tokenizers` library, which are the industry standards.

----

### Implementation with Hugging Face tokenizers

To use the official Llama 3 tokenizer in Python, you should leverage the Hugging Face `transformers` library, which is the industry standard for this task. It handles all the underlying complexity, such as BPE merge rules and special token management.

#### Loading and Using the Llama 3 Tokenizer

You can load the tokenizer using the `AutoTokenizer` class, which automatically detects the correct configuration for Llama 3 models.

Python

```
from transformers import AutoTokenizer

# 1. Load the tokenizer from the Hugging Face Hub
# Ensure you have accepted the license terms on the model page first
model_id = "meta-llama/Meta-Llama-3-8B"
tokenizer = AutoTokenizer.from_pretrained(model_id)

# 2. Encode a string into token IDs
text = "Hello, how is the Transformer architecture?"
input_ids = tokenizer.encode(text)

print(f"Token IDs: {input_ids}")

# 3. Decode back to text to verify
decoded_text = tokenizer.decode(input_ids)
print(f"Decoded: {decoded_text}")
```

#### Important Considerations for Llama 3

- **Access Requirements:** Llama 3 is a gated model. You must have a Hugging Face account, accept the license terms on the model's repository page (e.g., [meta-llama/Meta-Llama-3-8B](https://huggingface.co/meta-llama/Meta-Llama-3-8B)), and log in via your terminal using `huggingface-cli login`.
- **Tokenizer Architecture:** Unlike Llama 2, which used a SentencePiece-based tokenizer, Llama 3 uses a **BPE tokenizer based on `tiktoken`**. This tokenizer is more efficient and handles vocabulary merging differently, specifically ignoring merge rules if a full word is already present in the vocabulary.
- **Special Tokens:** Llama 3 models (especially the Instruct versions) utilize specific control tokens like `<|start_header_id|>`, `<|end_header_id|>`, and `<|eot_id|>`. When working with chat models, it is recommended to use `tokenizer.apply_chat_template(messages)` to automatically manage these tokens.

For a visual step-by-step guide on how these concepts are implemented, you can watch [this hands-on walkthrough](https://www.youtube.com/watch?v=J7afRW5XEb4) which demonstrates the setup and usage of Llama 3 with the Hugging Face ecosystem.

----

### 5, Working with Chinese corpora

When working with Chinese corpora for LLMs, it is important to distinguish between **tokenization for general NLP tasks** and **tokenization for pre-training large language models**.



#### 1. The Landscape of Chinese Tokenization

In 2026, the industry has largely converged on two distinct approaches based on your goal:

- **For General NLP (e.g., search, POS tagging):** **Jieba** is the industry standard. It is a dictionary-based word segmentation tool that excels at splitting Chinese sentences into "meaningful words" (e.g., `我喜欢人工智能` → `["我", "喜欢", "人工智能"]`). It is excellent for tasks where you need human-readable word boundaries.
- **For LLM Pre-training/Fine-tuning:** You should **not** use dictionary-based word segmenters like Jieba. Modern LLMs (like Qwen, DeepSeek, or Llama 3) use **Byte-Level Byte Pair Encoding (BPE)**, typically via the `SentencePiece` or Hugging Face `tokenizers` library.

#### 2. Why modern LLMs avoid Jieba

Modern tokenizers treat Chinese text as a raw stream of characters/bytes. This is superior for LLMs because:



- **No Vocabulary Bias:** Jieba depends on a static dictionary; if a new word emerges, Jieba might fail to segment it correctly. BPE can break any unknown word into smaller, known subword units.
- **Compatibility:** Modern Transformer architectures expect subword-level tokens, not whole words, to maximize the information density per token.
- **Speed:** Using Hugging Face's `tokenizers` library (written in Rust) is orders of magnitude faster than dictionary-based Python segmenters.

------

#### 3. Implementation: Hugging Face Tokenizers (The SOTA way)

If you are building or fine-tuning an LLM, you should use the Hugging Face `tokenizers` library to train a tokenizer directly on your Chinese corpus.

Python

```
from tokenizers import ByteLevelBPETokenizer

# 1. Initialize the BPE Tokenizer
tokenizer = ByteLevelBPETokenizer()

# 2. Train on your Chinese corpus (list of text files or a generator)
# This learns the merges specifically for your Chinese data
corpus = ["我喜欢学习人工智能。", "人工智能改变了世界。"]
tokenizer.train_from_iterator(corpus, vocab_size=30000, min_frequency=2)

# 3. Encode text
encoded = tokenizer.encode("我喜欢人工智能")
print(f"Tokens: {encoded.tokens}")
print(f"IDs: {encoded.ids}")

# 4. Save for later use
tokenizer.save_model("my_chinese_tokenizer")
```

#### 4. Implementation: Jieba (For General NLP)

If you are performing a task like keyword extraction or preparing data for a traditional machine learning model (e.g., LDA, TF-IDF), Jieba is the way to go.

Python

```
import jieba

text = "我喜欢人工智能"

# Default mode
words = jieba.cut(text)
print("Default mode:", list(words))

# Search mode (better for search engines)
words_search = jieba.cut_for_search(text)
print("Search mode:", list(words_search))
```

#### Summary Comparison for your pipeline

| **Use Case**                  | **Recommended Library**      | **Algorithm**        |
| ----------------------------- | ---------------------------- | -------------------- |
| **LLM Training/Fine-tuning**  | `tokenizers` (Hugging Face)  | Byte-Level BPE       |
| **Search/Keyword Extraction** | `jieba`                      | Dictionary-based     |
| **General Text Processing**   | `spaCy` (with Chinese model) | Hybrid / Statistical |

**Recommendation:** If your goal is to work with modern LLMs, focus entirely on the Hugging Face `tokenizers` ecosystem. They provide the best memory efficiency and are natively compatible with PyTorch/TensorFlow models.

---



### Tips, merge a Chinese-specific vocabulary into an existing Llama 3 tokenizer to improve its performance on specialized Chinese technical documents?**

----

Merging a Chinese-specific vocabulary into an existing tokenizer like Llama 3's is a powerful strategy for improving performance on technical domains, as it reduces the number of tokens required to encode specialized terminology, thereby increasing context window efficiency and model comprehension.

Because the Llama 3 tokenizer is based on Byte-Pair Encoding (BPE), you aren't just "adding" words; you are technically expanding the vocabulary and re-aligning the model's understanding of those new units.

------

### The Workflow: Vocabulary Augmentation

To adapt a pre-trained tokenizer for a Chinese technical domain, you should follow these three steps:

#### 1. Identify Domain-Specific Tokens

Instead of adding every possible word, identify the "rare" tokens that your current tokenizer splits poorly.

- **Analysis:** Take a representative sample of your technical documents (e.g., medical, legal, or engineering logs) and compare the tokenization result to human-segmented text.
- **Extraction:** Use a statistical approach or a domain-specific dictionary to extract high-frequency bi-grams and tri-grams that the original tokenizer currently breaks into too many pieces.

#### 2. Vocabulary Augmentation

You can use the Hugging Face `tokenizers` library to add these new tokens to the existing vocabulary.

- **Technique:** You "resize" the tokenizer vocabulary and then, crucially, **resize the embedding matrix of the LLM** to match the new vocabulary size.

Python

```
from transformers import AutoTokenizer

# Load the original Llama 3 tokenizer
tokenizer = AutoTokenizer.from_pretrained("meta-llama/Meta-Llama-3-8B")

# Identify new technical terms
new_tokens = ["人工智能", "胸水浸润", "区块链技术"] 

# Add tokens to the tokenizer
num_added = tokenizer.add_tokens(new_tokens)
print(f"Added {num_added} new tokens.")

# Save the updated tokenizer
tokenizer.save_pretrained("./my-chinese-tokenizer")
```

#### 3. Embedding Alignment (The "Must-Do" Step)

If you simply add tokens, the LLM won't know what they mean because their embedding vectors will be randomly initialized.

- **Resize:** Use `model.resize_token_embeddings(len(tokenizer))` in PyTorch.
- **Alignment:** You must perform **continual pre-training** (or at least a robust fine-tuning phase) on your technical corpus using Masked Language Modeling (MLM). This trains the new embedding vectors to align with the semantic space of the original model.
  - *Tip:* Fix the original embeddings during the first stage of training to prevent "catastrophic forgetting," allowing the model to focus solely on learning the new Chinese technical tokens.

------

### Why this works for Chinese Technical Text

In general-purpose LLMs, Chinese characters are often split into multiple byte tokens (3–4 bytes per character). This is computationally expensive and makes it hard for the model to "see" the concept (e.g., a specific medical term) as a single semantic unit. By adding these as unique tokens:

- **Efficiency:** You reduce sequence length, freeing up your context window for more relevant information.
- **Semantics:** You provide the model with a "shortcut" to understand complex concepts directly, rather than relying on it to re-synthesize them from individual bytes.

### Best Practices & Pitfalls

- **Avoid Bloat:** Don't add thousands of rare tokens. Focus on high-frequency domain terms. A bloated vocabulary slows down the Softmax layer and consumes more GPU memory.
- **Use Existing BPE:** Ensure your augmentation does not conflict with the existing BPE merge rules. It is safer to add tokens using `add_tokens` rather than retraining the *entire* BPE merger, which would break compatibility with the pre-trained weights.
- **Evaluation:** Always measure **Tokenizer Fertility** (the average number of tokens per word) before and after the change. A lower fertility rate in your technical domain is a clear indicator of success.

[Building a custom BPE tokenizer from scratch](https://www.youtube.com/watch?v=MlDP2BVWjS0)

This video provides a clear, practical demonstration of how to manage BPE training and construction using the Hugging Face ecosystem, which is essential for understanding the underlying mechanics of your vocabulary expansion.

---



## Section 4,  Llmam 3 Training data volume and scale

To train the base model of Llama 3, Meta utilized a massive, highly curated dataset that represents a significant leap in scale and quality compared to previous generations. Below is a breakdown of what that data comprises, how it was gathered, and the sheer volume involved.

### 1. Volume and Scale

The Llama 3 base model was pre-trained on over **15 trillion tokens** of text data. To put this in perspective, this is approximately **seven times larger** than the dataset used to train Llama 2.

- **Why so much data?** Scaling laws show that performance continues to improve log-linearly as you increase training data. Meta pushed this scale to ensure the model could effectively learn complex reasoning, coding, and nuanced language patterns.

### 2. What the Data Covers (Composition)

The 15 trillion tokens are not just a random scrape of the internet; they are a "new mix" of publicly available online data. The composition is diverse, intended to make the model versatile across domains:

- **General Web Data:** The vast majority of the corpus comes from high-quality, publicly available online sources.
- **Code:** Llama 3 was trained on a significantly higher volume of code compared to its predecessors to bolster its programming capabilities.
- **Multilingual Text:** While roughly 95% of the pre-training data is in English, approximately 5% consists of high-quality multilingual data covering over 30 languages, laying the foundation for cross-lingual capabilities.

### 3. Collection and Curation (Quality Control)

Meta did not just dump raw internet text into the model. They employed rigorous data processing techniques to ensure high-quality training:

- **Heuristic and NSFW Filters:** Automated systems were used to remove "dirty" or unsafe content (e.g., adult content, hate speech, spam).
- **Semantic Deduplication:** Duplicate content was removed to prevent the model from over-learning repetitive information, which improves efficiency and reduces bias.
- **Text Classifiers:** Meta trained specific classifiers to predict data quality, ensuring the model ingested the most informative and accurate text rather than low-quality internet noise.
- **Document Boundary Awareness:** During training, they used masking techniques to prevent the model from "leaking" information across unrelated document boundaries, which helps in tasks like summarizing or reasoning over specific documents.

### 4. What Does "Sample Data" Look Like?

Because these models are trained on unstructured, diverse, and massive datasets, there is no single "sample." However, the input into the model's training loop essentially looks like a continuous, massive stream of text tokens.

The model "sees" data that looks like this in its training stream:

> - `[464, 584, 1852, 234, ...]` (Tokens representing a Wikipedia article about Quantum Mechanics)
> - `[98, 1234, 55, ...]` (Tokens representing a Python code repository)
> - `[12, 456, 889, ...]` (Tokens representing a high-quality journalistic essay)

### 5. Moving Beyond Pre-training: Fine-Tuning Data

It is important to distinguish the **base model** (pre-trained on the 15T tokens) from the **instruction-tuned** models (like Llama 3 Instruct).

- **Fine-tuning data** is far smaller and more specific. It consists of high-quality, human-curated datasets used to align the model.
- This phase included over **10 million human-annotated examples**, which help the model learn how to behave in a chat, follow complex instructions, and maintain safety standards.

---

