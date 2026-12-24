# Transformer

A DL architecture, such powerful that, it can understand input way better and predict next token. There are two block in the architecture, **Encoder** and **Decoder**. 

All the major generative chat and coding LLMs we see today (GPT, Claude, Gemini, Qwen, Llama) are built on the *Transformer architecture* using only the **Decoder stack**, not the **Encoder**. However, other widely used AI models rely on different architectures suited to their tasks—such as **Encoder-only models** like BERT / ModernBERT (search, embeddings, rerankers, classification), Encoder–Decoder models like T5 / Whisper (translation, transcription), and non-Transformer / vision architectures like YOLOv8 or diffusion models.

**Encoder (Bert, all-mini models (used in rag systems to create embedding for chunks))**:
This part of the architecture is used to get embeddings, **contextual embedding** to be specific. They aren't built to generate text left-to-right; they use something named as **unmasked (bidirectional) self-attention** (we'll cover this later) to read left and right context together for **contextual embeddings** (e.g., `"bank"` in "river bank" vs. "bank account"), classification, or fill-in-the-blank (Masked Language Modeling).

**Decoder (gpt, gemini, claude)**:
This part of the architecture is what **generates tokens, predicts tokens one after one**. These actually don't need Encoder to understand input, it uses **self-attention** to understand input and predict tokens. 

All this is to have a basic understanding about the architecture. Now lets have a deep dive.

To understand the first part of the architecture, we need to understand **word embeddings—representing words as numbers across many characteristics, where each characteristic is called a dimension**. Unlike *static embeddings (like Word2Vec)*, which give every word one fixed vector, *Transformer embeddings* become contextual once they pass through self-attention. In the classic Encoder–Decoder Transformer (like the 2017 paper), the Encoder builds these contextual embeddings and passes them to the Decoder to predict the next token. (In modern Decoder-only LLMs, the Decoder handles both steps itself using causal self-attention.)
> Note: I said "general terms" because, The original 2017 paper (Attention Is All You Need) used two stacks (an Encoder and a Decoder) because it was built for translation (English in $\rightarrow$ French out). Researchers later realized that the Decoder block—which uses **causal self-attention and feed-forward layers**—is a complete Transformer stack on its own. Removing the separate Encoder block didn't stop it from being a Transformer; it just turned it into a Decoder-only Transformer.\

lets now understand subconcepts of transformer architecture (decoder block only) one by one in a row, which is used by the generative models in this 2026 era. And we will have a practical notebook which will connect each of those together so that we can also have the coding work too.

*Here is the older architecture came in 2017*: 

![transformer architecture from 2017](/images/transformer_architecture.png)

*The current updated architecture*: 

<img src="../images/updated_architecture.png" alt="Modern Decoder-Only Transformer Architecture (2026)" width="400">

## 1. Input (Raw Data → Model-Ready Text)

Before any math or neural network layer runs, raw text has to be collected, cleaned, and formatted. The **Input** looks slightly different depending on whether the model is in **Pre-training** or **Inference (Chat)**.

### A. During Pre-training (How the Model Learns Language)
Frontier models are trained on trillions of tokens of raw text—mostly extracted from massive web crawls (like **Common Crawl** / **FineWeb**), books, code repositories, and Wikipedia.

1. **Extraction & Cleaning:** Raw HTML tags, ads, navigation menus, and boilerplate are stripped out. Low-quality, toxic, or duplicate pages are filtered and deduplicated.
2. **Line & Document Separators:**
   * Inside a document, line breaks are kept as standard newline characters (`\n`).
   * Between two completely different webpages or articles, a special **End-of-Text token** (e.g., `<|endoftext|>`) is inserted. Without it, the model would think the end of a cooking blog flows directly into a Python tutorial.
3. **Sequence Packing (Fixed-Length Blocks):**
   * Transformers train on fixed-length token blocks (e.g., `2,048` or `8,192` tokens).
   * Instead of wasting GPU compute padding short articles with empty space, pipelines concatenate documents end-to-end (separated by `<|endoftext|>`) and slice the continuous stream into exact fixed-length chunks.
4. **Input ($X$) vs. Target ($Y$) Shift:**
   * To teach next-token prediction, every training sequence is simply shifted by **1 token**:
     * **Input ($X$):** `["The", "cat", "sat", "on"]`
     * **Target ($Y$):** `["cat", "sat", "on", "the"]`
   * At every position, the model tries to predict the next token in $Y$.

### B. During Inference (When You Chat with an LLM)
When you type a prompt into a chat app or local `llama.cpp` server, your raw text is **not** sent as-is. The backend wraps it in a **Chat Template** using special role markers so the model knows who is speaking:

```text
<|im_start|>system
You are a helpful assistant.<|im_end|>
<|im_start|>user
Explain transformers.<|im_end|>
<|im_start|>assistant
```

---

## 2. Tokenizer & Embedding Layer (Text → Numbers → Vectors)

Neural networks cannot read strings or characters—they only do matrix math on floating-point numbers. This block sits right after **Input Text** and converts raw text into a numerical tensor through two sequential steps: **Tokenization (BPE)** and **Embedding Lookup**.

### Part A: Tokenization — Byte-Pair Encoding (BPE)

#### Why BPE Instead of Words or Characters?
* **Word-level splitting** fails on typos, rare words, and new terms (creating massive vocabularies and constant `<UNK>` errors).
* **Character-level splitting** keeps the vocabulary tiny, but makes sequences way too long for attention to process efficiently.
* **Byte-Pair Encoding (BPE)** is the middle ground used by modern LLMs: common words stay whole (`"cat"`), while rare or complex words break into meaningful **subwords** (`"Unbelievable"` → `["Un", "believ", "able"]`).

#### How BPE Works
1. Starts from raw UTF-8 bytes/characters so **any** text (code, emojis, other languages, typos) can be represented with zero unknown tokens.
2. Repeatedly merges the most frequent adjacent pairs found during tokenizer training into subword units until it reaches a fixed vocabulary size (typically **128k–152k tokens** in modern models).
3. Maps each subword piece—and each **special control token** like `<|im_start|>`, `<|im_end|>`, or `<|endoftext|>`—to a unique integer **Token ID**.

### Part B: The Embedding Layer (Learnable Lookup Table)

Integer Token IDs (like `198`, `4052`, `921`) are just arbitrary ID numbers—token `4052` is not "bigger" than token `198`. The **Embedding Layer** turns each discrete ID into a rich continuous vector.

* **What it is:** A giant learnable matrix of shape **`[vocab_size, d_model]`** (for example, `152,064 × 3,584` in a 7B model).
* **How it works:** Each Token ID acts as a **row index**. The layer simply fetches that row from the matrix—no multiplication needed, just a direct table lookup.
* **What the numbers mean:** During pre-training, backpropagation adjusts these vectors so tokens with similar meanings or grammatical roles end up close together in vector space.

#### Inside the Embedding Matrix (Where the Float Values Come From)
* **Shape:** `[vocab_size, d_model]` — every row is one token in the vocabulary, and every column is one learned feature/dimension.
* **How the floats are created:** At the start of pre-training, every number in this matrix is initialized **randomly**. During training, **backpropagation updates these floats** just like normal neural network weights so tokens with similar meanings or roles move closer together in vector space.
* **Real-world row size:** In our toy example, each row had `4` floats. In real production models, **each single token row contains `d_model` floats**—for example, **3,584 floats** in Qwen2.5-7B, **4,096 floats** in Llama 3 8B, and **8,192+ floats** in 70B models.

### Why "No Absolute Positional Encoding" Is Added Here (2017 vs. 2026)

* **2017 Original Transformer:** Added fixed sinusoidal positional vectors directly to the token embeddings right at this layer (`Token Embedding + Positional Encoding`).
* **Modern 2026 LLMs:** **Skip positional encoding here.** Pure token embeddings move straight up into Transformer Block #1. Word order is injected later inside the Attention layer using **RoPE (Rotary Positional Embeddings)**, which rotates $Q$ and $K$ vectors to encode relative distances between tokens much better at long contexts.

#### Positional Information: RoPE (Rotary Positional Embeddings)

Because self-attention processes all tokens in parallel, it has no built-in sense of word order—`"dog bit man"` and `"man bit dog"` look identical without positional info.

* **2017 Way (Absolute Positional Encoding):** Added a fixed sine/cosine vector to each token embedding at the very bottom of the model. Struggled when prompts got longer than what the model saw in training.
* **2026 Way (RoPE — Inside Attention):** Instead of adding numbers to the embeddings at the bottom, **RoPE rotates the Query ($Q$) and Key ($K$) vectors** inside every attention layer by an angle proportional to the token's position ($m \cdot \theta$).
  * Position 1 gets rotated by $1\theta$, Position 2 by $2\theta$, Position 10 by $10\theta$.
  * **Why rotation is clever:** When Attention takes the dot product $Q \cdot K^T$, the math automatically depends only on the **angle difference $(m - n)\theta$**—meaning the model directly measures the **relative distance** between two words (e.g., *"3 words apart"*), which scales far better to long context windows (`32K–1M+` tokens).
  * *(Note: RoPE is applied only to $Q$ and $K$, **not** to $V$.)*

### Full End-to-End Example (Inference Stage — Prefill)

Suppose we are in **Inference (Chat)** mode with a tiny toy embedding dimension of **`d_model = 4`** (real models use `3,584` or `4,096`+) and **`batch_size = 1`**.

**1. Raw Input (Formatted with Chat Template)**
```text
"<|im_start|>user\nUnbelievable cat!<|im_end|>\n<|im_start|>assistant\n"
```
↓ Step 1: BPE Splits Text into Subwords & Special Tokens
```text
["<|im_start|>", "user", "\n", "Un", "believ", "able", " cat", "!", "<|im_end|>", "\n", "<|im_start|>", "assistant", "\n"]
(seq_len = 13 tokens)
```
↓ Step 2: Map Each Token to Its Integer Token ID (Illustrative IDs)
```text
[151644, 872, 198, 1802, 54120, 481, 8251, 0, 151645, 198, 151644, 77091, 198]
Shape: [1, 13]   →  [batch_size, seq_len]
```
↓ Step 3: Embedding Matrix Lookup (Fetching Row id for Each Token)
```text
Token ID 151644 ("<|im_start|>")  →  [ 0.12, -0.45,  0.88,  0.03]
Token ID    872 ("user")          →  [-0.31,  0.64, -0.19,  0.52]
Token ID    198 ("\n")            →  [ 0.05,  0.11, -0.02, -0.09]
Token ID   1802 ("Un")            →  [ 0.77, -0.22,  0.41, -0.60]
Token ID  54120 ("believ")        →  [ 0.44,  0.91, -0.35,  0.18]
Token ID    481 ("able")          →  [-0.14,  0.29,  0.67,  0.40]
Token ID   8251 (" cat")          →  [ 0.85, -0.73,  0.15,  0.92]
... (13 rows total, 4 floats per row)
```
↓ Final Output Leaving This Block
```text
Tensor of shape: [1, 13, 4]   →  [batch_size, seq_len, d_model]
```
> !NOTe: Training vs. Inference Difference at This Block:
> Training vs. Inference Difference at This Block:
> - Inference (Prefill): Processes the whole prompt at once ([1, 13, d_model]). On the very next step (Decode Loop), only the 1 newly generated token enters this block ([1, 1] → [1, 1, d_model]), and the embedding matrix stays frozen.
> - Training: Processes a full batch of fixed-length packed sequences in parallel (e.g., [32, 4096] → [32, 4096, d_model]), and the embedding matrix weights are actively updated by backpropagation.

> Next Step in the Architecture: This [batch_size, seq_len, d_model] tensor now enters Transformer Block #1, starting with Pre-Norm: RMSNorm (and branching a copy along the Residual Skip Connection).

### Key Tensor Dimensions & Real-World Production Values

| Term | What It Means | Toy Example | Real-World Production Values |
| :--- | :--- | :--- | :--- |
| **`vocab_size`** | Total unique tokens in the tokenizer (rows in embedding matrix) | `152,000` | **128,256** (Llama 3) · **~151,665** (Qwen2.5-7B) |
| **`d_model`** (`hidden_size`) | Number of floats per token vector (columns in embedding matrix) | `4` | **3,584** (Qwen2.5-7B) · **4,096** (Llama 3 8B) · **8,192+** (70B+) |
| **`seq_len`** | Number of tokens in the current sequence | `13` | **Training:** `4,096–32,768` packed · **Inference:** prompt length (up to `128K–1M` context) |
| **`batch_size`** | Number of sequences processed in parallel | `1` | **Local chat:** `1` · **Cloud serving:** `16–256+` · **Pre-training:** `512–2,048+` |





















## Attention Mechanism (The Core of Transformers) 

Both the Encoder and Decoder rely on the same core formula from *Attention Is All You Need* (2017):

$$\text{Attention}(Q, K, V) = \text{softmax}\left(\frac{QK^T}{\sqrt{d_k}}\right)V$$

Every token is multiplied by three learned weight matrices to produce three vectors:
* **Query ($Q$):** What the current token is looking for.
* **Key ($K$):** What kind of information each token contains (its index/label).
* **Value ($V$):** The actual meaning passed forward when a Query matches a Key.

### Attention Variants (Same Formula, Different Names)
* **Self-Attention vs. Cross-Attention:** Self-attention lets tokens look at *other tokens in the same sequence*. Cross-attention (used in Encoder–Decoder models like translation) lets the Decoder look at the Encoder's output.
* **Multi-Head Attention (MHA):** Runs multiple attention "heads" in parallel so different heads track grammar, pronouns, meaning, etc.
* **Causal Self-Attention / Masked Multi-Head Attention:** Same thing. Blocks tokens from looking *forward* at future tokens (sets future scores to $-\infty$ before softmax).
  * **Encoder (e.g., BERT):** **Unmasked** bidirectional self-attention (sees left + right).
  * **Decoder (e.g., Qwen, GPT, Claude):** **Masked** causal self-attention (sees only itself + past tokens to the left).


