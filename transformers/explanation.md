# Transformers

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

#### How BPE Works (Where Token IDs Come From)
1. **UTF-8 Bytes (Base IDs `0–255`):** Raw text is first converted into UTF-8 bytes (8-bit integers from `0` to `255`), so **any** text (code, emojis, typos, any language) is covered with zero unknown tokens.
2. **Pair Merging (New IDs `256+`):** During tokenizer training, the most frequent adjacent pairs are repeatedly merged into new subword units—creating new Token IDs (`256`, `257`, ...) up to `vocab_size` (~128k–152k).
3. **Special Control Tokens:** The final few IDs at the top of the vocabulary are reserved for control tokens like `<|im_start|>`, `<|im_end|>`, and `<|endoftext|>`.

### Part B: The Embedding Layer (Learnable Lookup Table)

Integer Token IDs (like `198`, `4052`, `921`) are just arbitrary ID numbers—token `4052` is not "bigger" than token `198`. The **Embedding Layer** turns each discrete ID into a rich continuous vector.

* **What it is:** A learnable matrix of shape **`[vocab_size, d_model]`**, where each row is one token in the vocabulary and each column is one learned dimension.
* **How it works:** Each Token ID acts as a **row index**—the layer simply fetches that row directly (no multiplication needed).
* **Where the floats come from:** Initialized **randomly** before pre-training, then updated by **backpropagation** like any other neural network weight so tokens with similar meanings or roles end up close together in vector space.
* **Real-world size & VRAM cost:** Each token row holds **`d_model` floats** (`3,584` in Qwen2.5-7B; `4,096` in Llama 3 8B; `8,192+` in 70B models). Because of its sheer size ($152{,}064 \times 3{,}584 \approx 545\text{M}$ parameters in Qwen2.5-7B), this single table is one of the largest parameter matrices in an LLM—which is why tiny models trained on 4 GB VRAM use a much smaller `vocab_size` and `d_model`.

#### Inside the Embedding Matrix (Where the Float Values Come From)
* **Shape:** `[vocab_size, d_model]` — every row is one token in the vocabulary, and every column is one learned feature/dimension.
* **How the floats are created:** At the start of pre-training, every number in this matrix is initialized **randomly**. During training, **backpropagation updates these floats** just like normal neural network weights so tokens with similar meanings or roles move closer together in vector space.
* **Real-world row size:** In our toy example, each row had `4` floats. In real production models, **each single token row contains `d_model` floats**—for example, **3,584 floats** in Qwen2.5-7B, **4,096 floats** in Llama 3 8B, and **8,192+ floats** in 70B models.

### Why "No Absolute Positional Encoding" Is Added Here (2017 vs. 2026)

* **2017 Original Transformer:** Added fixed sinusoidal positional vectors directly to the token embeddings right at this layer (`Token Embedding + Positional Encoding`).
* **Modern 2026 LLMs:** **Skip positional encoding here.** Pure token embeddings move straight up into Transformer Block #1. Word order is injected later inside the Attention layer using **RoPE (Rotary Positional Embeddings)**, which rotates $Q$ and $K$ vectors to encode relative distances between tokens much better at long contexts.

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
> NOTE: Training vs Inference Difference at This Block:
> - Inference (Prefill): Processes the whole prompt at once ([1, 13, d_model]). On the very next step (Decode Loop), only the 1 newly generated token enters this block ([1, 1] → [1, 1, d_model]), and the embedding matrix stays frozen.
> - Training: Processes a full batch of fixed-length packed sequences in parallel (e.g., [32, 4096] → [32, 4096, d_model]), and the embedding matrix weights are actively updated by backpropagation.

### Key Tensor Dimensions & Real-World Production Values

| Term | What It Means | Example | Real-World Production Values |
| :--- | :--- | :--- | :--- |
| **`vocab_size`** | Total unique tokens in the tokenizer (rows in embedding matrix). The learned matrix the model has internally. when we pass in some tokens, we only get embeddings for those tokens which we passed. so this matrix which the model has call be called as a lookup table | `152,000` | **128,256** (Llama 3) · **~151,665** (Qwen2.5-7B) |
| **`d_model`** (`hidden_size`) | Number of floats per token vector (columns in embedding matrix) | `4` | **3,584** (Qwen2.5-7B) · **4,096** (Llama 3 8B) · **8,192+** (70B+) |
| **`seq_len`** | Number of tokens in the current sequence | `13` | **Training:** `4,096–32,768` packed · **Inference:** prompt length (up to `128K–1M` context) |
| **`batch_size`** | Number of sequences processed in parallel | `1` | **Local chat:** `1` · **Cloud serving:** `16–256+` · **Pre-training:** `512–2,048+` |

> Next Step in the Architecture: This [batch_size, seq_len, d_model] tensor now enters Transformer Block #1, starting with Pre-Norm: RMSNorm (and branching a copy along the Residual Skip Connection).

> checkout explanations.ipynb notebook for some coding understanding of this embedding layer concept. 

---

## 3. Inside the Transformer Block — Pre-Norm (`RMSNorm`) & Residual Connections

Once the `[batch_size, seq_len, d_model]` tensor leaves the Embedding Layer, it enters the **Transformer Block** (repeated $N$ times—e.g., 28 layers in Qwen2.5-7B, 32 in Llama 3 8B, 80+ in 70B models).

Right at the entrance of the block, the tensor splits into **two paths**:
1. **The Main Path:** Passes through **`Pre-Norm: RMSNorm`** and then into the sublayer (Attention or FFN).
2. **The Skip Path (Dashed Arrow):** Carries an untouched copy of the original tensor `x` around the sublayer and adds it back at the **`+`** circle.

$$\text{output} = x + \text{Sublayer}(\text{RMSNorm}(x))$$

### Part A: Why Normalization Is Needed

As a token vector passes through dozens of matrix multiplications (32 to 80+ layers), the numbers inside the vector can easily drift—either **exploding** to massive values (causing `NaN` / overflow) or **vanishing** toward zero (killing learning).

**Normalization** rescales every token's vector back to a clean, predictable scale at every layer so both forward passes and backpropagation stay stable.

### Part B: `RMSNorm` (2026) vs. `LayerNorm` (2017)

* **2017 Original (`LayerNorm`):** For each token vector $x$ (of length `d_model`), it calculated **two** statistics: the **mean** ($\mu$) and the **variance** ($\sigma^2$), subtracted the mean (re-centering), and divided by the standard deviation (re-scaling).
* **Modern 2026 (`RMSNorm` — Root Mean Square Normalization):** Researchers found that **re-centering (subtracting the mean) wasn't actually necessary**—only re-scaling mattered. `RMSNorm` drops the mean calculation completely, making it simpler and **~10–40% faster** on GPUs with the same model quality.

#### The `RMSNorm` Formula
For a single token vector $x = [x_1, x_2, \dots, x_d]$ of length $d = d_{\text{model}}$:

$$\text{RMS}(x) = \sqrt{\frac{1}{d} \sum_{i=1}^{d} x_i^2 + \epsilon}$$

$$\text{RMSNorm}(x) = \frac{x}{\text{RMS}(x)} \odot \gamma$$

* **$\epsilon$ (epsilon, e.g., `1e-6`):** A tiny constant added inside the square root purely to prevent division by zero if a vector is all zeros.
* **$\gamma$ (gamma — Learnable Scale Vector):** A learnable parameter vector of shape `[d_model]` (initialized to all `1.0`s). After normalizing, multiplying element-wise ($\odot$) by $\gamma$ lets the model stretch or shrink specific dimensions if they are more important.
* **Crucial Detail:** Normalization happens **independently for each token** across its `d_model` columns. Token 1's normalization does **not** touch Token 2.

### Part C: Pre-Norm (2026) vs. Post-Norm (2017)

| Style | Formula | Behavior |
| :--- | :--- | :--- |
| **Post-Norm (2017)** | $\text{Norm}(x + \text{Sublayer}(x))$ | Applied norm *after* the `+` addition. Gradients had to pass through normalization at every layer, making deep models unstable without careful learning-rate warmup. |
| **Pre-Norm (2026 Default)** | $x + \text{Sublayer}(\text{RMSNorm}(x))$ | Applies `RMSNorm` *before* Attention and FFN, leaving the residual path completely clean. Allows 80–120+ layer LLMs to train smoothly. |

> [!note] Why Is There a `Final RMSNorm` at the Very Top of the Diagram?
> Because Pre-Norm leaves the main residual stream un-normalized after the final `+` addition of Layer $N$, modern LLMs add one **Final RMSNorm** right before the `Linear Layer (LM Head)` so the logits don't blow up.

### Part D: Residual Connections (The Dashed Arrow + `+` Node)

The dashed arrow looping around Attention (and again around the FFN) into the **`+`** node is a **Residual Connection** (also called a **Skip Connection**).

$$\text{out} = x + \Delta x$$

where $x$ is the original input tensor and $\Delta x = \text{Sublayer}(\text{RMSNorm}(x))$ is the new information computed by Attention or the FFN.

#### Why This Simple Addition Is Essential
1. **The "Gradient Highway" (Backpropagation):** During training, gradients flow straight backward through the `+` addition without shrinking to zero—preventing the **vanishing gradient problem** in deep stacks.
2. **Preserves Token Identity:** Instead of forcing each layer to rebuild a token's meaning from scratch, the residual stream carries the token forward and each layer simply **adds small refinements** ($\Delta x$) on top of it.
3. **Shape Requirement:** Because it is element-wise addition, the input `x` and the sublayer output **must have the exact same shape**: `[batch_size, seq_len, d_model]`.

### Full End-to-End Example (Single Token Vector, `d_model = 4`)

Suppose Token #1 enters Transformer Block #1 with vector `x`:

**1. Input Tensor Entering Block #1**
```text
x = [2.0, -2.0, 2.0, 2.0]     (Shape: [1, 1, 4], ignoring other tokens for clarity)
```
↓ Step 1: Split Into Two Paths
- Skip Path (Dashed Arrow): Keeps an exact copy: `residual = [2.0, -2.0, 2.0, 2.0]`
- Main Path: Sends `x` into `Pre-Norm: RMSNorm`.

↓ Step 2: Compute `RMSNorm(x)` (with $\gamma = [1, 1, 1, 1]$, $\epsilon \approx 0$)
```text
1. Square each element:   [4.0, 4.0, 4.0, 4.0]
2. Mean of squares:       (4 + 4 + 4 + 4) / 4 = 4.0
3. Square root (RMS):     sqrt(4.0) = 2.0
4. Divide x by RMS:       [2.0/2, -2.0/2, 2.0/2, 2.0/2] = [1.0, -1.0, 1.0, 1.0]
5. Multiply by gamma:     [1.0, -1.0, 1.0, 1.0]
```
↓ Step 3: Pass Through Sublayer (e.g., Attention)
```text
Suppose Attention outputs a small refinement:
attn_out = [0.15, 0.30, -0.10, 0.05]
```
↓ Step 4: Residual Addition at the `+` Node (`residual + attn_out`)
```text
output = [2.0, -2.0, 2.0, 2.0] + [0.15, 0.30, -0.10, 0.05]
output = [2.15, -1.70, 1.90, 2.05]
```
↓ Tensor Leaving the + Node
```text
Shape remains unchanged: [batch_size, seq_len, d_model]
```

---

## 4. Grouped-Query Attention (GQA) & RoPE (Where Tokens Communicate)

Up to this point, every token has been processed completely in isolation—`RMSNorm` normalized each row independently without ever looking at neighboring tokens. **Attention** is the *only* mechanism inside a Transformer block where tokens look at each other, share context, and resolve meaning (e.g., figuring out what `"it"` refers to in a sentence).

### Step 1: Projecting into Queries ($Q$), Keys ($K$), and Values ($V$)

The normalized tensor `x` (shape `[batch_size, seq_len, d_model]`) is multiplied by three separate learnable weight matrices—$W_Q$, $W_K$, and $W_V$—to create three representations for every token:

* **Query ($Q$):** *"What information am I looking for?"*
* **Key ($K$):** *"What kind of information do I contain?"* (an index/label)
* **Value ($V$):** *"What actual meaning will I pass forward if someone matches with me?"*

### Step 2: Multi-Head Splitting & Grouped-Query Attention (GQA)

Instead of running one giant attention calculation over all `d_model` dimensions, the model splits `d_model` into multiple smaller parallel **heads** (`head_dim = d_model // n_heads`). Different heads learn different relationships simultaneously (e.g., Head 1 tracks pronouns, Head 2 tracks syntax, Head 3 tracks punctuation).

#### Why 2026 Models Use GQA Instead of 2017 MHA
In 2017 **Multi-Head Attention (MHA)**, every Query head had its own private Key and Value head. At long contexts (`32K–128K` tokens), storing all those $K$ and $V$ heads in GPU VRAM (**KV Cache**) became the #1 memory bottleneck.

| Variant | How $K$ and $V$ Heads Are Structured | Trade-off |
| :--- | :--- | :--- |
| **MHA (2017 Original)** | Every $Q$ head has its own $K$ and $V$ head (`n_kv_heads = n_heads`) | High quality, massive KV Cache VRAM usage. |
| **MQA (Multi-Query)** | All $Q$ heads share **1** single $K$ and $V$ head (`n_kv_heads = 1`) | Tiny KV Cache, noticeable quality drop. |
| **GQA (2026 Default)** | **Groups** of $Q$ heads share a $K/V$ head (e.g., 32 $Q$ heads share 8 $K/V$ heads) | Cuts KV Cache **4×–8×** with almost zero quality loss (Llama 3, Qwen2.5/3, Gemma). |
| **MLA (DeepSeek)** | Compresses $K$ and $V$ into a tiny latent vector before caching | Even smaller KV Cache for ultra-long contexts. |

### Step 3: Positional Information — RoPE (Rotary Positional Embeddings)

Because self-attention processes all tokens in parallel, it has no built-in sense of word order—`"dog bit man"` and `"man bit dog"` look identical without positional info.

* **2017 Way (Absolute Positional Encoding):** Added fixed sine/cosine vectors to token embeddings at the very bottom of the model. Struggled when prompts exceeded training length.
* **2026 Way (RoPE — Inside Attention):** Instead of adding numbers at the bottom, **RoPE rotates the $Q$ and $K$ vectors** inside every attention layer by an angle proportional to each token's position ($m \cdot \theta$).
  * Position 1 is rotated by $1\theta$, Position 2 by $2\theta$, Position 10 by $10\theta$.
  * **Why rotation works:** When Attention takes the dot product $Q \cdot K^T$, the math automatically depends only on the **angle difference $(m - n)\theta$**—directly encoding the **relative distance** between two tokens (e.g., *"3 words apart"*), which scales much better to long context windows.
  * *(Note: RoPE is applied **only** to $Q$ and $K$, **never** to $V$.)*

### Step 4: Causal Scaled Dot-Product Attention

Once $Q$ and $K$ are rotated with RoPE (and $K, V$ heads are repeated to match the number of $Q$ heads), the core attention formula runs:

$$\text{Attention}(Q, K, V) = \text{softmax}\left(\frac{QK^T}{\sqrt{d_k}} + M\right)V$$

1. **Similarity Scores ($QK^T$):** Every token's Query is dot-producted with every token's Key, producing an attention score grid of shape `[seq_len, seq_len]`.
2. **Scaling ($\div \sqrt{d_k}$):** Divides by $\sqrt{\text{head\_dim}}$ so large dot products don't push Softmax into extreme `0`s and `1`s where gradients vanish.
3. **Causal Mask ($+ M$):** Because this is a **Decoder**, a token at position $t$ is **not allowed to cheat by looking at future tokens** ($t+1, t+2, \dots$). All upper-triangle future positions are set to $-\infty$.
4. **Softmax:** Turns each row into probabilities summing to `1.0` (and every $-\infty$ becomes exactly `0.0`).
5. **Weighted Sum ($\times V$):** Multiplies the probabilities by $V$ to blend the relevant past tokens' meanings into a new context-aware vector.

### Step 5: Output Projection ($W_O$)

All heads are concatenated back together from `[batch_size, n_heads, seq_len, head_dim]` into `[batch_size, seq_len, d_model]`, then passed through one final linear layer **$W_O$** so the heads can mix what they each learned before exiting into the `+` residual node.

> [!note] Where the `KV Cache (Inference)` Plugs In
> During the **Inference Decode Loop** (generating 1 token at a time), past tokens' $K$ and $V$ vectors never change because of the causal mask. Instead of recomputing them on every step, the model saves them in **KV Cache** (GPU VRAM) and simply appends the 1 new token's $K$ and $V$ to the cache.

### Full End-to-End Tensor Shape Trace (Toy GQA Example)

Suppose **`batch_size = 1`**, **`seq_len = 4`**, **`d_model = 8`**, **`n_heads = 4`** (Query heads), **`n_kv_heads = 2`** (Key/Value heads), so **`head_dim = 8 / 4 = 2`**.

**1. Normalized Input Entering Attention**
```text
x_norm shape: [1, 4, 8]   →  [batch_size, seq_len, d_model]
```
↓ Step 1: Linear Projections ($W_Q, W_K, W_V$)
```text
Q = W_q(x_norm)  →  [1, 4, 8]   (4 Q heads × 2 head_dim)
K = W_k(x_norm)  →  [1, 4, 4]   (2 KV heads × 2 head_dim — half the size!)
V = W_v(x_norm)  →  [1, 4, 4]   (2 KV heads × 2 head_dim — half the size!)
```
↓ Step 2: Split Into Heads & Transpose to `[batch, heads, seq_len, head_dim]`
```text
Q: [1, 4, 4, 2]
K: [1, 2, 4, 2]
V: [1, 2, 4, 2]
```
↓ Step 3: Apply RoPE to `Q` and `K` (Shapes Unchanged)
```text
Q_rot: [1, 4, 4, 2]
K_rot: [1, 2, 4, 2]
V:     [1, 2, 4, 2]   (untouched)
```
↓ Step 4: Repeat K/V Heads to Match Q Heads (2 KV heads → 4 heads)
```text
K_exp: [1, 4, 4, 2]   (each KV head is shared by 2 Q heads)
V_exp: [1, 4, 4, 2]
```
↓ Step 5: Causal Attention (`softmax((Q @ K^T) / sqrt(2) + mask) @ V`)
```text
Scores (Q @ K^T):  [1, 4, 4, 4]   →  4×4 attention grid per head
After Mask + Softmax: [1, 4, 4, 4]
Multiply by V_exp:    [1, 4, 4, 2]
```
↓ Step 6: Merge Heads & Output Projection ($W_O$)
```text
Merge heads:      [1, 4, 8]
attn_out = W_o(): [1, 4, 8]   →  [batch_size, seq_len, d_model]
```
↓ Exits to the + Residual Node
```txt
x = residual + attn_out   (Shape stays [1, 4, 8])
```

---

## 5. SwiGLU Feed-Forward Network (and MoE)

After the tensor exits **Attention** and adds its first residual connection (`x = x + attn_out`), it passes through the second **`Pre-Norm: RMSNorm`** and enters the **Feed-Forward Network (FFN)**—also called the **MLP (Multi-Layer Perceptron)**.

### What the FFN Actually Does
* **Attention vs. FFN:** Attention is the *communication* step—it mixes information **across different tokens**. The FFN is the *thinking / computation* step—it processes **each token independently** (Token 1 never touches Token 2 here).
* **Where knowledge lives:** In a dense Transformer, roughly **two-thirds (~67%) of all model parameters** live inside the FFN weight matrices. Researchers often describe Attention as *routing* information and the FFN as *storing factual knowledge and complex patterns*.
* **Expand $\rightarrow$ Transform $\rightarrow$ Compress:** The FFN temporarily expands each token vector from `d_model` into a much wider hidden dimension (`d_ff`), applies a non-linear activation so the model can learn complex relationships, and then projects it back down to `d_model` so it can be added to the residual stream.

### SwiGLU (2026 Default) vs. Standard MLP + ReLU (2017)

#### 1. The 2017 Original FFN (2 Matrices + `ReLU`)
The original 2017 Transformer used two linear layers with a simple `ReLU` activation in between, expanding `d_model` by **4×**:

$$\text{FFN}_{2017}(x) = \text{ReLU}(x W_1 + b_1) W_2 + b_2$$

#### 2. The Modern 2026 FFN — `SwiGLU` (3 Matrices + Gating)
Modern LLMs (Llama 3, Qwen2.5/3, Gemma, Mistral) replaced `ReLU` with **SwiGLU** (*Swish-Gated Linear Unit*). Instead of one upward projection, it splits the input into **two parallel paths**—a **Gate** and a **Value (Up)**—multiplies them element-wise, and projects back down:

$$\text{SwiGLU}(x) = \Big(\text{SiLU}(x W_{\text{gate}}) \odot (x W_{\text{up}})\Big) W_{\text{down}}$$

* **$W_{\text{gate}}$ (`d_model` $\rightarrow$ `d_ff`):** Passes through **SiLU / Swish** ($\text{SiLU}(z) = z \cdot \sigma(z)$), a smooth activation that doesn't suffer from "dead neurons" like `ReLU`. It acts as a learned **dimmer switch (gate)** deciding how much of each feature to let through.
* **$W_{\text{up}}$ (`d_model` $\rightarrow$ `d_ff`):** Projects the token into the wider hidden space.
* **Element-wise Multiply ($\odot$):** Applies the gate to the up-projected features.
* **$W_{\text{down}}$ (`d_ff` $\rightarrow$ `d_model`):** Compresses the result back to `d_model`.
* **Why `d_ff` is $\approx \frac{8}{3} d_{\text{model}}$ instead of $4 d_{\text{model}}$:** Because SwiGLU uses **3 matrices** instead of 2, keeping `d_ff = 4 × d_model` would increase parameters by 50%. Scaling `d_ff` to $\frac{2}{3} \times 4 d_{\text{model}} = \frac{8}{3} d_{\text{model}}$ (usually rounded to a GPU-friendly multiple of 256) keeps the total parameter count the same while delivering consistently better accuracy.

### Where Mixture-of-Experts (MoE) Fits In

In your architecture diagram, this box is labeled **`SwiGLU Feed-Forward Network (or MoE Router)`**.

Frontier and high-efficiency models (like **DeepSeek-V3/R1**, **Qwen-MoE**, **Mixtral**, and modern flagship models) keep Attention mostly the same, but **replace the single giant dense SwiGLU block with an MoE layer**:

1. **Multiple Smaller Experts:** Instead of 1 huge SwiGLU network, the layer contains $E$ smaller SwiGLU networks (e.g., 8, 64, or 256 experts).
2. **A Lightweight Router (Gate):** A tiny linear layer looks at each token and picks only the **Top-$k$ experts** (typically top-2 or top-8) best suited for that token.
3. **Weighted Combination:** Only those $k$ experts run for that token, and their outputs are combined.

> [!note] Why MoE Is Everywhere in 2026
> MoE decouples **model knowledge** (total parameters) from **inference speed** (active parameters). A model can have **600B total parameters** of stored knowledge, yet only activate **30B parameters per token**—making it as fast and cheap to run as a much smaller dense model. *(For our small from-scratch PyTorch project, we will use a standard dense **SwiGLU** block.)*

### Full End-to-End Tensor Shape Trace (Toy SwiGLU Example)

Continuing with **`batch_size = 1`**, **`seq_len = 4`**, **`d_model = 8`**, and a SwiGLU hidden size **`d_ff = 24`**:

**1. Normalized Input Entering SwiGLU**
```text
x_norm shape: [1, 4, 8]    →  [batch_size, seq_len, d_model]
```
↓ Step 1: Parallel Gate & Up Projections (`W_gate` and `W_up`)
```text
gate = SiLU(W_gate(x_norm))  →  [1, 4, 24]   (expanded to d_ff)
up   = W_up(x_norm)          →  [1, 4, 24]   (expanded to d_ff)
```
↓ Step 2: Element-Wise Gating (`gate * up`)
```text
hidden = gate * up           →  [1, 4, 24]
```
↓ Step 3: Down Projection (`W_down`)
```text
ffn_out = W_down(hidden)     →  [1, 4, 8]    →  back to [batch_size, seq_len, d_model]
```
↓ Step 4: Second Residual Addition at the Top `+` Node
```text
x = residual + ffn_out       →  [1, 4, 8]
```
This completes 1 full Transformer Block. The `[1, 4, 8]` tensor now repeats this exact loop $N$ times (Layer 2, Layer 3, ..., Layer $N$).

---

## 6. The Output Head — Final `RMSNorm` → `LM Head` → `Softmax`

After the tensor passes through all $N$ stacked **Transformer Blocks**, it exits the repeated block loop with the exact same shape it started with: **`[batch_size, seq_len, d_model]`**.

The **Output Head** is the final stage of the neural network. Its job is to translate those refined internal `d_model` vectors back into **vocabulary scores (logits)** and **probabilities** over every token the model knows.

### Step 1: Final `RMSNorm`
* **Why it is here:** Because modern LLMs use **Pre-Norm**, the main residual stream (`x = x + ffn_out`) was never normalized *after* the final `+` addition of Layer $N$.
* **What it does:** Applies one final `RMSNorm` across `d_model` so the values entering the final linear projection are cleanly scaled and don't blow up the logits.
* **Shape:** Remains `[batch_size, seq_len, d_model]`.

### Step 2: Linear Layer (`LM Head` — Language Modeling Head)
* **What it is:** A giant linear projection matrix of shape **`[d_model, vocab_size]`** (with `bias=False`).
* **What it does:** Multiplies each token's `d_model` vector by this matrix to produce **one raw score (logit) for every single token in the vocabulary**.
  * High positive logit = the model thinks this token is a strong candidate to come next.
  * Negative logit = unlikely candidate.
* **Shape change:** `[batch_size, seq_len, d_model]` $\rightarrow$ **`[batch_size, seq_len, vocab_size]`**.
* **Weight Tying (Common Optimization):** Notice that the **Embedding Layer** at the bottom has shape `[vocab_size, d_model]`, and the **LM Head** at the top has shape `[d_model, vocab_size]` (the exact transpose). Many small and medium LLMs (e.g., Gemma, Llama 3.2 1B/3B, Qwen2.5-0.5B) **share the exact same weight matrix** between both layers to save hundreds of millions of parameters.

### Step 3: `Softmax` (Logits → Probabilities)
Raw logits can be any real number (e.g., `-4.2`, `0.1`, `9.8`). **Softmax** converts each token's row of `vocab_size` logits into a clean probability distribution where every value is between `0` and `1`, and the entire row sums to **`1.0`**:

$$\text{Softmax}(z_i) = \frac{e^{z_i}}{\sum_{j=1}^{V} e^{z_j}}$$

> [!note] Training vs. Inference at the Output Head
> * **During Training:** We keep **all `seq_len` positions** (`[batch_size, seq_len, vocab_size]`) and pass the **raw logits** directly into PyTorch's `F.cross_entropy(logits, targets)`—which applies Softmax internally for numerical stability. Every position learns to predict the next token in parallel.
> * **During Inference:** We **only care about the very last token's row** (`logits[:, -1, :]`, shape `[batch_size, vocab_size]`), because that is the position predicting the next unseen token.

### Full End-to-End Tensor Shape Trace (Toy Output Head)

Continuing with **`batch_size = 1`**, **`seq_len = 4`** (`"The cat sat down"`), **`d_model = 8`**, and a toy **`vocab_size = 50`**:

**1. Tensor Exiting Transformer Block #N**
```text
x shape: [1, 4, 8]   →  [batch_size, seq_len, d_model]
```
↓ Step 1: Final `RMSNorm(x)`
```text
x_norm shape: [1, 4, 8]
```
↓ Step 2: Linear Projection (`LM Head: 8 → 50`)
```text
logits shape: [1, 4, 50]   →  [batch_size, seq_len, vocab_size]
```
↓ Step 3: Slice Last Token (Inference Only) & Apply `Softmax`
```text
last_logits = logits[:, -1, :]   →  [1, 50]  (e.g., [..., 8.2, ..., 6.1, ..., -2.4])
probs = softmax(last_logits)     →  [1, 50]  (e.g., [..., 0.72, ..., 0.18, ..., 0.0001])
                                    (All 50 probabilities sum to 1.0)
```










#### Positional Information: RoPE (Rotary Positional Embeddings)

Because self-attention processes all tokens in parallel, it has no built-in sense of word order—`"dog bit man"` and `"man bit dog"` look identical without positional info.

* **2017 Way (Absolute Positional Encoding):** Added a fixed sine/cosine vector to each token embedding at the very bottom of the model. Struggled when prompts got longer than what the model saw in training.
* **2026 Way (RoPE — Inside Attention):** Instead of adding numbers to the embeddings at the bottom, **RoPE rotates the Query ($Q$) and Key ($K$) vectors** inside every attention layer by an angle proportional to the token's position ($m \cdot \theta$).
  * Position 1 gets rotated by $1\theta$, Position 2 by $2\theta$, Position 10 by $10\theta$.
  * **Why rotation is clever:** When Attention takes the dot product $Q \cdot K^T$, the math automatically depends only on the **angle difference $(m - n)\theta$**—meaning the model directly measures the **relative distance** between two words (e.g., *"3 words apart"*), which scales far better to long context windows (`32K–1M+` tokens).
  * *(Note: RoPE is applied only to $Q$ and $K$, **not** to $V$.)*