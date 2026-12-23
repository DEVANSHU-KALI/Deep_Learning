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


