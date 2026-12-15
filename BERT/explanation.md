### BERT (**B**idirectional **E**ncoder **R**epresentations from **T**ransformers)

If you go back to the concept of Word2Vec, it follows one simple rule: **"Words that appear in similar contexts must have similar meanings."**

However, that exact strength is also the **biggest limitation of Word2Vec**. Consider these two sentences:
- He didn't receive **fair** treatment.
- Fun **fair** in New York City this summer.

If both sentences are passed to Word2Vec, it assigns the **exact same static vector** to the word `fair`, even though its meaning is completely different in each sentence.

**To solve this problem, Google introduced BERT (2018):**
- BERT is a Transformer encoder model that reads a word using **both its left and right context simultaneously**, making it useful for text classification, question answering, and named-entity recognition.
- If you have worked with RAG systems, the embedding models used there (such as `all-MiniLM-L6-v2` or `bge`) are built on this exact **BERT-style Transformer encoder** architecture.

#### What Changes?
- BERT does not generate an embedding by looking at a word in isolation; it inspects the surrounding words on both sides before computing that word's vector.
- Because of this, the same word gets **different vectors in different sentences**—known as **contextualized embeddings** (unlike Word2Vec's static embeddings).

#### Special Tokens (`[CLS]` and `[SEP]`) & Input Packing
Before text enters BERT, the tokenizer converts words into vocabulary IDs and adds special markers so the model knows where sentences start and end:
- **`[CLS]` (Classification Token — ID `101`):** Always placed at the **very beginning** of the input. As it passes through BERT's attention layers, it collects summary information from the entire sentence and is used for sentence-level classification tasks.
- **`[SEP]` (Separator Token — ID `102`):** Placed at the **end of a sentence** (or between two sentences in tasks like Question Answering) so BERT knows where one sentence finishes and the next begins.
- **Attention Mask (`1`s and `0`s):** Tells BERT which tokens are real words (`1`) versus empty padding (`0`) added to make all sentences the same length.

#### How Does BERT Output Embeddings?
When you pass a 10-word sentence into base BERT, it outputs **10 separate contextualized token vectors** plus the **`[CLS]` token vector** (11 vectors of 768 numbers each—called `sequence_output`). To turn those into **one single vector** (`pooled_output`) for RAG databases like Qdrant, Chroma, or pgvector, models use one of two methods:
- **Use the `[CLS]` Token Vector:** Uses the summary vector at index `0` (`shape: (768,)`).
- **Mean Pooling (Used by Sentence-BERT / `all-MiniLM-L6-v2`):** Averages all real token vectors in the sentence and fine-tunes the encoder on sentence pairs so similar meanings land close together under cosine similarity.

> **NOTE:** Raw base BERT's `[CLS]` vector out of the box is not well-calibrated for cosine similarity search until it is fine-tuned with pooling—which is why Nils Reimers created **Sentence-BERT (SBERT)** in 2019 to turn BERT into modern RAG embedding models.

#### How Industry Implementation Shifted (Legacy TF Hub $\rightarrow$ Modern Keras 3)
- **Older Workflow (TF 2.x + TensorFlow Hub):** You had to download two separate URLs—an external `tensorflow-text` preprocessing SavedModel (to tokenize strings into `input_word_ids`, `input_mask`, and `input_type_ids`) and a separate BERT encoder SavedModel. Because `tensorflow-text` lacks native Windows wheels for newer Python versions, that legacy setup often breaks locally.
- **Modern Keras 3 Workflow:** Preprocessing is now built **directly inside the model as Layer 1** using `keras.layers.TextVectorization` (or `keras_hub` presets on Linux/Colab). Raw strings go straight into `model.fit()` and pass directly into `Embedding` + `MultiHeadAttention` Transformer blocks without external preprocessing URLs.