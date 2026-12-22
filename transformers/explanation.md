# Transformer

A DL architecture, such powerful that, it can understand input way better and predict next token. There are two block in the architecture, **Encoder** and **Decoder**. 

Specify "generative chat and coding LLMs" (GPT, Claude, Gemini, Qwen, Llama). Other widely used AI models—such as BERT / ModernBERT (search, embeddings, rerankers, classification), T5 / Whisper (encoder–decoder), and YOLOv8 / diffusion models (vision)—still aren't decoder-only.

**Encoder (Bert, all-mini models (used in rag systems to create embedding for chunks))**:
This part of the architecture is used to get embeddings, **contextual embedding** to be specific. They cant predict token after tokens, they are just for understanding data in better way.

**Decoder (gpt, gemini, claude)**:
This part of the architecture is what **generates tokens, predicts tokens one after one**. These actually don't need Encoder to understand input, it uses **self-attention** to understand input and predict tokens. 

All this is to have a basic understanding about the architecture. Now lets have a deep dive.

To just understand the first part of the architecture, we need to understand [word embeddings](/word_embedding). Its nothing but, **understanding words or anything based one some characteristics and each characteristic is called as dimension**, as we explained all this in the past, lets move forward, So the **Encoder creates contextual embeddings, which are passed to Decoder to predict the next token**, in general terms.
> Note: I said "general terms" because, The original 2017 paper (Attention Is All You Need) used two stacks (an Encoder and a Decoder) because it was built for translation (English in $\rightarrow$ French out). Researchers later realized that the Decoder block—which uses **causal self-attention and feed-forward layers**—is a complete Transformer stack on its own. Removing the separate Encoder block didn't stop it from being a Transformer; it just turned it into a Decoder-only Transformer.


