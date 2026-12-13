### BERT (**B**idirectional **E**ncoder **R**epresentations from **T**ransformers)
If you goto the concept of word2vec you can see that, there is a line which explain what is word2vec, and if you remember that, it says that, **word2vec follows a simple rule: "Words that appear in similar sentences must have similar meanings"**.

Now the same power of it is also the **biggest disadvantage of that word2vec model**. now lets understand why did I say that.

lets say there are two sentences:
- He didn't receive **fair** treatment.
- Fun **fair** in new york city this summer.

Now if this both sentences are sent to word2vec, its going to build same embeddings for the same work `fair` even if its meaning is different in both the sentences.

**At this point, to eliminate this problem, google introduced BERT**
- its a Google-developed Transformer encoder model that understands words using both their left and right context. Introduced in 2018, it is mainly used for NLP tasks such as text classification, question answering, and named-entity recognition.

If you have every gone through RAG concepts, you might heard of different embedding models, all those embedding models use the same **BERT-style Transformer encode** under hood.

#### what changes?
- BERT doesn't create embedding just by seeing the word, it understands the context of the sentence which lies on both of the sides of that word. which is why the same word would never have the same embedding even if it appears multiple sentences. 
- In simple words, **BERT creates contextualized embeddings** instead of simple embedding.

#### how does BERT work?
When you pass a 10-word sentence into base BERT, it outputs 10 separate contextualized token vectors (plus a special `[CLS]` classification token at the very start, making 11 vectors of 768 numbers each). To turn that into one single vector for Qdrant, Chroma, or pgvector, RAG models do one of two things:

Use the `[CLS]` Token Vector: BERT automatically prepends a special `[CLS]` token to the beginning of every sentence whose job is to summarize the whole sequence (shape: (768,)).

Mean Pooling (Used by Sentence-BERT / all-MiniLM-L6-v2): Takes the average across all token vectors in the sentence and fine-tunes the BERT encoder on sentence-pair similarity so semantically similar chunks land close together under cosine similarity.

>NOTE: raw base BERT's `[CLS]` vector out of the box isn't great for cosine similarity search until it is fine-tuned with pooling—which is why Nils Reimers created Sentence-BERT (SBERT) in 2019 specifically to turn BERT into the RAG embedding models we use today
