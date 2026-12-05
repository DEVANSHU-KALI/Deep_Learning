# RNN: **R**ecurrent **N**eural **N**etwork

A **Recurrent Neural Network (RNN)** is a deep learning architecture built for **sequential data** (like text, speech, and time-series) that processes inputs one step at a time while maintaining an internal **"memory" (hidden state)**. Unlike standard networks that treat every input independently, an RNN loops the output from the previous step back into the current step—allowing past context to directly influence the current prediction.

## A very simple explanation of rnns:
In rnns, the only thing to understand here is, the looping mechanism, there are states, which store vector, containing what the network learned form that word, and now for each word, the previous state, is also used combinationally, to make sense and understand the meaning better. the summary of what happened in the past is combined with the current state, which why these rnns were working way better in conditions like this.

by this the bottle neck was, as each word is passed at only one time, the time consumption while training was very high. to solve this bottleneck, transformers arrived into the scene, we'll discuss about this later in the learning.

## Why do these exist and why could simple neural networks not work?

Standard feedforward neural networks (ANNs) and CNNs fail on sequential problems because of three major limitations:

1. **Variable Input & Output Lengths:**
   * A standard ANN requires a fixed input size (e.g., exactly 26 features in our churn model). Sentences, audio clips, and stock histories vary in length—one movie review might be 8 words long while another is 250 words long.
2. **No Memory or Order Awareness:**
   * In a standard network, every input is processed in isolation with zero memory of what came before it. Changing word order completely changes meaning (*"Dog bites man"* vs. *"Man bites dog"*), and predicting the next word in *"The clouds are in the ___"* requires remembering earlier words in the sentence.
3. **No Parameter Sharing Across Time Steps:**
   * If you tried to feed a 100-word sentence into a giant ANN by assigning separate input neurons to position 1, position 2, ..., position 100, the network would have to re-learn what the word *"good"* means at every single position instead of sharing the same learned weights across every time step.


## working process:

Let’s trace a **real, concrete RNN forward and backward pass** using a tiny sentiment classification model on the 3-word sentence: **`["not", "very", "good"]` $\rightarrow$ Negative (`0`)**.

To keep the numbers crystal clear without drowning in 300-dimensional matrices, assume:

* **Vocabulary size:** 5 words (`{"not": 0, "very": 1, "good": 2, "bad": 3, "movie": 4}`)
* **Embedding dimension ($d_{\text{emb}}$):** `2` numbers per word
* **Hidden state size ($d_{\text{hid}}$):** `2` hidden neurons inside the RNN cell

### Part 1: Forward Pass (Layer by Layer)

```text
Tokens:  "not" (ID 0)          "very" (ID 1)         "good" (ID 2)
              │                     │                     │
              ▼                     ▼                     ▼
Layer 1: [Embedding]           [Embedding]           [Embedding]
         x₁ = [0.8, -0.5]      x₂ = [0.2, 0.4]       x₃ = [-0.7, 0.9]
              │                     │                     │
              ▼                     ▼                     ▼
Layer 2: h₀=[0,0]─►[RNN Cell]──h₁──►[RNN Cell]──h₂──►[RNN Cell]──► h₃ = [-0.62, 0.41]
                                                                        │
                                                                        ▼
Layer 3:                                                          [Dense + Sigmoid]
                                                                        │
                                                                        ▼
                                                                  ŷ = 0.14 (Negative)

```

#### Layer 1: Tokenization & Embedding Layer (`Embedding(5, 2)`)

Computers cannot multiply words, so the sentence first becomes integer IDs `[0, 1, 2]`, and the Embedding Layer looks up each word's row from a `5 × 2` lookup table:

* $t=1$ (`"not"`): $x_1 = [0.8,\ -0.5]$
* $t=2$ (`"very"`): $x_2 = [0.2,\ 0.4]$
* $t=3$ (`"good"`): $x_3 = [-0.7,\ 0.9]$

#### Layer 2: The Recurrent Layer (`SimpleRNN(units=2)`)

This single layer holds **two shared weight matrices** and a bias vector that stay identical across all 3 time steps:

* **$W_{xh}$ (`2 × 2`):** Transforms the new incoming word embedding $x_t$.
* **$W_{hh}$ (`2 × 2`):** Transforms the previous memory $h_{t-1}$.
* **$b_h$ (`1 × 2`):** Bias vector.

At each time step, the RNN cell executes the exact same formula:


$$h_t = \tanh(x_t W_{xh} + h_{t-1} W_{hh} + b_h)$$

1. **Time Step $t=1$ (`"not"`):**
* Starts with empty memory $h_0 = [0.0,\ 0.0]$.
* Combines $x_1$ (`"not"`) with $h_0$ and applies $\tanh$ (squashing values between `-1` and `+1`).
* **Output $h_1 = [0.55,\ -0.30]$** *(encodes: "negation detected")*.


2. **Time Step $t=2$ (`"very"`):**
* Reuses the **exact same $W_{xh}$ and $W_{hh}$**.
* Mixes $x_2$ (`"very"`) with $h_1 = [0.55,\ -0.30]$.
* **Output $h_2 = [0.68,\ -0.42]$** *(encodes: "strong negation detected")*.


3. **Time Step $t=3$ (`"good"`):**
* Mixes $x_3$ (`"good"`) with $h_2 = [0.68,\ -0.42]$.
* Even though `"good"` normally pushes values positive, adding the strong negation state $h_2$ keeps the hidden state flipped.
* **Output $h_3 = [-0.62,\ 0.41]$** *(encodes: "negated positive = negative sentiment")*.


*(Notice: Because this is a **Many-to-One** classifier, we discard $h_1$ and $h_2$ after they finish passing their memory forward, and send only the final summary vector $h_3$ to the output layer).*

#### Layer 3: Output Classification Layer (`Dense(1, activation='sigmoid')`)

* Takes the final hidden state $h_3 = [-0.62,\ 0.41]$, multiplies by output weights $W_{hy}$ (`2 × 1`) + bias $b_y$, and applies **Sigmoid**:

$$\hat{y} = \sigma(h_3 W_{hy} + b_y) = 0.14$$


* Since $0.14 < 0.5$, the network predicts **Class `0` (Negative)**.

### Part 2: Backpropagation Through Time (BPTT)

Now suppose earlier in training, the model predicted $\hat{y} = 0.72$ (wrongly guessing Positive) when the true label was $y = 0$. How does it update its weights?

In a standard ANN, gradients flow backward through **layers**. In an RNN, when you unroll the loop across $t=1, 2, 3$, it acts like a **3-layer deep network across time**—so gradients must flow backward from $t=3 \rightarrow t=2 \rightarrow t=1$. This is called **Backpropagation Through Time (BPTT)**.

#### Step 1: Compute Loss at the Output

Using Binary Cross-Entropy loss:


$$L = -\big[y \log(\hat{y}) + (1 - y)\log(1 - \hat{y})\big]$$

#### Step 2: Gradients Flow Backward Across Time Steps

1. **Output Layer Gradient ($\frac{\partial L}{\partial W_{hy}}$):**
* Computes how much $W_{hy}$ caused the error at $t=3$ and updates $W_{hy}$.


2. **At Time Step $t=3$ (`"good"`):**
* The error travels into $h_3$, calculating how much $W_{xh}$ (from `"good"`) and $W_{hh}$ (from $h_2$) contributed to the wrong prediction.


3. **Traveling Backward to $t=2$ (`"very"`) and $t=1$ (`"not"`):**
* By the **Chain Rule**, to blame `"not"` at $t=1$ for an error at $t=3$, the gradient has to pass backward through every intermediate hidden state:

$$\frac{\partial L}{\partial h_1} = \frac{\partial L}{\partial h_3} \cdot \frac{\partial h_3}{\partial h_2} \cdot \frac{\partial h_2}{\partial h_1}$$


* Each hop multiplies the gradient by $W_{hh}^T$ and the derivative of $\tanh$ ($1 - \tanh^2(\cdot)$).


4. **Summing Weight Updates (Because Weights Are Shared):**
* Since $W_{xh}$ and $W_{hh}$ were used **three times** (at $t=1$, $t=2$, and $t=3$), the total gradient is the **sum of gradients from all three time steps**:

$$\Delta W_{hh} = \frac{\partial L}{\partial W_{hh}^{(t=3)}} + \frac{\partial L}{\partial W_{hh}^{(t=2)}} + \frac{\partial L}{\partial W_{hh}^{(t=1)}}$$


* Even the **Embedding Layer** receives gradients at the very end—nudging the vector numbers for `"not"`, `"very"`, and `"good"` so similar sentiment words cluster closer together in embedding space.


### Why This Exact Chain Causes Vanishing Gradients

Look at the chain rule equation in Step 3:

* Because the derivative of $\tanh$ is always between **`0` and `1**` (and usually around `0.2–0.5`), if a sentence is **50 words long** instead of 3 words, that chain multiplies `0.3 × 0.3 × ...` **50 times** ($0.3^{50} \approx 7 \times 10^{-27}$).
* By the time the gradient reaches word #1 (`"not"`), it has shrunk to **zero**—so word #1's weights never get updated, which is why vanilla `SimpleRNN` forgets the start of long sentences and why **LSTM / GRU** gates were invented next.


## types of rnn:
There are mainly 3 types or rnns:

### 1. One-to-One (Standard Neural Network)
- Input $\rightarrow$ Output Timing: 1 fixed input $\rightarrow$ 1 single output (no sequence loop across time).- What the "One" Output Means: Depends on the task—binary (Sigmoid), multi-class (Softmax), or continuous number (Linear).
- Examples: Image classification (1 image $\rightarrow$ 1 label like "cat"), tabular customer churn prediction (1 row of features $\rightarrow$ 1 churn probability).

### 2. One-to-Many (Sequence Generation)
- Input $\rightarrow$ Output Timing: 1 single input at $t=1$ $\rightarrow$ a sequence of outputs generated step-by-step ($y_1, y_2, \dots, y_T$), where each generated output feeds back in as the next step's input.
- What the "Many" Outputs Mean: Usually a multi-class classification (Softmax) over a vocabulary at every time step—picking the next word, musical note, or character one by one until an <END> token is predicted.
- Examples:
   - Image Captioning: 1 CNN image feature vector $\rightarrow$ sequence of words ("A man holding a brown dog").
   - Music / Text Generation: 1 starting seed note or prompt word $\rightarrow$ generated melody or sentence.

### 3. Many-to-One (Sequence Classification / Forecasting)
- Input $\rightarrow$ Output Timing: A sequence of inputs ($x_1, x_2, \dots, x_T$) $\rightarrow$ 1 single output produced only at the final step ($t=T$).
- What the "One" Output Means (Always specify the task type):
   - Binary Classification (Dense(1, sigmoid)): Positive vs. Negative movie review, Spam vs. Not Spam email.
   - Multi-Class Classification (Dense(K, softmax)): 1-to-5 star product rating, emotion detection (Happy / Sad / Angry), or next-word prediction from a fixed window of past words.
   - Regression (Dense(1, linear)): Predicting tomorrow's exact closing stock price or temperature from the past 30 days of data.

### 4. Many-to-Many (Sequence-to-Sequence)
- Input $\rightarrow$ Output Timing: A sequence of inputs ($x_1, \dots, x_T$) $\rightarrow$ a sequence of outputs ($y_1, \dots, y_{T'}$). It comes in two distinct variants:
   - Variant A — Synced Many-to-Many ($T = T'$, same length): Produces an output at every single input step as it reads (return_sequences=True in Keras).
      - What Each Output Means: Usually multi-class (Softmax) per step.
      - Examples: Named Entity Recognition (tagging every word as Person, Location, Org, or Other), Part-of-Speech tagging (Noun, Verb, Adjective), frame-by-frame video activity labeling.
   - Variant B — Delayed / Encoder–Decoder Many-to-Many ($T \neq T'$, different lengths): An Encoder RNN reads the entire input sequence into a context vector first, and a Decoder RNN then generates an output sequence of a different length.
      - What Each Output Means: Multi-class (Softmax) over the target vocabulary at each generated step.
      - Examples: Machine translation ("How are you?" [3 words] $\rightarrow$ "మీరు ఎలా ఉన్నారు?" [3 words] or "Comment allez-vous?" [2 words]), text summarization, speech-to-text transcription, chatbots.

### Quick Reference Table for Your GitHub Notes

| Type | Input Steps | Output Steps | Typical Output Activation | Real-World Examples |
| --- | --- | --- | --- | --- |
| **One-to-One** | 1 | 1 | `Sigmoid` / `Softmax` / `Linear` | Image classification, tabular prediction |
| **One-to-Many** | 1 | Many ($T$) | `Softmax` (at every step) | Image captioning, music generation |
| **Many-to-One** | Many ($T$) | 1 (at end) | `Sigmoid` (binary), `Softmax` (multi-class), `Linear` (regression) | Sentiment analysis, 5-star rating, stock price prediction |
| **Many-to-Many (Synced)** | Many ($T$) | Many ($T$) | `Softmax` (at every step) | Named Entity Recognition (NER), POS tagging |
| **Many-to-Many (Encoder–Decoder)** | Many ($T$) | Many ($T'$) | `Softmax` (per generated token) | Language translation, text summarization, Q&A |


## Vanishing and Exploding gradients
These are two different problems in RNNs encountered during the training, lets explore them and also their solutions.

### vanishing gradients:
The **Vanishing Gradient Problem** in RNNs happens when the network tries to learn from long sequences (like a 50-word paragraph) and **forgets words from the beginning of the sentence** during training.

* **Why it happens (Repeated Multiplication):** When unrolled across $T$ time steps, an RNN acts like a $T$-layer deep network reusing the **same recurrent weight matrix ($W_{hh}$)** and activation function (`tanh` or `sigmoid`) at every step. During Backpropagation Through Time (BPTT), gradients must travel backward from the last word to the first word, getting multiplied by $W_{hh}$ and the derivative of `tanh` (which is always $\le 1$) at every single step.
* **The Math Effect:** Multiplying small numbers (< 1) repeatedly causes the gradient to shrink exponentially (e.g., $0.4^{50} \approx 10^{-20} \approx 0$).
* **The Result:** By the time the error signal reaches the early time steps ($t = 1, 2, 3$), the gradient is practically **zero**—so the early weights never update, trapping the RNN in **short-term memory** (it only learns patterns from the last few words).

*(Note: The opposite case—when weights are $> 1$ and repeated multiplication blows the gradient up to `NaN`—is the **Exploding Gradient Problem**, which is easily fixed with **Gradient Clipping**, whereas vanishing gradients required inventing **LSTMs** and **GRUs**).*

