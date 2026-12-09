# RNN: **R**ecurrent **N**eural **N**etwork

A **Recurrent Neural Network (RNN)** is a deep learning architecture built for **sequential data** (like text, speech, and time-series) that processes inputs one step at a time while maintaining an internal **"memory" (hidden state)**. Unlike standard networks that treat every input independently, an RNN loops the output from the previous step back into the current step—allowing past context to directly influence the current prediction.

## A very simple explanation of rnns:
In rnns, the only thing to understand here is, the looping mechanism, there are states, which store vector, containing what the network learned from that word, and now for each word, the previous state, is also used combinationally, to make sense and understand the meaning better. the summary of what happened in the past is combined with the current state, which why these rnns were working way better in conditions like this.

see this image:![rnn image](/images/rnn_1.png)
- the previous state's data (vector) and the current state vector is used to predict the next step (might be word, classification, review or anything).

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
These are two different problems in RNNs encountered during the training, lets explore them and their solutions.

### vanishing gradients:
The **Vanishing Gradient Problem** in RNNs happens when the network tries to learn from long sequences (like a 50-word paragraph) and **forgets words from the beginning of the sentence** during training.

* **Why it happens (Repeated Multiplication):** When unrolled across $T$ time steps, an RNN acts like a $T$-layer deep network reusing the **same recurrent weight matrix ($W_{hh}$)** and activation function (`tanh` or `sigmoid`) at every step. During Backpropagation Through Time (BPTT), gradients must travel backward from the last word to the first word, getting multiplied by $W_{hh}$ and the derivative of `tanh` (which is always $\le 1$) at every single step.
* **The Math Effect:** Multiplying small numbers (< 1) repeatedly causes the gradient to shrink exponentially (e.g., $0.4^{50} \approx 10^{-20} \approx 0$).
* **The Result:** By the time the error signal reaches the early time steps ($t = 1, 2, 3$), the gradient is practically **zero**—so the early weights never update, trapping the RNN in **short-term memory** (it only learns patterns from the last few words).

*(Note: The opposite case—when weights are $> 1$ and repeated multiplication blows the gradient up to `NaN`—is the **Exploding Gradient Problem**, which is easily fixed with **Gradient Clipping**, whereas vanishing gradients required inventing **LSTMs** and **GRUs**).*

#### solution for this problem with some explanation:

To see **exactly where** the vanishing gradient occurs in a network and **where** the solution is applied to stop it, let’s trace a concrete 20-word movie review through a complete network:

> **Sentence ($T=20$ words):** *"I grew up in **France**, went to school there, loved the food, and now I speak fluent **___**."* (Target word: **`French`**)

<hr width="50%">

#### Stage 1: Pinpointing Where the Vanishing Gradient Occurs in a Vanilla RNN

Look at the complete network pipeline (`Embedding` $\rightarrow$ `SimpleRNN` $\rightarrow$ `Dense`):

```text
t=1 ("I")   t=2 ("grew")  t=3 ("up")  t=4 ("in")  t=5 ("France") ... t=20 ("fluent")
   │            │             │           │             │                  │
   ▼            ▼             ▼           ▼             ▼                  ▼
[Embed]      [Embed]       [Embed]     [Embed]       [Embed]            [Embed]
   │            │             │           │             │                  │
   ▼            ▼             ▼           ▼             ▼                  ▼
[h₁] ──W_hh──► [h₂] ──W_hh──► [h₃] ──W_hh──► [h₄] ──W_hh──► [h₅] ──...──► [h₂₀] ──► [Dense] ──► ŷ ("English" ❌)
                                                          ▲                  │
                                                          │                  ▼
                  ◄── ×(0.3·W_hh) ◄── ... ◄── ×(0.3·W_hh) ◄── Loss L (Error!)
                  [Gradient reaches ~0.00001 here!]

```

1. **Where the problem starts (Inside the Recurrent Layer during BPTT):**
* At $t=20$, the `Dense` layer predicts `"English"` instead of `"French"`. The Loss $L$ is computed right after `Dense`.
* During backpropagation, the error gradient enters `SimpleRNN` at $t=20$ and tries to travel backward to $t=5$ (`"France"`) so the network can learn that `"France"` $\rightarrow$ `"French"`.
* **The exact bottleneck:** Every single step backward ($t=20 \rightarrow 19 \rightarrow 18 \dots \rightarrow 5$) forces the gradient to pass through **two shrinking operations**:
1. Multiplication by the recurrent weight matrix $W_{hh}$ (where values $< 1$).
2. Multiplication by the derivative of $\tanh$ (which is always between `0` and `1`, typically `~0.3`).


* Across 15 backward hops ($20 \rightarrow 5$), the gradient gets multiplied by `~0.3` fifteen times ($0.3^{15} \approx 1.4 \times 10^{-8}$).
* **Result:** By the time the gradient reaches $t=5$ (`"France"`), the signal is `0.000000014`—practically **zero**. Neither $W_{hh}$ nor the Embedding vector for `"France"` gets updated.

<hr width="50%">

#### Stage 2: Procedural Solution — Replacing `SimpleRNN` with an `LSTM` (*Long Short Term Memory*) (Adding a Memory Highway)

You do **not** change the `Embedding` layer or the final `Dense` layer. **You replace the `SimpleRNN` cell at Layer 2 with an `LSTM` (Long Short-Term Memory) cell**, which introduces a **Cell State ($C_t$)**—an uninterrupted mathematical "highway" running straight across all time steps.

#### Step-by-Step Procedural Fix Inside the Network

1. **Step 1 — Separate Long-Term Memory ($C_t$) from Short-Term Working Memory ($h_t$):**
* In `SimpleRNN`, there was only **one** vector ($h_t$), so every new word overwrote it via matrix multiplication + `tanh`.
* In `LSTM`, the cell splits memory into **two parallel tracks**:
* **Hidden State ($h_t$):** Short-term working state (just like before).
* **Cell State ($C_t$):** Long-term conveyor belt that flows straight from $t=1$ to $t=20$ using **element-wise addition (`+`) and gate multiplication**, **with NO $W_{hh}$ matrix multiplication and NO `tanh` squashing on the main highway**.

2. **Step 2 — At $t=5$ (`"France"`), the Input Gate Writes to the Highway:**
* When `"France"` enters the LSTM cell at $t=5$, the **Input Gate ($i_5$)** (a `Sigmoid` layer outputting numbers between `0` and `1`) recognizes `"France"` is important and opens (`~0.95`), **adding (`+`)** `"France"`'s information directly onto the Cell State highway ($C_5$).

3. **Step 3 — From $t=6$ to $t=19$ (Filler Words), the Forget Gate Keeps the Highway Open:**
* As filler words (`"went"`, `"to"`, `"school"`, `"there"`, `"loved"`, `"the"`, `"food"`) arrive, the **Forget Gate ($f_t$)** checks whether to erase old memory.
* Because none of these words replace the country context, the Forget Gate stays close to **`1.0`** (`f_t ≈ 0.98`).
* The Cell State updates via simple addition:

$$C_t = (f_t \odot C_{t-1}) + (i_t \odot \tilde{C}_t)$$


* Notice what is missing: **$C_{t-1}$ is NOT multiplied by $W_{hh}$ and NOT passed through $\tanh$!** The `"France"` signal rides untouched from $C_5 \rightarrow C_6 \rightarrow \dots \rightarrow C_{19}$.


4. **Step 4 — At $t=20$ (`"fluent"`), the Output Gate Reads the Highway:**
* When `"fluent"` arrives at $t=20$, the **Output Gate ($o_{20}$)** reads the preserved `"France"` signal sitting on $C_{20}$, combines it with `"fluent"` into $h_{20}$, and sends $h_{20}$ to the `Dense` layer $\rightarrow$ predicting **`"French"`**.


5. **Step 5 — During Backpropagation (Why the Gradient No Longer Vanishes):**
* When error gradients flow backward along the **Cell State highway ($C_{20} \rightarrow C_{19} \rightarrow \dots \rightarrow C_5$)**, the derivative of an addition (`+`) is **`1`**, and multiplying by the Forget Gate ($f_t \approx 0.98$) gives:

$$0.98^{15} \approx 0.74 \quad \text{(instead of } 0.3^{15} \approx 0.000000014 \text{!)}$$


* **74% of the error gradient arrives intact at $t=5$ (`"France"`)**, cleanly updating both the LSTM gates and the `"France"` word embedding!.
 
#### a very simple explanation for LSTm (Long Short Term Memory) from my learning 
- you can see that how a simple rnn works in the above explanation in the starting. now to keep the memory for long time, we simply add another state which only holds some specific and important words which the rnn learns from training and then pass that words or word or anything stored with that variable to every loop or prediction so that even if it forgets the very paste context, it will have this words which can be used in predicting next item.
- a simple image to show that
![LSTM image (lstm.png)](/images/lstm.png)
- the variable `c` holds the data which the rnn feels as important.
- I dont recommend to go deep to understand the math, because its just very clumsy to understand, and there are very few videos which might help understand this concept.
   - if you want to learn thing like the training process, i dont think there is a video explaining that process, but you can get the backpropogation in rnn on youtube by `statquest'. a very good guy explaining the concept very simply.

- see this second image.
![LSTM image 2 (lstm_2.png)](/images/lstm_2.png)
- here, the **Forget Gate** decides what old info to erase from long-term memory (`×`), the **Input Gate** decides what new important info from the current word to add (`+`), and the **Output Gate** decides what to pass forward as the updated short-term state:
  - `c<t-1>` & `c<t>`: the **long-term memory** (Cell State) entering from the previous step (`c<t-1>`) and leaving updated (`c<t>`), holding key context vectors across many steps.
  - `h<t-1>`: the **previous short-term hidden state** coming from the last time step.
  - `x<t>`: the **current input** at time step `t` (e.g., the current word's embedding vector entering from the bottom).
  - `h<t>`: the **updated short-term hidden state** leaving on the right after passing through the Output Gate.
  - `y<t>`: the **prediction output** at step `t` (branched directly from `h<t>`). It is optional at intermediate steps—used at every step in Many-to-Many tasks, or only at the final step in Many-to-One tasks.

- checkout the solutions for vanishing gradients problem. lstm and gru codes in the this [folder](/RNN/vanishing_gradient/) 
   - in this folder, you can see how accuracy increase from simple rnn->lstm->gru. for larger contexts.
   - simple RNNs cant hold larger contexts, which the LSTMs handle better and then upon LSTM, GRUs handle that more better.

#### GRU (*Gated Recurrent Unit*)
The architecture or GRU is similar to LSTM with some changes. **LSTMs have three gates, Input, Output and Forget**, and **GRUs have only two gates, Update and Reset**. with which we get one big difference, **speed** GRUs are faster than LSTMs.

Think of **GRU (Gated Recurrent Unit)** as a **"cleaned-up, lightweight upgrade" of LSTM**—researchers looked at LSTM's 3 gates and 2 memory tracks and realized they could merge them to get the exact same vanishing-gradient fix with fewer moving parts.

Here are the **3 exact changes** made to turn an LSTM into a GRU:

#### 1. Merged Two Memory Tracks into One (`c<t>` + `h<t>` $\rightarrow$ Just `h<t>`)

* **In LSTM:** Memory was split into two separate lines—a long-term Cell State (`c<t>`) and a short-term Hidden State (`h<t>`).
* **In GRU:** The separate Cell State (`c<t>`) is **removed**. GRU uses **only one single memory vector (`h<t>`)** to carry both long-term and short-term memory forward.

#### 2. Combined Forget Gate + Input Gate into One Single "Update Gate"

* **In LSTM:** Two separate gates did two separate jobs—the **Forget Gate** decided what old memory to erase, and the **Input Gate** decided what new info to add.
* **In GRU:** Both jobs are merged into **one single Update Gate (`z`)** that acts like a sliding balance bar (`0` to `1`):
* If `z ≈ 0` (on filler words): It keeps **100% of old memory** (`h<t-1>`) and ignores the new word—preventing vanishing gradients just like LSTM's Cell State.
* If `z ≈ 1` (on important words): It erases the old slot and writes the **new word's info** in its place.

#### 3. Dropped the Output Gate & Added a "Reset Gate"

* **In LSTM:** An **Output Gate** filtered `c<t>` before sending it out as `h<t>`.
* **In GRU:** Since there is no separate `c<t>` anymore, the **Output Gate is completely deleted**—whatever is in `h<t>` goes straight out. In its place, GRU uses a **Reset Gate (`r`)** whose only job is to decide how much of the old memory `h<t-1>` to ignore when reading the current word `x<t>` (for example, resetting old context when a new topic starts).

#### Summary for Your Review (In 3 Quick Points)

* **LSTM had:** 2 memory states (`c<t>`, `h<t>`) and **3 gates** (Forget, Input, Output).
* **GRU simplified it to:** **1 memory state** (`h<t>`) and **2 gates** (Update Gate + Reset Gate).
* **Result:** Because it has fewer gates and fewer matrix calculations at every word, **GRU trains faster and uses fewer parameters** while giving virtually the **same accuracy** as LSTM on most sequence problems.

#### difference between both
for everyday tasks like IMDB classification, faster training and fewer parameters is the main practical difference.** However, there is **one structural difference in how they manage memory** that can matter on harder sequence tasks:

1. **Separate Long-Term Storage vs. Exposed Memory (`c<t>` vs. `h<t>`):**
* **LSTM** keeps its long-term memory (`c<t>`) **locked behind an Output Gate**—so it can silently store a fact deep in memory *without* exposing that information to the rest of the network until the exact step it is needed.
* **GRU** has **no Output Gate** and only **one vector (`h<t>`)**—so whatever it remembers is *always* exposed directly to the output and next step.


2. **Independent Erasing vs. Linked Updating:**
* **LSTM** has separate **Forget** and **Input** gates—it can erase old memory *and* add new memory independently (or do both/neither at the same time).
* **GRU** ties them together with a single **Update Gate (`z`)** using `(1 - z)` and `z`—so keeping more old memory automatically forces it to take in less new memory.

#### Practical Rule of Thumb (Without Overthinking the Math)

| Aspect | LSTM | GRU |
| --- | --- | --- |
| **Learning Quality (Typical NLP)** | Virtually identical (`86.16%` in your test) | Virtually identical (`85.86%` in your test) |
| **Speed & Parameters** | ~25% more parameters; slightly slower | Fewer parameters; **faster training & less RAM** |
| **When One Beats the Other** | Very long sequences (1,000+ steps) or complex state tracking (e.g., counting nested brackets or tracking hidden rules) where hiding `c<t>` behind an Output Gate helps | Smaller datasets (less overfitting because of fewer parameters) and faster experimentation |

So for your notes: **GRU is essentially a lighter, faster version of LSTM that gives the same accuracy on most problems**, with LSTM only having an edge when a task requires keeping long-term memory "hidden" until a specific moment.
---

### Exploding gradients
The **Exploding Gradient Problem** in RNNs is the exact opposite of vanishing gradients: instead of shrinking to zero, the error gradients **grow exponentially huge** as they travel backward across long sequences, destabilizing training.

* **Why it happens (Repeated Multiplication $> 1$):** During Backpropagation Through Time (BPTT), the gradient is multiplied repeatedly by the same recurrent weight matrix ($W_{hh}$) at every time step. If the values in $W_{hh}$ are greater than `1` (especially when paired with activations like `ReLU` whose derivative is `1` instead of squashing values), multiplying them $T$ times causes the gradient to compound rapidly.
* **The Math Effect:** Multiplying a number $> 1$ across 50 time steps blows up exponentially (e.g., $1.8^{50} \approx 5.7 \times 10^{12}$).
* **The Result:** Because $w_{\text{new}} = w_{\text{old}} - \eta \cdot \text{gradient}$, an enormous gradient triggers massive weight updates that bounce wildly past the optimal minimum—causing the loss curve to spike violently and quickly turn into **`NaN` (Not a Number)**, crashing training.
* **How It Is Fixed (Much Easier Than Vanishing Gradients):**
* **Gradient Clipping (`clipnorm=1.0` or `clipvalue=0.5` in Keras/PyTorch):** Sets a strict ceiling on the maximum allowed gradient size—if the gradient exceeds the threshold, it is scaled down proportionally before updating weights, keeping training completely stable.
* **Proper Weight Initialization & Lower Learning Rate:** Initializing recurrent weights cleanly (e.g., orthogonal initialization) prevents them from starting too large.
