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