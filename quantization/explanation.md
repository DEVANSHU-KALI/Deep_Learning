# Quantization

In simple terms it's a process of shrinking the size of the models, so that they can run on low end systems, edge devices like raspberry boards, watches, etc. Larger models are reduced in size so that their size and also take less computation. 

### 1. What Is Quantization? (Across All Models)
Every trained model—whether it is a classical ML model (like Logistic Regression or XGBoost), a deep learning model (like a CNN or BERT), or a large language model—stores its learned parameters (**weights**) as high-precision floating-point numbers, typically **FP32 (32-bit)** or **FP16 (16-bit)**[cite: 8].

**Quantization** converts those high-precision decimals into lower-precision numbers (like 8-bit or 4-bit integers)[cite: 8]. Like compressing a photograph from millions of colors down to a smaller palette, it shrinks model size, cuts RAM/VRAM usage, and speeds up math on CPUs, GPUs, and mobile chips with minimal accuracy loss[cite: 8].

### 2. Types of Quantization (By *When* It Happens)
Before looking at bit-widths, quantization is split into two main approaches:
* **Post-Training Quantization (PTQ):** You take an already trained model and compress its weights afterward. Fast and requires little to no extra training data. *(Most common for LLMs like GGUF, AWQ, and GPTQ.)*
* **Quantization-Aware Training (QAT):** You simulate the lower-precision rounding *during* training so the model learns to adapt to the reduced precision. Slower to train, but preserves higher accuracy at very low bit-widths. *(Common in production CNNs and mobile vision models.)*


### 3. Example: How 4-Bit Quantization Works (The Math)
With $n$ bits, you can represent $2^n$ distinct values. A **4-bit** model squeezes every weight into just $2^4 = 16$ integer values (e.g., `-8` to `7`, or `0` to `15`) instead of precise floats like `0.76321`[cite: 8]:

$$W_{\text{quantized}} = \text{round}\left(\frac{W_{\text{float}}}{\text{scale}}\right)$$[cite: 8]

| Precision Format | Memory per Parameter | RAM for a 7B Model | Where It Fits |
| :--- | :--- | :--- | :--- |
| **FP32 (Full Precision)** | 32-bit (4 bytes) | ~28 GB | Training / research servers |
| **FP16 (Half Precision)** | 16-bit (2 bytes) | ~14 GB | Cloud GPU inference |
| **INT8 (8-bit)** | 8-bit (1 byte) | ~7 GB | Balanced CPU/GPU & DL models |
| **INT4 (4-bit)** | 4-bit (0.5 bytes) | ~3.5 GB | Laptops, consumer GPUs, phones |

Shrinking weights from FP16 down to 4-bit cuts memory usage by **~75%**, and integer math typically runs faster with lower power draw[cite: 8].

---

### 4. Why Are There Different Quantized Model Formats?
There is no single format because **different hardware and inference engines execute low-bit math differently**:
* **CPUs / Apple Silicon / Hybrid RAM+VRAM** need a self-contained single file optimized for fast memory reads.
* **NVIDIA GPUs (cloud servers)** need specialized CUDA kernels designed for high-throughput parallel matrix math.
* **Mobile / Edge devices** need ultra-light runtimes that run on NPUs without shipping Python.
* **Standard cross-framework backends** need a portable format that works across PyTorch, TensorFlow, and scikit-learn.

---

### 5. Common Quantized Model Formats

* **GGUF (`llama.cpp` / `ggml`):**
  * **Best for:** Running LLMs locally on **CPUs, laptops, or mixed CPU + GPU** memory.
  * **How it works:** A single self-contained file containing both the quantized weights and model metadata. Supports **K-quants** (like `Q4_K_M`, where `K` = selective layer compression and `M` = medium balance), keeping critical attention/feed-forward layers at 5-bit or 6-bit while compressing standard layers to 4-bit[cite: 8].

* **AWQ (Activation-Aware Weight Quantization):**
  * **Best for:** Fast **NVIDIA GPU** inference (vLLM, SGLang, Hugging Face).
  * **How it works:** Observes which ~1% of weights handle the largest activations during inference and protects them from aggressive 4-bit rounding, preserving strong accuracy with fast GPU kernels.

* **GPTQ:**
  * **Best for:** **NVIDIA GPU** inference when you want tight 4-bit compression.
  * **How it works:** Uses a small calibration dataset to quantize weights layer by layer, adjusting remaining weights to compensate for the rounding error at each step.

* **ONNX Quantized (`.onnx`):**
  * **Best for:** **General ML & DL models** (CNNs, BERT, tabular models) deployed on cloud CPUs/GPUs via **ONNX Runtime**.
  * **How it works:** Framework-neutral format—train in PyTorch/TensorFlow/scikit-learn, export to `.onnx`, and apply INT8/FP16 quantization inside one fast C++ runtime.

* **LiteRT (`.tflite` — formerly TFLite):**
  * **Best for:** **Phones, browsers, and edge/IoT devices** (Android, iOS, microcontrollers).
  * **How it works:** Google's lightweight runtime format optimized for mobile CPUs and NPUs with INT8/INT4 quantization.

* **TensorRT (`.engine`):**
  * **Best for:** **Maximum speed on NVIDIA GPUs** in production.
  * **How it works:** Compiles a model directly into hardware-specific CUDA kernels tuned for one exact GPU architecture (FP16, INT8, or FP8).

### 6. Disadvantages of Quantization

While quantization shrinks models and cuts memory use, rounding high-precision floats to low-bit integers introduces real trade-offs across ML, DL, and LLMs:

* **Accuracy & Precision Loss (Rounding Error):**
  * Squeezing continuous numbers into fewer discrete bins discards fine-grained information.
  * For simple classification tasks, this drop is usually negligible, but for **reasoning, coding, math, nuanced generation, or small high-precision regression models**, aggressive quantization (like 4-bit or lower) can noticeably degrade quality or cause hallucinations.

* **Outlier Sensitivity:**
  * Neural networks occasionally contain rare, very large weight or activation values (**outliers**).
  * Standard uniform quantization stretches the integer scale to fit those outliers, which crushes all the normal, small weights into the same few integer bins and hurts accuracy.

* **Not Always Faster (Hardware & Dequantization Overhead):**
  * Quantization only speeds up inference if your hardware has **native low-bit compute support** (like Tensor Cores for INT8/FP8/INT4 or mobile NPUs).
  * On hardware without native low-bit kernels, the engine has to **dequantize** weights back to FP16/FP32 on the fly before multiplying—which can make inference *slower* than FP16 even though memory usage is lower.

* **Extra Engineering & Calibration Complexity:**
  * Post-Training Quantization (PTQ) often requires a representative **calibration dataset** (e.g., for GPTQ, AWQ, or static INT8 in ONNX/LiteRT); using a mismatched calibration set hurts real-world accuracy.
  * Quantization-Aware Training (QAT) adds training time, complexity, and tuning overhead.

* **Fragmented Formats & Tooling Lock-In:**
  * Because GGUF, AWQ, GPTQ, TensorRT, ONNX, and LiteRT target different runtimes and hardware, you generally cannot train and quantize once and run everywhere—switching from CPU/laptop deployment to cloud GPU serving often means re-quantizing or converting formats.

* **Not Suitable for Training (Standard Use):**
  * Low-bit integer formats lack the precision needed to accumulate tiny gradient updates accurately, so standard full training and fine-tuning still rely on higher precision (typically FP32, FP16, or BF16).