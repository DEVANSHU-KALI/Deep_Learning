# Quantization

In simple terms it's a process of shrinking the size of the models, so that they can run on low end systems, edge devices like raspberry boards, watches, etc. Larger models are reduced in size so that their size and also take less computation. 

### 1. What Is Quantization?
AI **weights** are normally stored as high-precision **FP16 (16-bit floating-point)** numbers (over 65,000 distinct values, e.g., `0.00341796875`). A 7B-parameter model in FP16 takes **~14 GB** of memory ($7 \times 10^9 \times 2\text{ bytes}$)—too large for most smartphones and tight RAM budgets.

**Quantization** maps continuous high-precision decimals (FP16) onto a smaller set of discrete integers (such as 4-bit integers). Like compressing an image from millions of colors down to a 16-color palette, it keeps the core meaning while using a fraction of the memory.

### 2. Why Is It Called "4-Bit"? (The Math)
With $n$ bits, you can represent $2^n$ distinct values. A **4-bit** model squeezes every weight into just $2^4 = 16$ integer values (e.g., `-8` to `7`, or `0` to `15`) instead of precise floats like `0.76321`:

$$W_{\text{quantized}} = \text{round}\left(\frac{W_{\text{float}}}{\text{scale}}\right)$$

| Model Format | Memory per Parameter | RAM for 7B Model | On-Device / Mobile Friendly? |
| :--- | :--- | :--- | :--- |
| **FP16 (Original)** | 16-bit (2 bytes) | **~14 GB** | No (exceeds typical phone RAM) |
| **4-Bit (Quantized)** | 4-bit (0.5 bytes) | **~3.5 GB** | Yes (fits in flagship RAM) |

Shrinking weights from 16-bit to 4-bit cuts model size by **~75%**, and 4-bit integer math generally runs faster with lower power draw on NPUs/GPUs[cite: 8].

### 3. Legacy 4-Bit vs. Modern K-Quant (`Q4_K_M`)
* **Legacy 4-bit (`Q4_0`, `Q4_1`):** Blindly compresses **every** weight in the entire network down to 4 bits. Small file size, but important layers lose precision, hurting reasoning and output quality.
* **K-Quant 4-bit (`Q4_K_M`):** An intelligent, mixed-precision format from `ggml` / `llama.cpp`:
  * **`K` (K-quant):** Compresses layers selectively instead of uniformly.
  * **`M` (Medium):** Defines the precision mix.
  * **Critical layers** (attention and key feed-forward layers): Kept at higher precision (5-bit or 6-bit) to preserve logic and accuracy.
  * **Standard layers:** Compressed down to 4-bit.

**Takeaway:** `Q4_K_M` keeps a file size close to standard 4-bit quantization while preserving accuracy closer to a larger 5-bit model[cite: 8].