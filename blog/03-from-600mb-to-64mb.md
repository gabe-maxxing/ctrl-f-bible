# From 600 MB to 64 MB: going past the paper

*Part 3 of "Ctrl-F the Bible". Gabriel Van Langenhove · Corvus · December 2026*

The paper I started from cut search memory by 8×. Day one showed something awkward: at the sizes I tested, the *index* wasn't the problem. The **AI model** was. ~600 MB of RAM just to turn a question into numbers.

So on day two I went after everything.

## 1. Shrink the brain

Same model, same weights. I rounded its internal numbers from 32-bit to 8-bit (int8) and ran it with ONNX Runtime instead of PyTorch.

- Model file: **87 MB → 22 MB**
- The vectors it produces: 99.3% the same (cosine 0.993)
- Search quality: identical on three of four benchmarks, −0.006 on the fourth

## 2. My batching idea has a name: product quantization

1 bit per number felt like the floor. It isn't. Cut each vector into 16 chunks and replace every chunk with one byte from a learned "dictionary" of 256 typical chunks. That's **16 bytes per vector, a third of a bit per number**.

On its own that loses quality. The fix: let the tiny codes pick the top 200 candidates, then re-check only those 200 with full precision read straight from the SSD. Quality comes back exactly.

## 3. Throw out Python

I rewrote serving as one Rust binary: int8 model, PQ scan, SQLite word search, fusion. The Prolog brain runs next to it. It returns **the exact same rankings** as the Python version.

## The result

| | memory cap it survives | Bible score |
|---|---|---|
| Day 1: PyTorch + full-precision vectors | 600 MB (killed at 256 MB) | 0.65 |
| Day 1 best: words + rules + 4-bit | 1 GB tested | 0.77 |
| **Day 2: Rust + int8 model + PQ + rules** | **64 MB** (killed at 48 MB) | **0.77** |
| Day 2: Rust word search only | 9 MB | 0.63 |

**Same quality as the best day-one setup, in about 10× less memory.**

I caught one of my own measurement bugs along the way. My test harness had already loaded some shared libraries, so the child process wasn't billed for them. I re-ran everything from a bare shell script that loads nothing. Still 64 MB, still the same scores.

## Ideas I stole from JPEG

JPEG does three things: transform the image, round it using a table that gives important parts more bits, then zip the result.

- **Zipping the codes: useless.** PQ codes are already 97–99.8% of maximum entropy. There's nothing left to squeeze. Honest negative result.
- **The rounding table: works.** Rotate the vectors (PCA), give important directions more bits and drop the useless ones. On the biggest dataset that finds **up to 19% more** than PQ at the same size. On the Bible it doesn't help.

## 10 million vectors?

With synthetic data (cost only): holding even 8-byte codes for 10M vectors in RAM gets killed under 128 MB. **Streaming them from SSD in 4 MB windows runs under 128 MB** at ~57 ms per question, and even 48-byte codes stream under 128 MB.

The paper did ÷8. We got the whole pipeline, model included, into 64 MB without losing quality on real data. At 10M, the index streams in 128 MB.

Code, raw logs and the strict re-runs: **github.com/gabe-maxxing/ctrl-f-bible**
