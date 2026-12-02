# The 4 GB that didn't fit in 4 GiB

*Part 2 of "Ctrl-F the Bible". Gabriel Van Langenhove · December 2026*

Every vector-compression README has a line like this: **10 million vectors × 768 dimensions = ~31 GB in float32, ~4 GB at 4 bits.**

The arithmetic checks out: 10M × 768 × 4 bytes = 30.72 GB, and half a byte per number gives 3.84 GB. So 4-bit fits in a 4 GiB box, right?

I tested it. **It got OOM-killed.**

## How I measured

Every run gets its own Linux memory cgroup with a hard limit. The kernel counts everything the process touches: heap, the Python interpreter, libraries, *and the page cache* for files it reads from disk. Cross the line and the OOM killer ends the process. I record that as a result, not a crash.

1 GiB = 1.07 GB. 4 GiB = 4.29 GB. People mix those up all the time, and at the edge it matters.

## The numbers (synthetic 768-d vectors, 1 CPU thread)

| 10M vectors | on disk | 1 GiB cap | 4 GiB cap |
|---|---|---|---|
| turbovec 4-bit | 3.88 GB | OOM | **OOM** |
| turbovec 2-bit | 1.96 GB | OOM | ✅ 123 ms/query |
| 1-bit sign codes, streamed from SSD | 0.96 GB | ✅ ~250 ms | ✅ ~240 ms |
| 4-bit scalar codes, streamed | 3.84 GB | ✅ 3.6 s | ✅ 2.8 s |

3.88 GB is already 90% of 4 GiB *before* anything else loads. Then add the process, the allocator and the read buffers, and you're out. The raw size of an index is not what it costs to serve it.

Streaming is the cheat code: read the codes from SSD in 32 MiB windows, keep only the top-10, never hold the whole thing. 1-bit codes for 10M vectors scan in a quarter second under 1 GiB.

## I wrote an AVX-512 kernel. It lost.

The 1-bit scan is XOR + popcount. My CPU has AVX-512 VPOPCNTDQ, so I hand-wrote a 512-bit kernel and raced it against:

- **portable** Rust (no popcount instruction)
- the compiler's **POPCNT** path

| p50 latency | portable | POPCNT | my AVX-512 |
|---|---|---|---|
| 1M, from RAM | 23.9 ms | **21.1 ms** | 27.2 ms |
| 10M, streamed | 302 ms | **237 ms** | 334 ms |

All three return identical rankings (same checksum). Mine was the slowest every time. Each vector is only 96 bytes, so the 512-bit loop runs once, then a scalar tail, then a horizontal sum. The overhead per vector eats the win. The fix is to batch many vectors per kernel call. Lesson learned: **profile the loop you have, not the one you imagine.**

## And at small scale? Nothing binds.

On the real benchmarks (up to 57k passages) nothing came close to 1 GiB. The embedding model alone (~600 MiB with Python) dwarfs any index. On FiQA, float32 dense peaked at 957 MiB, which is 93% of a 1 GiB cap. Close, but it fit. BM25 on SSD: 151 MiB.

So memory caps bite in two places: **the model at small scale, the index layout at large scale.** Bit-width arithmetic is the least interesting part.

Code, raw logs and the cgroup harness are open: **github.com/gabe-maxxing/ctrl-f-bible**
