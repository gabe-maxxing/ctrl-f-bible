I tried to Ctrl-F the Bible without holding the index in RAM.

Search "injured stranger" and you miss the Good Samaritan, because the text says "wounded… half dead". Different words, same scene.

So I benchmarked three ways to search inside a hard memory cap (4 GiB and 1 GiB, kernel-enforced, page cache counted):
→ BM25 on SSD (words)
→ embeddings compressed to 4, 2 and 1 bits (meaning)
→ a tiny Prolog brain that knows Jerubbaal = Gideon (relations)

60 hand-checked Bible questions + 3 public benchmarks. What I found:

1/ How you ask decides who wins. BM25: 20/20 on exact phrases, 5/20 on paraphrases. Embeddings: 13/20 on paraphrases.

2/ Ctrl-F failed half of the *exact* quotes. One semicolon.

3/ 4-bit vectors lose almost nothing, and they lose the SAME questions as full precision (90–98% overlap). BM25 vs embeddings? Only 37–61% overlap. Compression changes how much you lose. Switching methods changes what you lose.

4/ Best combo: words + rules + 4-bit vectors. 46/60 vs 38/60 for BM25.

5/ The model eats the RAM, not the index: ~600 MiB vs ~60 MiB.

6/ At 10M vectors, the "~4 GB" 4-bit index got OOM-killed under 4 GiB. Arithmetic ≠ serving cost.

7/ I hand-wrote an AVX-512 kernel. It was the slowest of three. Humbling.

And the question that started it all? Every method still misses it.

Paper, code and every raw result are open 👇
github.com/gabe-maxxing/ctrl-f-bible

#AI #Search #RAG #Rust #InformationRetrieval
