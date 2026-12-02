# I tried to Ctrl-F the Bible without holding the index in RAM

*Gabriel Van Langenhove · Corvus · December 2026*

Open the Bible. Find the story where someone helps an injured stranger.

Ctrl-F "injured stranger". Nothing. Because the text says the man *"fell among thieves… and wounded him… leaving him half dead."* Different words, same scene. Ctrl-F finds characters, not meaning.

That's the whole problem of search in one sentence. So I built a benchmark around it.

## Three ways to search

- **Ctrl-F / BM25.** Match words. BM25 is the grown-up version: it ranks by how rare and how frequent your words are. Lives happily on an SSD, barely touches RAM.
- **Embeddings.** A model turns every passage and your question into a list of numbers. Close numbers = similar meaning. Bridges "injured" ↔ "wounded". Costs RAM.
- **Rules.** A tiny Prolog brain that knows *Jerubbaal is Gideon*, *Cephas is Peter*, *Hannah is the mother of Samuel*. Knows nothing else.

The twist: everything had to fit inside a **hard memory cap**, 4 GiB and 1 GiB, enforced by Linux cgroups. Not "the index is small on paper". The *whole* thing: Python, the model, SQLite, Prolog, and every page the process pulls from disk. Go over and the kernel kills you. I logged those kills as results.

## 60 questions, three flavours

I wrote 60 Bible questions and checked every answer verse by hand:

- **Literal**: *"the Lord is my shepherd I shall not want"*
- **Paraphrase**: *"a shepherd kid takes down a huge soldier with a rock"* (David and Goliath, zero shared words)
- **Relational**: *"the great-grandmother of King David gleans barley in a field"* (that's Ruth, and the passage never mentions David)

Plus three public benchmarks (SciFact, NFCorpus, FiQA) so it's not just me grading my own homework.

## What happened

![by type](../paper/figures/bible_by_type.png)

**1. Who wins depends on how you ask.**
BM25 aced the literal questions: 20/20. On paraphrases it got 5/20. Embeddings flipped it: 15/20 literal, 13/20 paraphrase. Rules alone scored 0 on anything that wasn't relational, and 17/20 on relational.

**2. Ctrl-F is worse than you think.** Exact match got only half of the *literal* questions. Why? *"The LORD is my shepherd**;** I shall not want."* One semicolon and you're out.

**3. The best combo: words + rules + compressed vectors.** 46/60 vs 38/60 for BM25. That gain is statistically real (paired 95% CI +0.03 to +0.25). Big caveat: I wrote the rules *and* the questions. A blind test is next.

**4. Rounding vectors to 4 bits barely matters.** And here's the part I actually wanted to know: it loses *the same questions*. The overlap between what float32 misses and what 4-bit misses is 90–98%. Switch from embeddings to BM25 and the overlap drops to 37–61%. **Compression changes how much you lose. Switching methods changes *what* you lose.**

**5. The model eats the RAM, not the index.** Anything with the embedding model peaked around 600 MiB. BM25 and rules: about 60 MiB. The actual vector index for the Bible? Under 10 MiB.

**6. The plot twist.** My original pilot claimed that giving BM25 the hint "Samaritan" pulls up Luke 10. It doesn't. Luke 17's Samaritan leper wins. And the full question, *"someone helps an injured stranger lying by the road"*, is missed by **every single method**. The question that started this project is still unsolved.

## So what

If your users type exact phrases: BM25, done, 60 MiB. If they paraphrase: you need embeddings, and 4-bit is basically free. If they ask about *relationships* between things: a small rules layer catches what both miss. And if you're at 10 million vectors, read part two, because "about 4 GB" turned out not to fit in 4 GiB.

Everything is open: code, 60 questions, raw per-query results, the paper.
👉 **github.com/gabe-maxxing/ctrl-f-bible**

*Part 2: [The 4 GB that didn't fit in 4 GiB](02-the-4gb-that-didnt-fit.md)*
