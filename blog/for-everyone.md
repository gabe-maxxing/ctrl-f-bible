# Why can't my computer find the Good Samaritan?

*Gabriel Van Langenhove · Corvus · December 2026 · 4 min read, no tech background needed*

You know Ctrl-F. You press it, type a word, and your computer jumps to it.

Now try this. Open a Bible and look for the story where someone helps a hurt stranger on the road. Type "injured stranger". Nothing.

The story is there. It's the Good Samaritan. But the Bible says the man was "wounded" and left "half dead". It never says "injured" and never says "stranger". Your computer looks for letters, not meaning. Same story, different words, zero results.

That gap is the whole reason modern search and AI chatbots exist. I wanted to know how big it really is, and what it costs to close it.

## Three ways to search

Think of three librarians.

**The word-matcher** remembers every word on every page. Ask with the right words and she's perfect. Use different words and she's lost. She barely needs any desk space.

**The meaning-reader** has read everything and understands what it's about. Ask "hurt stranger" and she thinks "wounded traveller, got it". But she needs a big desk to work, which for a computer means memory.

**The family-tree expert** knows who's who. Ask about "King David's great-grandmother" and she knows that's Ruth, even if the page never mentions David. Ask anything else and she shrugs.

## The test

I wrote 60 questions about the Bible and checked every answer by hand. 20 used the Bible's exact words. 20 said the same thing in everyday language. 20 asked about people through their family or a nickname.

Then I gave each librarian a strict desk-size limit, like telling a computer "you get this much memory and not a byte more", and watched who found what.

## What I found

**Each librarian is great at one thing.** The word-matcher got all 20 exact-word questions and only 5 of the everyday-language ones. The meaning-reader got 13 of those. The family-tree expert got 17 of 20 family questions and nothing else.

**Exact Ctrl-F is even worse than you'd think.** It missed half of the *exact* quotes. One example: "The LORD is my shepherd; I shall not want." Leave out the semicolon and Ctrl-F doesn't find it.

**Squeezing the meaning-reader is almost free.** You can compress her notes to an eighth of the size and she still finds nearly everything. Even better, she misses the *same* things she missed before. Compressing her doesn't create new blind spots. Swapping her for the word-matcher does.

**Teamwork wins.** All three together found 46 of 60. The word-matcher alone found 38.

**And the honest part:** my original question, "someone helps an injured stranger lying by the road", wasn't found by any of them. Not one. The thing that started all this is still unsolved.

## Why this matters to you

Every chatbot that "searches your documents" makes these trade-offs behind the scenes. If it can't find something, the problem is often not that the AI is dumb. It's that someone picked the wrong librarian for the way you ask.

The full research, all 60 questions and every result are free to read:
👉 **github.com/gabe-maxxing/ctrl-f-bible**
