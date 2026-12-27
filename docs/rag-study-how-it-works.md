# How `mw rag study` works

`mw rag index` cuts your documents into passages and makes them searchable, with a setup that did well on public
datasets. `mw rag study` answers two questions about *your* documents: **how often does that search find the answer**, and
**does another setup find more?** It needs no GPU, and test questions: yours, or some that a language model writes.

- [1. Using it](#1-using-it)
- [2. What a setup is, and why it matters](#2-what-a-setup-is-and-why-it-matters)
- [3. What the study does](#3-what-the-study-does)
- [4. Reading, not counting](#4-reading-not-counting)
- [5. What we found in mw itself](#5-what-we-found-in-mw-itself)
- [6. Are questions by a language model good enough?](#6-are-questions-by-a-language-model-good-enough)
- [7. Measured](#7-measured)
- [8. Alternatives, and why they are not the default](#8-alternatives-and-why-they-are-not-the-default)
- [9. What it cannot tell you](#9-what-it-cannot-tell-you)
- [10. Things to try](#10-things-to-try)

## 1. Using it

```bash
mw rag study ./docs --questions real.csv                     # your questions
mw rag study ./docs --llm ollama:qwen3.5:9b                  # a model on your computer writes them
mw rag study ./docs --questions real.csv --llm anthropic     # both: yours are the locked test
mw rag ask "How long do refunds take?" --index mw-models/<study>/index
```

`real.csv` (or Excel, JSON) needs a column `question` and one that says where the answer is:

| question | quote | answer | source |
|---|---|---|---|
| How long do refunds take? | Refunds arrive within 14 days on the card you paid with. | | returns.md |
| Who may open the pump? | | Only technicians of level 3 | |

`quote` is a sentence copied from the document. `answer` alone works too: mw looks up where it is written, and leaves the
question out if that is not plain. `source` helps when the same words stand in several files. 20 questions are the
least; 100 make a good test.

`mw agent ./docs` offers the study too. An assistant connected through `mw mcp` has `rag_study_passages`, which shows it places to
write questions about, and `rag_study`. From Python: `medley_waters.rag.study.run_study("./docs", folder="mw-models/docs-study",
questions="real.csv")`.

The folder holds `report.md` (to read), `report.json`, `questions.jsonl` (with the place of every answer), `log.jsonl` and
`index/`. The report ends with two ordinary `mw rag index` commands, so you can build either index again without the study.

## 2. What a setup is, and why it matters

A search for "How long do refunds take?" goes through a few steps, and each has a knob:

1. **Passage size.** Documents are cut into passages. Small ones say one thing, so they are easy to match. But a small passage may
   lose what it is about ("It must be cleaned weekly": what must?).
2. **Search by words** (BM25) finds the exact name, code or number. **Search by meaning** (an *embedding model* turns a
   text into a list of numbers, and texts that mean the same get similar numbers) finds "money back" for "refund". Plain mw uses
   both and merges the lists.
3. **Reranker.** A second model reads the question together with each of the 30 best passages and puts them in a better order. It
   is more precise than the first search and much slower.
4. **How many** passages the language model gets to read.

The best size differs a lot between collections. In our tests, passages of 125 tokens (words and punctuation marks) were the best of
four sizes for corona papers, and the worst but one for IBM support pages, where 500 won (search by words and meaning, no reranker):

| Score (section 4) | 125 | 250 | 500 | 1,000 |
|---|---|---|---|---|
| Encyclopedia (SQuAD) | **0.955** | 0.934 | 0.824 | 0.409 |
| Corona papers (COVID-QA) | **0.712** | 0.645 | 0.547 | 0.273 |
| IBM support (TechQA) | 0.555 | 0.695 | **0.731** | 0.614 |

[A comparison on more datasets](https://arxiv.org/html/2505.21700v2) found the same: 64 tokens were best for one and 1,024 for another.

## 3. What the study does

1. **Collect questions** that know where their answer is written. With a language model, it sees a few numbered sentences from a random
   place and writes questions, each with the numbers of the sentences that answer it. Code copies those sentences, so the model
   cannot invent an answer.
2. **Lock.** The questions are cut in two, and no document has questions on both sides. If you have fewer than 60 real
   questions, all of them are locked: they are the most honest test, and questions by the model do the comparing.
3. **Compare**, from cheap to expensive: four sizes with three ways to search; then two other embedding models; then titles in
   front of the passages; then two rerankers on the best setups of the three best sizes.
4. **Keep only what is sure.** The best setup replaces the usual one only if its gain is more than two standard errors, question by
   question. With thirty setups one is always lucky.
5. **Open, once.** The best and the usual setup answer the locked questions. The report gives the difference with a 95%
   interval, found by drawing the questions again and again.
6. **Deliver.** The better of the two becomes an index over all documents.

In a collection of more than a million tokens (about 1,500 pages), step 3 to 5 use the documents with questions and random others.

## 4. Reading, not counting

The usual score for search is *recall@5*: is the right passage among the first five? It is fine for one setup, and
misleading for two with different sizes. Five passages of 1,000 tokens hold ten times as much text as five of 100, so large passages win
simply because more is on the table. But all that text must be read, by a language model that gets slower, dearer and
more easily distracted with every page.

So the study asks: **how much must be read, best passage first, until the answer has been seen?**

| Answer seen after | Score |
|---|---|
| up to 500 tokens | 1 |
| 1,000 | 0.5 |
| 2,500 | 0.2 |
| not in what the language model gets | 0 |

Every setup may fill about 2,500 tokens: ten passages of 250, or five of 500.

`mw rag eval` has another limit that this solves. It remembers which *passage* a question came from, and after cutting
the documents differently that passage does not exist any more. A question of the study remembers the *text*.

## 5. What we found in mw itself

Before writing the study we measured what plain `mw rag` did on three collections with questions of real people. It was not
good. Until version 0.25 it used passages of 500 tokens, five at a time, and the reranker `bge-reranker-base`:

| Score, 60 questions each | Encyclopedia | Corona papers | IBM support |
|---|---|---|---|
| Usual setup until 0.25 | 0.63 | 0.45 | 0.68 |
| The same without its reranker | 0.78 | 0.51 | 0.75 |
| Passages of 250, no reranker | 0.89 | 0.60 | 0.72 |
| **Passages of 250, `ettin-reranker-17m`: usual since 0.26** | **0.95** | **0.80** | **0.77** |

Its reranker did harm. We had tested it on passages of 100 tokens, where it helped (recall@1 from 0.79 to 0.88), and had
never tested it on the size that mw really used. One guess was that it cannot see the end of long passages, since it reads
no more than 512 pieces of words. That is true for one question in nine only; it also ordered the passages worse when the answer was in
plain sight.

The new one, [ettin-reranker-17m](https://huggingface.co/blog/ettin-reranker), was distilled from a much larger model. It is
also fast: 46 passages of 500 tokens per second on 4 CPU cores, against 1.8. **One question took 17 seconds, and now takes less than
one.** It is better than MiniLM, another well-known small one, on all three collections (0.97, 0.79, 0.74 against 0.96, 0.75, 0.70).

**A trap: what does a score of 6 mean?** `mw rag ask` starts with a quick answer and calls the agent, which searches again and takes
longer, when the best passage looks weak. It asks the reranker: below 0.35, search again. But the new reranker was trained to put passages in
order, not to say "this one is useless". Its raw scores for useless passages are around 5, and the usual formula turns 5 into 0.99. Auto
mode would never have searched again, and no test of the ranking would have shown it. So mw shifts its scores by 6.5:

| Share of questions sent to the agent | Encyclopedia | Corona papers | IBM support |
|---|---|---|---|
| Answer was in the passages (should be low): before | 42% | 27% | 13% |
| now | 3% | 2% | 0% |
| Answer taken out of the collection (should be high): before | 82% | 23% | 20% |
| now | 81% | 13% | 0% |

It is far from perfect: in support pages, a page about a similar problem looks just as good as the right one. When the language model
says that the passages are not enough, the agent starts as well.

**A second trap: the words before a question.** Many embedding models were trained with a fixed phrase in front of every question. mw knew
that phrase for three families of models. For others it now takes it from the model itself. For `snowflake-arctic-embed-s` the
search by meaning went from 0.75 to 0.89 (encyclopedia) and from 0.41 to 0.56 (corona papers).
