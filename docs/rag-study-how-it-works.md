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

`mw agent rag ./docs` runs the same study after a few questions. An assistant connected through `mw mcp` has `rag_study_passages`, which shows it places to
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
3. **Compare**, from cheap to expensive: four sizes with three ways to search (only by words, only by
   meaning, both; section 6 says why written questions may not choose this); then two other embedding models (the winner with two more sizes); then titles in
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
also fast: 46 passages of 500 tokens per second on 4 CPU cores, against 1.8. **One question took 9 to 17 seconds, and now takes less than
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
says that the passages are not enough, the agent starts as well. The larger one of the same family, `ettin-reranker-32m`, which the study
tries, gets the same shift (5%, 6% and 0% sent by mistake; 90%, 15% and 0% rightly).

**A second trap: the words before a question.** Many embedding models were trained with a fixed phrase in front of every question. mw knew
that phrase for three families of models. For others it now takes it from the model itself. For `snowflake-arctic-embed-s` the
search by meaning went from 0.75 to 0.89 (encyclopedia) and from 0.41 to 0.56 (corona papers).

## 6. Are questions by a language model good enough?

Most people have no list of real questions, so the study lets a language model write some. Research warns about this. In
[one study](https://arxiv.org/pdf/2609.14579) search found the right passage for 82 to 90% of written questions and for 53 to 55% of
real ones, and the order of the setups turned around. [Another](https://arxiv.org/abs/2508.11758v1) found that written questions agree
fairly well with real ones about the settings of the search. We scored 15 setups with both kinds, on two of our collections:

| Score | IBM support: 200 real | 60 by Qwen3.5 9B | Corona papers: 200 real | 48 by Claude |
|---|---|---|---|---|
| Words and meaning, passages of 125 | 0.53 | 0.89 | 0.70 | 0.67 |
| 250 | 0.70 | 0.93 | 0.64 | 0.71 |
| 500 | 0.71 | 0.87 | 0.53 | 0.57 |
| 1,000 | 0.59 | 0.68 | 0.25 | 0.29 |
| With reranker, 125 | 0.58 | 0.94 | 0.77 | 0.78 |
| 250 | 0.73 | **0.99** | **0.79** | **0.79** |
| 500 | **0.76** | 0.83 | 0.54 | 0.51 |
| Only by words, 250 | 0.64 | 0.95 | 0.65 | 0.59 |
| Only by meaning, 250 | 0.69 | 0.89 | 0.53 | 0.76 |

Three lessons:

- **The level can be far off.** Qwen's questions make the search look nearly perfect. People who ask IBM describe their
  trouble in 40 words, and few of those words stand in the answer. So the report warns you when all locked questions are written ones. (The
  two writers worked on different collections, so the table does not say which one is better.)
- **They choose size and reranker well enough here.** The setup that the written questions like best is, for real questions, the best
  one or 0.03 below it. Two collections are not a proof.
- **They may not choose between words and meaning.** Look at the last two rows. Qwen repeats words of the text and so
  prefers search by words. Claude avoided them, as the instructions ask, and prefers search by meaning. That is a habit of the writer
  and says nothing about your users. So when written questions do the comparing, the study always searches by both.

The best plan: let a model write the questions that compare, and **collect 20 or more real ones for the locked test**. Search logs,
support mails, or five colleagues with ten minutes will do.

## 7. Measured

Three collections stayed untouched until the study was written. All questions are from people; half were locked away. Each study ran once
on 4 CPU cores:

| Locked questions | Plain `mw rag` | The study's setup | Difference (95%) | Delivered | Time |
|---|---|---|---|---|---|
| 40 contracts, 60 questions | 0.31 | **0.51** | +0.21 (+0.10 to +0.32) | study | 39 min |
| 150 research papers, 144 questions | 0.27 | 0.25 | -0.02 (-0.07 to +0.04) | plain | 33 min |
| 191 French articles, 200 questions | 0.83 | nothing clearly better | | plain | 24 min |

- **Contracts.** People ask "What does the agreement between A and B say about a change of control?" The passage about it does not name A or B.
  With the title in front of each passage the search can tell the contracts apart: that alone lifted the score on the comparing questions
  from 0.35 to 0.50. Another embedding model had brought it from 0.24 to 0.35, both without a reranker. Is your question usually about *one named document*? Then
  try `mw rag index --titles`, even without a study.
- **Research papers.** The best of 22 setups was 0.06 better on the comparing questions, "clearly" by the rule of step 4, and
  0.02 worse on the locked ones. That is what the lock is for. The scores are low because many questions do not say which paper they mean
  ("How large is their dataset?"). No search can know that.
- **French.** Models for many languages were 0.03 better on the comparing questions, not enough to rule out luck. In French, search by words
  carries the plain setup. In languages with another alphabet its models for English do fail
  ([measured here](agent-how-it-works.md)), and the study then has more to gain. This run also showed a gap: the better embedding model was
  tried with one passage size only. The study now tries it with three. A second run with that change ended the same way.

So a study does not always find something better. It did on one collection of three. What you always get is a score you can trust.

The new usual setup of `mw rag` was chosen on other collections, so these three test it as well (60 locked questions each):

| | Usual until 0.25 | Without its reranker | Usual since 0.26 | Gain over the old one (95%) |
|---|---|---|---|---|
| French articles | 0.71 | 0.67 | **0.83** | +0.13 (+0.01 to +0.24) |
| Research papers | 0.15 | 0.13 | **0.25** | +0.10 (+0.01 to +0.19) |
| Contracts | 0.23 | 0.25 | **0.31** | +0.07 (-0.02 to +0.16) |

Together with section 5 that is better on six of six collections, and clearly so on four. The old reranker took 9 to 11 seconds per question
here, the new one about 0.6.

## 8. Alternatives, and why they are not the default

| Alternative | What it is | Why not here |
|---|---|---|
| Try every combination | all sizes with all models and all rerankers | Hundreds of setups, for hardly more: in [a study with 162 setups](https://arxiv.org/abs/2505.03452) about ten tries came as far as all of them, and going greedily, knob by knob, was as good as anything cleverer |
| Bayesian or agentic search ([AutoRAG](https://github.com/Marker-Inc-Korea/AutoRAG), [Agentic AutoRAG](https://arxiv.org/pdf/2610.08452)) | a model decides what to try next | Worth it when a try is expensive and there are many knobs. Our tries share vectors and take a minute |
| Judge the *answers* | a language model writes answers with each setup, another one grades them | It measures what you want in the end. But every question costs an answer and a grade per setup, and the noise of both hides small differences. `mw rag eval` does it for one setup |
| Recall@k, nDCG, MRR | the usual scores of search | They count passages, so they cannot compare sizes (section 4) |
| Overlap | how much neighbouring passages share | mw takes a tenth. [A systematic comparison](https://arxiv.org/html/2601.14123v1) found no gain from more |
| Parent and child passages | search small passages, let the model read the larger ones around them | A good idea for texts where small passages lose their topic. It needs a second kind of index; on our list |
| *Semantic chunking* | cut where the topic changes, found by a model | Several times the work while indexing, and no steady gain over cutting at paragraphs in the comparisons we read |
| Contextual retrieval | a language model writes a line about each passage | `mw rag index --contextual`. One call per passage, too slow to compare on a PC. Titles in front are the cheap version, and the study tries them |
| Teach the search model | fine-tune the embedding model or the reranker on your questions | Can gain more than any knob, and needs thousands of questions and a GPU |
| Larger search models | such as Qwen3-Embedding, bge-m3, gte-modernbert | `--embedder NAME` and `--reranker NAME` add any model of Hugging Face to the study. On a CPU, indexing takes hours with many of them |

## 9. What it cannot tell you

- **Whether the answers are right.** The study checks that the language model gets to read the right text, not what it makes of it.
  Try `mw rag eval`, or read twenty answers yourself.
- **What to do when the answer is in no document.** All its questions have one.
- **Questions that need several documents** ("which of our pumps is the lightest?"). A question has one place. The agent mode of
  `mw rag ask` is made for the others.
- **Pictures and scans.** It searches text.
- **A second honest answer from the same questions.** Once you have seen the report and changed something, the locked questions are no longer
  unseen. The report of the next study says so.

## 10. Things to try

1. Write down 20 questions that people really asked you, each with the sentence that answers it, and run the study. Then look
   at `report.md`: what does the size alone do?
2. Look at the questions that no setup answered. Often the document says it in a table, or in a picture.
3. Run `mw rag search "..." --index mw-models/<study>/index` with one of them and see what came first instead.
4. Compare your own favourite model: `--embedder BAAI/bge-base-en-v1.5`, or `--reranker BAAI/bge-reranker-v2-m3` with a GPU.
