# How ColPali (page-image retrieval) works

This page explains what `mw rag index --visual` adds, why searching page *images* can
beat searching extracted text, what it costs, and how to try it. The rules are in
[SPEC.md](../SPEC.md) Q-30 to Q-34; the code is
[`rag/visual.py`](../src/medley_waters/rag/visual.py) and the MaxSim engine it shares
with ColBERT in [`rag/late_interaction.py`](../src/medley_waters/rag/late_interaction.py).
Read [ColBERT](colbert-how-it-works.md) first: ColPali is the same idea applied to
images.

- [1. What text extraction loses](#1-what-text-extraction-loses)
- [2. From a page image to vectors](#2-from-a-page-image-to-vectors)
- [3. Answering from page images](#3-answering-from-page-images)
- [4. Using it](#4-using-it)
- [5. Models and hardware](#5-models-and-hardware)
- [6. Measured](#6-measured)
- [7. Things to try](#7-things-to-try)

---

## 1. What text extraction loses

The text pipeline reads a PDF with pypdf, which returns the characters of each page in
drawing order. That works for running text. It loses:

- **tables**: the cells come out as a stream of numbers, and which number belongs to
  which row and column is gone;
- **charts and diagrams**: the bars, lines and arrows carry the information, and they
  have no text at all (only axis labels survive);
- **layout**: captions, side boxes, headers and footnotes are mixed into the body;
- **scans**: a scanned page has no text layer, so the text pipeline sees an empty page.

Fixing that the classic way means an OCR model, a layout model, a table-structure model
and a captioning model, each with its own errors. ColPali skips all of it: it looks at
the page the way a person does.

## 2. From a page image to vectors

Indexing, for each page:

1. **Render** the PDF page to an image (pypdfium2, 110 dpi) and scale it to at most
   1536 pixels on the long side. Image files (`.png`, `.jpg`, `.webp`) are pages as they
   are. The image is kept as a JPEG in `<index>/pages/`, and the page's text layer too.
2. **Cut the image into patches** (for example 32 x 32 pixel squares, or tiles of 512
   pixels split further), the way a vision transformer sees an image.
3. **Run a vision-language model** over the patches. Because it is a language model
   underneath, the patch vectors live in the same space as word vectors: the patch with
   a bar chart's tallest bar can match the word "highest".
4. **Project every patch to 128 numbers** and normalise: about 700 to 1,000 vectors per
   page, exactly like ColBERT's token vectors.

Asking:

1. Encode the question into one vector per token (with a few padding tokens for
   expansion, as in ColBERT).
2. **MaxSim**: for every query token, its best matching patch on the page; sum. The
   pages with the highest sums win.

Because the score is a sum of per-token best matches, you can see *where* on the page
each query word matched: that is how ColPali's similarity heat maps are drawn.

## 3. Answering from page images

Finding the page is half the job; the answer has to be read from it. So the best pages
go to a model that can see:

- **Claude** (`--llm anthropic`) or **OpenAI** (`--llm openai`): the page images are sent
  with the question, each labelled `[n] (file, page p)`, and the model cites `[n]`.
- **Ollama** with a vision model (for example `ollama pull qwen2.5vl:3b`, then
  `--llm ollama:qwen2.5vl:3b`): medley-waters asks Ollama whether the model has the
  `vision` capability.
- **A local Hugging Face model**: when the answering LLM is local (`hf`), pages go to
  `Qwen/Qwen3-VL-2B-Instruct` on a CPU (`-4B-` on a GPU), or `--vision-model NAME`.
- A model that cannot see images gets each page's text layer instead, and the answer
  says so (`note`, `pages_read_as: "text"`). Images are never sent to it.

The result of `mw rag ask --json` carries `pages_read_as` and `vision_llm`, and every
page source has `kind: "page"`, its `page` number and the `image` path.

## 4. Using it

```bash
pip install -e ".[rag,visual]"
mw rag index ./reports --visual            # text chunks AND page images (both are kept)
mw rag ask "Which region shipped the most units in 2025?" --llm anthropic
mw rag ask "..." --source pages            # only page images
mw rag ask "..." --source text             # only text chunks, as before
mw rag search "..." --source pages         # best pages, with the image path
```

`--source auto` (default) uses **both** on a visual index: the text pipeline's best
chunks followed by the 3 best pages (`--page-top-k`). Pages are not fused with chunks:
a page holds many chunks, so the two lists are not comparable. Re-indexing is
incremental: a PDF whose content did not change keeps its page images and vectors.

From an AI agent (MCP): `rag_index(documents=[...], visual=True)`, then
`rag_search(query, source="pages")` returns page results with the image path, which the
agent can open and read itself, or `rag_ask(question, source="pages")`.

## 5. Models and hardware

| model | size | default for | notes |
|---|---|---|---|
| `vidore/colqwen2.5-v0.2` | 3B (LoRA on Qwen2.5-VL) | a GPU | strong, about 0.1-0.3 s per page on a recent GPU |
| `ModernVBERT/colmodernvbert` | 250M | a CPU | close to models ten times larger; about 12 s per page on a 4-core CPU |
| `vidore/colSmol-256M`, `vidore/colpali-v1.3`, `vidore/colqwen2-v1.0`, ColQwen3 | | `--visual-model NAME` | any model colpali-engine loads |

Page images cost far more than text: on a CPU, a 200-page report takes about 40 minutes
to index with the small model. On a GPU it takes about a minute. The store holds about
900 vectors of 128 numbers per page (about 230 KB) plus the JPEG (about 150-300 KB).

## 6. Measured

Measured with `benchmarks/late_interaction.py vidore` on a slice of **ViDoRe v3, HR
domain**: 5 real European HR and social-policy reports (165 pages, many charts and
tables), 98 English questions, relevance labelled per page by people. Every setup runs
through the real `mw rag` code. Text setups retrieve 20 chunks of the PDF's text layer
(pypdf) and keep the first chunk of each page, so all setups are scored on the same
page list. Machine: 4-core cloud CPU, no GPU.

| setup | nDCG@10 | recall@1 | recall@10 | MRR@10 | seconds per query | index size |
|---|---|---|---|---|---|---|
| BM25 (text layer) | 0.633 | 0.224 | 0.675 | 0.724 | <0.01 | 0.6 MB |
| hybrid BM25 + dense | 0.651 | 0.246 | 0.671 | 0.766 | 0.02 | 0.6 MB |
| hybrid + cross-encoder (**current default**) | **0.719** | **0.286** | **0.717** | **0.814** | 16 | 0.6 MB |
| ColBERT alone on the text layer | 0.665 | 0.246 | 0.684 | 0.754 | 0.12 | 14 MB |
| hybrid, ColBERT reranker | 0.671 | 0.251 | 0.692 | 0.760 | 0.14 | 14 MB |
| ColPali page images (`colmodernvbert`, CPU default) | 0.573 | 0.215 | 0.614 | 0.667 | 0.20 | 68 MB |

What this says:

- **On these reports the text pipeline wins, and the small CPU page model loses.** The
  PDFs are born-digital: their text layer is clean and holds most answers, even the
  numbers behind the charts (as axis labels and table cells). The 250M-parameter
  `colmodernvbert` (0.573) finishes below plain BM25 (0.633). Page-image search pays off
  when the text layer is missing or wrong (scans, slides exported as pictures, charts
  with no labels in text), which this slice has little of.
- **The strong page model was not measured.** `vidore/colqwen2.5-v0.2` (3B), the default
  on a GPU, scores higher on the ViDoRe leaderboards, but it would take several
  hours to index these 165 pages on this CPU. On an NVIDIA machine, run the command
  below with `--visual-model vidore/colqwen2.5-v0.2` to see how it compares.
- **The cross-encoder earns its cost here** (0.651 to 0.719), unlike on the short,
  clean SciFact abstracts (see [ColBERT, section 6](colbert-how-it-works.md#6-measured)),
  where a ColBERT reranker beat it. PDF chunks are long and messy (tables flattened into
  lines of numbers), and reading question and chunk together helps. It is also slow:
  16 s per question on a 4-core CPU, against 0.14 s for the ColBERT reranker. The best
  setup depends on the corpus, which is why `mw rag eval` and `mw rag compare` exist.
- **Cost:** indexing page images took about 12 s per page on the CPU (all 165 pages in
  about 35 minutes), and 0.4 MB per page on disk (vectors plus the JPEG). A question
  costs 0.2 s: only the question is encoded, then MaxSim over the stored vectors.

Reproduce (the dataset holds the PDFs, the questions and the page labels):

```bash
python -c "from huggingface_hub import snapshot_download as s; s('vidore/vidore_v3_hr', repo_type='dataset', local_dir='data/vidore_v3_hr')"
python benchmarks/late_interaction.py vidore --data data/vidore_v3_hr --work work/vidore \
  --docs a_demographic,employment_and_social_developments_in_europe-KE,european_network,research_perspectives,future-oriented \
  --out vidore.json
```

Leave out `--docs` to index the whole HR corpus.

## 7. Things to try

- Ask a question whose answer is in a chart or a table with `--source text` and with
  `--source pages`, and compare the passages each one finds (`mw rag search`).
- Open the page images of the top results (`<index>/pages/`) and the text layer of the
  same page (`mw rag search --json`): what did extraction lose?
- Ask the same question with Claude (`--llm anthropic`) and with the small local
  Qwen3-VL (`--llm hf`) to see what a big vision model reads that a 2B one misses.
