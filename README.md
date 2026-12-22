# Nigerian Law AI

## Overview

Nigerian Law AI is a FastAPI app for asking plain-language questions about a local collection of Nigerian statutes. It retrieves excerpts before asking an OpenRouter model to answer from them. You can also search the excerpts directly without calling the language model.

## Problem Statement

Finding a relevant section can be difficult when you know the question but not the statute or section number. A generated answer alone doesn't tell you what the law says or whether the collection covers the question. This tool lets readers see the passages that were retrieved and check the source wording themselves.

**Key Features**

- Look up a named section or search by meaning across the indexed statutes.
- Ask a question in the web chat and inspect numbered excerpts with source, section, and page information.
- Search directly through the API without a model call, or use the local retrieval CLI without an OpenRouter key.

The database is limited; this is legal information, not legal advice.

## Tech Stack

- Python, FastAPI, and Uvicorn for the API; plain HTML, CSS, and JavaScript for the chat UI.
- Sentence Transformers (`all-MiniLM-L6-v2`) and NumPy for local semantic search.
- pypdf, Poppler, and Tesseract for extracting or regenerating source text.
- OpenRouter through the OpenAI Python SDK for generated answers.

## Deployment

Local operation is documented below. The repository does not include a hosting configuration or public deployment URL. The FastAPI server serves both the API and the static chat at `/ui/` and requires an OpenRouter key at startup.

## Architecture & Design Decisions

**Retrieve → Ground → Verify:** [`retrieval.py`](retrieval.py) searches the local index. [`main.py`](main.py) sends the question and numbered excerpts to the model, asking it to answer only from those excerpts and cite them as `[1]`, `[2]`, etc. If nothing is retrieved, the API returns a no-information response without calling the model. If an answer lacks valid citations or cites a number outside the supplied excerpts, the API replaces the displayed answer with a fallback and returns source passages. This checks **citation numbers**, not whether an excerpt actually supports a claim.

### What is indexed?

The configured inputs are [`CHUNK_FILES`](config.py) and [`data/laws.json`](data/laws.json) (currently empty). The ranges below describe the source scope, not a guarantee that every section is independently searchable or that the text reflects later amendments.

| Source | Scope and caveats |
| --- | --- |
| Constitution of the Federal Republic of Nigeria 1999 | Amendments through 2011 in the source edition; the chunker includes sections and schedule material. |
| Criminal Code Act | Sections 1–521, including lettered sections. |
| Evidence Act 2011 | Sections 1–259 are the source scope. The bundled chunks have 171 distinct section references: some section boundaries are lost in OCR, and the chunker notes that text can end up in the preceding section. The old Cap E14 chunks are not indexed, and the root-level 2023 amendment PDF is not a configured input. |
| Labour Act | Sections 1–92. Extracted from a PDF with an OCR text layer; wording can be misread. |
| Administration of Criminal Justice Act 2015 (ACJA) | Sections 1–495; the schedule of court forms is excluded. |
| Nigeria Data Protection Act 2023 (NDPA) | Sections 1–66; OCR from a scanned PDF. |
| Nigeria Police Act 2020 | 128 of 142 sections recovered from a three-column scanned PDF using OCR; the schedule is excluded. |

See the [Evidence Act](chunk_evidence_act_2011.py), [Labour Act](chunk_labour_act.py), [NDPA](chunk_ndpa.py), and [Police Act](chunk_police_act.py) chunkers for source-specific limitations. Double-check precise wording against a clean authoritative copy, especially for OCR sources. A PDF being present at the repository root does not make it searchable.

### Data flow

```mermaid
flowchart TD
    constitution["Constitution PDF"] --> extract["extract_law.py"]
    extract --> raw["data/constitution.txt (page-marked text)"]
    raw --> constitutionChunker["chunk_constitution.py"]
    acts["Other configured statute PDFs"] --> actChunkers["Act-specific chunk_*.py (pdftotext or OCR)"]
    constitutionChunker --> chunks["data/*_chunks.jsonl (only CHUNK_FILES)"]
    actChunkers --> chunks
    chunks --> build["build_index.py (normalize records and embed)"]
    laws["data/laws.json"] --> build
    build --> index["data/index: records.jsonl, embeddings.npy, meta.json"]
    index --> retrieve["retrieval.py (rank and expand passages)"]
    retrieve --> api["main.py (FastAPI)"]
    ui["Static chat at /ui/"] -->|POST /ask| api
    api -->|Question and numbered excerpts, if any| llm["OpenRouter LLM"]
    llm -->|Answer for citation check| api
```

### Chunking, embeddings, and retrieval

1. **Extract and split by section.** [`extract_law.py`](extract_law.py) uses `pypdf` to extract the Constitution with page markers. [`chunk_constitution.py`](chunk_constitution.py) separates Constitute topic tags from the law text and packs paragraphs within each section or schedule group. The other chunkers handle their own PDFs and split long sections at punctuation or word boundaries where possible. `MAX_CHUNK_CHARS = 700` is the target for text pieces, leaving room for headings and metadata in MiniLM's roughly 256-token input window; it is not a token limit or a guarantee against truncation.
2. **Build one index.** [`build_index.py`](build_index.py) converts chunk rows and any `laws.json` entries to a common record format. It embeds the source name, reference, title and up to five topic tags before the passage text using `all-MiniLM-L6-v2`. The tags help matching and are not appended to the passage text shown as law. The build writes records and normalized NumPy vectors in the same order, plus the model name and record count in `meta.json`.
3. **Rank and expand.** The retriever embeds the question with the same model and normalizes it; a dot product against the unit-length index vectors gives cosine similarity. Semantic hits need `MIN_SCORE = 0.30`, and the default `TOP_K = 5`. An explicit reference like “section 37” is tried first at score `1.0`, bypassing the semantic threshold; a named-law hint such as “Constitution”, “ACJA” or “NDPA” limits that exact-reference lookup to the named source, not the semantic search.
4. **Keep the surrounding section.** Within the remaining slots, the retriever expands up to `EXPAND_TOP_SECTIONS = 3` distinct matches by grouping on source and reference, restoring chunk order and removing identical text. It truncates merged passages using `MAX_SECTION_CHARS = 2500` and fills remaining slots with individual chunks. `MAX_CONTEXT_CHARS = 6000` is a running passage-text budget: the semantic passes stop adding once it is spent, rather than trimming each new passage to the remaining budget. Explicit matches are added before that budget check.

First record in [`data/index/records.jsonl`](data/index/records.jsonl), with only `text` shortened:

```json
{
  "id": "constitution-1-0",
  "source": "Constitution of the Federal Republic of Nigeria 1999 (as amended through 2011)",
  "reference": "Section 1",
  "title": "Chapter I: General Provisions > Part I: Federal Republic of Nigeria",
  "topics": ["Constitutionality of legislation"],
  "chapter": null,
  "pages": "5-5",
  "jurisdiction": "Federal",
  "text": "(1) This Constitution is Supreme and its provisions shall have binding force on the authorities and persons throughout the Federal Republic of Nigeria...."
}
```

### Run locally

From the repository root:

```sh
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
```

The index is checked in. Retrieval still needs the Sentence Transformers model, so allow it to download on first use if it is not already cached. To rebuild after changing any configured chunks, `data/laws.json`, or the embedding model, run `python build_index.py`. It skips missing chunk files with a warning. No OpenRouter key is needed for indexing or standalone retrieval.

**PDF regeneration is separate from rebuilding the index.** The Constitution entry point (`python extract_law.py`) expects `data/constitution.pdf`, while the checked-in copy is at the root. A scratch extraction of that PDF with `pypdf 7.2.0` yielded 183 pages, but `chunk_constitution.py` then reported that it could not find the preamble: the parser treated its first line as a topic tag. Running the chunker on the checked-in `data/constitution.txt` in scratch instead produced 101 chunks, not the bundled 844. Use the checked-in `data/constitution_chunks.jsonl` for index rebuilds rather than overwriting it with either route.

The other active chunkers read `data/criminal_code.pdf`, `data/evidence_act_2011.pdf`, `data/labour_act.pdf`, `data/acja.pdf`, `data/ndpa.pdf`, and `data/police_act.pdf`, respectively; these paths are not populated in a fresh checkout. For example, the Evidence Act 2011 chunker documents the root-level `ng055en_1.pdf` as its source. For re-extracting the other statutes, the scripts use Poppler (`pdftotext` or PDF rasterization); the Evidence Act 2011, NDPA and Police Act chunkers also need Tesseract. On Ubuntu these tools come from `poppler-utils` and `tesseract-ocr`.

**To start the web app**, set `OPENROUTER_API_KEY` in the environment or in a local `.env` file:

```dotenv
OPENROUTER_API_KEY=your-key
# Optional model override (shown with its default):
LLM_MODEL=liquid/lfm-2.5-2.6b:free
```

```sh
uvicorn main:app --reload
```

Open the [chat UI](http://127.0.0.1:8000/ui/) or [API docs](http://127.0.0.1:8000/docs). The app checks for a key at startup, so even its retrieval-only HTTP route needs the app to have a key configured. For keyless retrieval, use `Retriever().search(...)` as below or run `python retrieval.py "your question"` to inspect matches. The CLI deliberately sets `min_score=0.0` for tuning and can show results the API would discard.

#### HTTP API

| Endpoint | Request | Response |
| --- | --- | --- |
| `GET /` | No parameters | `{message, records}`: status message and indexed record count. |
| `GET /laws` | No parameters | List of `{id, source, reference, title}` objects, one per record. |
| `GET /laws/search` | Query string: `query` (required), `top_k` (optional integer, 1–10, default 5) | List of index records with `score`, `expanded`, and `truncated` added; empty when nothing matches. No LLM call. |
| `POST /ask` | JSON `{"question": "What does section 37 of the Constitution say?"}` (3–500 characters) | `{question, answer, grounded, sources, disclaimer}`. Each source has `{n, source, reference, title, pages, score, text}`. A no-information response has empty `sources`; if citation verification fails, the response also includes `raw_model_answer` and `warning`. An OpenRouter request failure caught by the app returns HTTP 502 with `detail`. |

### Sample queries: actual retrieval output

These are local retrieval results from the checked-in index, **not generated legal answers**. The script uses the same default score cutoff as the API. It prints the top two of the returned passages, rounds scores to three decimals, and collapses whitespace and clips long excerpts at 240 characters. OCR artifacts are left as retrieved.

```sh
python - <<'PY'
import numpy as np
from config import MIN_SCORE
from retrieval import Retriever

r = Retriever()
for q in [
    "What does the Nigerian Constitution say about the right to privacy?",
    "When must an arrested person be released on bail under the ACJA?",
    "Can I withdraw my consent under the NDPA?",
    "What is the minimum age for employment under the Labour Act?",
    "How do I frost a chocolate cupcake?",
]:
    hits = r.search(q)
    print(f"\n{q}\npassages={len(hits)}")
    for hit in hits[:2]:
        print(f'{hit["score"]:.3f} | {hit["source"]} | {hit["reference"]} | {hit["title"]} | pages {hit["pages"]}')
        excerpt = " ".join(hit["text"].split())
        print(excerpt[:240] + ("..." if len(excerpt) > 240 else ""))
    if not hits:
        v = r.model.encode([q], normalize_embeddings=True)[0]
        print(f"best cosine={np.max(r.embeddings @ v):.3f}; MIN_SCORE={MIN_SCORE:.2f}")
PY
```

```text
What does the Nigerian Constitution say about the right to privacy?
passages=5
0.825 | Constitution of the Federal Republic of Nigeria 1999 (as amended through 2011) | Section 37 | Chapter IV: Fundamental Rights | pages 27-27
The privacy of citizens, their homes, correspondence, telephone conversations and telegraphic communications is hereby guaranteed and protected.
0.744 | Constitution of the Federal Republic of Nigeria 1999 (as amended through 2011) | Section 39 | Chapter IV: Fundamental Rights | pages 27-28
(1) Every person shall be entitled to freedom of expression, including freedom to hold opinions and to receive and impart ideas and information without interference. (2) Without prejudice to the generality of subsection (1) of this section,...

When must an arrested person be released on bail under the ACJA?
passages=5
0.825 | Administration of Criminal Justice Act, 2015 (ACJA) | Section 30 | Part 2: ARREST, BAIL AND PREVENTIVE JUSTICE - Release on bail of a suspect arrested without warrant. | pages 34-35
Release on bail of a suspect arrested without warrant. (1) Where a suspect has been taken into police custody without a warrant for an offence other than an offence punishable with death, an officer in charge of a police station shall inqui...
0.802 | Administration of Criminal Justice Act, 2015 (ACJA) | Section 31 | Part 2: ARREST, BAIL AND PREVENTIVE JUSTICE - Power to release on bail before charge is accepted. | pages 35-35
Power to release on bail before charge is accepted. (1) Where a suspect is taken into custody, and it appears to the officer that the inquiry into the case cannot be completed forthwith, he may discharge the suspect on his entering into a r...

Can I withdraw my consent under the NDPA?
passages=5
0.423 | Nigeria Data Protection Act, 2023 - OCR source (scanned PDF), see caveat | Section 26 | PART V — PRINCIPLES AND LAWFUL BASIS GOVERNING PROCESSING OF - Consent | pages 17-18
Consent (1) A data controller shall bear the burden of proor Lor establishing a dala suojeéct s Vonsent (2) In determining whether consent was freely and intentionally given, account shall be taken of whether, the performance of a contract,...
0.419 | Nigeria Data Protection Act, 2023 - OCR source (scanned PDF), see caveat | Section 35 | PART VI— RIGHTS OF A DATA SUBJECT - Withdrawal of consent | pages 24-24
Withdrawal of consent (1) A data subject shall have the right to withdraw, at any time, consent to the processing Withdrawal of . consent of personal data under this Act. | (2) The data controller shall ensure that it is as easy for the dat...

What is the minimum age for employment under the Labour Act?
passages=3
0.673 | Labour Act (Chapter L1 Laws of the Federation of Nigeria 2004) - OCR source, see caveat | Section 59 | PART Ill: Special classes of worker and miscellaneous special provisions | pages 32-33
General (1) No child shall(a) be employed or work in any capacity except where he is employed by a member of his fantily on light work of an agricultural, horticultural or domestic character approved by the Minister; or (b) be required in a...
0.664 | Labour Act (Chapter L1 Laws of the Federation of Nigeria 2004) - OCR source, see caveat | Section 49 | PART Ill: Special classes of worker and miscellaneous special provisions | pages 28-28
Contracts of apprenticeship (I) The parent or, in the case of an orphan, the guardian of a young person above the age of twelve years and under the age of sixteen years may, with the consent of that person testified by his execution of a wr...

How do I frost a chocolate cupcake?
passages=0
best cosine=0.179; MIN_SCORE=0.30
```

No OpenRouter key was available for this run, so no model-generated answers are included. Importing the app with `env -u OPENROUTER_API_KEY python -c 'import main'` and no `.env` produced this startup error (last line of the traceback):

```text
RuntimeError: OPENROUTER_API_KEY is not set. Create a file named '.env' (with the dot) containing:  OPENROUTER_API_KEY=your-key
```

## Current Status

The chat UI, retrieval API, and citation-checked Q&A are implemented. The checked-in index has 3,491 records from seven sources, with the coverage and OCR limits listed above. The [sample queries](#sample-queries-actual-retrieval-output) demonstrate retrieval separately from model generation.

## Future Improvements

- Make the Constitution extraction and chunking reproducible from the bundled PDF before replacing the current chunks.
- Re-index OCR-heavy sources from cleaner copies where available and check for sections lost or joined during extraction.

## Why This Project Exists

Statute research should let readers start with a plain-language question and end with text they can verify. Showing what was retrieved, and where the collection falls short, gives readers a starting point without presenting generated text as legal advice.

## Author

Built by [Moses Agiga Ikpe](https://github.com/Hash-Noone), who lists Nigerian Law AI on his [portfolio page](https://github.com/Hash-Noone/learn2earn-agreement-rag/blob/main/static/about.html).
