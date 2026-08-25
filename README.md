# RAG Pipeline — PDF Question Answering

A minimal but complete Retrieval-Augmented Generation (RAG) pipeline: load a
PDF or text file, chunk it, embed it locally, index it with FAISS, and
answer questions grounded in the document using Claude.

## How it works

1. **Load** — extracts raw text from a PDF (`pypdf`) or plain text file.
2. **Chunk** — splits the text into ~400-character overlapping chunks,
   breaking on sentence/paragraph boundaries where possible so chunks stay
   coherent rather than cutting mid-sentence.
3. **Embed** — each chunk is turned into a vector using a local,
   free embedding model (`all-MiniLM-L6-v2`), so indexing costs nothing and
   requires no API key.
4. **Index** — vectors are stored in a FAISS `IndexFlatIP` (cosine similarity
   via inner product on normalized vectors) for fast similarity search.
5. **Retrieve + Generate** — at query time, the question is embedded, the
   top-k most similar chunks are retrieved, and those chunks are injected
   into a prompt that instructs Claude to answer only from that context
   (or say "I don't know" if the answer isn't there).

## Setup

```bash
pip install -r requirements.txt
cp .env.example .env
# then edit .env and paste your real key (get one at console.anthropic.com)
```

## Usage

```bash
python rag.py path/to/your_document.pdf "What is this document about?"
```

Or use it as a module:

```python
from rag import RAGPipeline

pipeline = RAGPipeline()
pipeline.build_index("resume.pdf")
print(pipeline.answer("What's my education background?"))
```

## Design decisions

- **Local embeddings over hosted ones** — keeps the ingestion step free and
  private (no document text leaves your machine until the final generation
  call), at the cost of somewhat lower retrieval quality than a stronger
  hosted embedding model.
- **FAISS `IndexFlatIP` over a managed vector DB** — exact search, no
  external service, good enough for single-document / small-corpus use.
  Doesn't persist between runs — for that, swap in Chroma or another
  persistent store.
- **Sentence-boundary-aware chunking** — a naive fixed-size split can cut a
  sentence in half, which hurts both embedding quality and readability of
  retrieved context. This chunker looks for the nearest `. ` or `\n` before
  the cutoff, when there is one.

## Known limitations (things I'd fix for production)

- Index is rebuilt from scratch on every run — no persistence.
- No source citation — with multiple documents, chunks should carry
  metadata (filename, page number) so answers can cite where they came from.
- No reranking step — retrieval is pure vector similarity, no second pass
  to improve precision on the top results.
- No evaluation harness yet — no automated way to check retrieval accuracy
  against a known set of question/answer pairs.

## Security

`.env` is git-ignored — never commit your real API key. Only `.env.example`
(a placeholder) is tracked in this repo.
