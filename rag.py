"""
rag.py — RAG pipeline: load a document (PDF/txt), chunk it, embed it,
build a FAISS index, and answer questions grounded in the document.

Setup:
    pip install -r requirements.txt
    cp .env.example .env   # then paste your real ANTHROPIC_API_KEY into .env

Usage:
    python rag.py path/to/your_document.pdf "What's in this document?"
"""

import os
import sys

import numpy as np
import faiss
from sentence_transformers import SentenceTransformer
from anthropic import Anthropic
from pypdf import PdfReader
from dotenv import load_dotenv

load_dotenv()  # reads ANTHROPIC_API_KEY from a local .env file, if present

EMBEDDING_MODEL = "all-MiniLM-L6-v2"
CHAT_MODEL = "claude-sonnet-4-6"
CHUNK_SIZE = 400
CHUNK_OVERLAP = 100
TOP_K = 4


def load_text(file_path: str) -> str:
    """Extract raw text from a PDF or plain text/markdown file."""
    if file_path.lower().endswith(".pdf"):
        reader = PdfReader(file_path)
        return "\n".join(page.extract_text() or "" for page in reader.pages)
    with open(file_path, encoding="utf-8", errors="ignore") as f:
        return f.read()


def chunk_text(text: str, chunk_size: int = CHUNK_SIZE, overlap: int = CHUNK_OVERLAP):
    """Split text into overlapping chunks, breaking on sentence/paragraph
    boundaries where possible for cleaner chunks."""
    chunks = []
    start = 0
    while start < len(text):
        end = start + chunk_size
        chunk = text[start:end]
        if end < len(text):
            break_point = max(chunk.rfind(". "), chunk.rfind("\n"))
            if break_point > chunk_size * 0.5:
                chunk = chunk[: break_point + 1]
                end = start + break_point + 1
        if chunk.strip():
            chunks.append(chunk.strip())
        start = end - overlap
    return chunks


class RAGPipeline:
    """Wraps embedding, indexing, retrieval, and generation for one document."""

    def __init__(self):
        self.embedder = SentenceTransformer(EMBEDDING_MODEL)
        self.chunks = []
        self.index = None
        self._client = None

    def build_index(self, file_path: str):
        text = load_text(file_path)
        self.chunks = chunk_text(text)
        if not self.chunks:
            raise ValueError(f"No extractable text found in {file_path}")

        embeddings = self.embedder.encode(self.chunks, normalize_embeddings=True)
        self.index = faiss.IndexFlatIP(embeddings.shape[1])
        self.index.add(np.array(embeddings, dtype="float32"))
        print(f"Indexed {len(self.chunks)} chunks from {file_path}")

    def retrieve(self, query: str, top_k: int = TOP_K):
        if self.index is None:
            raise RuntimeError("No document indexed yet. Call build_index() first.")
        q_vec = self.embedder.encode([query], normalize_embeddings=True)
        _, idxs = self.index.search(np.array(q_vec, dtype="float32"), top_k)
        return [self.chunks[i] for i in idxs[0]]

    def _get_client(self) -> Anthropic:
        if self._client is None:
            api_key = os.environ.get("ANTHROPIC_API_KEY")
            if not api_key:
                raise RuntimeError(
                    "ANTHROPIC_API_KEY not set. Add it to a .env file "
                    "(see .env.example) or export it in your shell."
                )
            self._client = Anthropic(api_key=api_key)
        return self._client

    def answer(self, query: str, top_k: int = TOP_K) -> str:
        retrieved_chunks = self.retrieve(query, top_k)
        context = "\n\n".join(retrieved_chunks)

        prompt = f"""Answer the question using ONLY the context below.
If the answer isn't in the context, say you don't know.

Context:
{context}

Question: {query}"""

        client = self._get_client()
        response = client.messages.create(
            model=CHAT_MODEL,
            max_tokens=400,
            messages=[{"role": "user", "content": prompt}],
        )
        return response.content[0].text


def main():
    if len(sys.argv) < 3:
        print('Usage: python rag.py path/to/document.pdf "your question here"')
        sys.exit(1)

    file_path = sys.argv[1]
    question = " ".join(sys.argv[2:])

    pipeline = RAGPipeline()
    pipeline.build_index(file_path)
    print("\nAnswer:", pipeline.answer(question))


if __name__ == "__main__":
    main()
