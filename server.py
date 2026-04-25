#!/usr/bin/env python3
"""
RAG Demo — Chat with your PDFs

A simple Retrieval-Augmented Generation (RAG) system that lets you chat
with your PDF documents. Uses ChromaDB for vector storage and Ollama
for local LLM inference.

Architecture:
  PDF → Text Extraction → Chunking → Embeddings → ChromaDB
  User Query → Embedding → Similarity Search → Context + LLM → Answer

Usage:
  1. Start Ollama: ollama serve
  2. Pull model: ollama pull llama3.2
  3. Run: python server.py
  4. Open: http://localhost:8000
"""

import os
import json
import hashlib
from pathlib import Path
from datetime import datetime

from fastapi import FastAPI, UploadFile, File, HTTPException
from fastapi.staticfiles import StaticFiles
from fastapi.responses import HTMLResponse, JSONResponse
from pydantic import BaseModel
import uvicorn

# ── Config ──────────────────────────────────────────────────────────────

CONFIG = {
    "ollama_url": os.getenv("OLLAMA_URL", "http://localhost:11434"),
    "embedding_model": os.getenv("EMBEDDING_MODEL", "nomic-embed-text"),
    "llm_model": os.getenv("LLM_MODEL", "llama3.2"),
    "chunk_size": 500,  # characters per chunk
    "chunk_overlap": 50,  # overlap between chunks
    "top_k": 5,  # number of chunks to retrieve
    "data_dir": "./data",
    "db_dir": "./chroma_db",
}

# ── App ─────────────────────────────────────────────────────────────────

app = FastAPI(title="RAG Demo", version="1.0.0")

# ── Models ──────────────────────────────────────────────────────────────

class QueryRequest(BaseModel):
    question: str
    doc_id: str | None = None  # optional: limit to specific document

class QueryResponse(BaseModel):
    answer: str
    sources: list[dict]
    model: str

# ── RAG Engine ──────────────────────────────────────────────────────────

class RAGEngine:
    def __init__(self):
        self.chroma_client = None
        self.collection = None
        self._init_chroma()
    
    def _init_chroma(self):
        """Initialize ChromaDB for vector storage."""
        import chromadb
        from chromadb.config import Settings
        
        self.chroma_client = chromadb.PersistentClient(
            path=CONFIG["db_dir"],
            settings=Settings(anonymized_telemetry=False)
        )
        self.collection = self.chroma_client.get_or_create_collection(
            name="documents",
            metadata={"hnsw:space": "cosine"}
        )
        print(f"[rag] ChromaDB initialized. Documents in collection: {self.collection.count()}")
    
    def _extract_text(self, file_path: str) -> str:
        """Extract text from PDF using PyMuPDF."""
        import fitz  # PyMuPDF
        
        doc = fitz.open(file_path)
        text = ""
        for page in doc:
            text += page.get_text()
        doc.close()
        return text
    
    def _chunk_text(self, text: str) -> list[str]:
        """Split text into overlapping chunks."""
        chunks = []
        start = 0
        while start < len(text):
            end = start + CONFIG["chunk_size"]
            chunk = text[start:end]
            if chunk.strip():
                chunks.append(chunk)
            start = end - CONFIG["chunk_overlap"]
        return chunks
    
    def _get_embedding(self, text: str) -> list[float]:
        """Get embedding from Ollama."""
        import requests
        
        response = requests.post(
            f"{CONFIG['ollama_url']}/api/embeddings",
            json={
                "model": CONFIG["embedding_model"],
                "prompt": text
            }
        )
        response.raise_for_status()
        return response.json()["embedding"]
    
    def _get_embeddings_batch(self, texts: list[str]) -> list[list[float]]:
        """Get embeddings for multiple texts."""
        import requests
        
        response = requests.post(
            f"{CONFIG['ollama_url']}/api/embeddings",
            json={
                "model": CONFIG["embedding_model"],
                "prompts": texts
            }
        )
        response.raise_for_status()
        return [e["embedding"] for e in response.json()["embeddings"]]
    
    def add_document(self, file_path: str, filename: str) -> dict:
        """Process and add a document to the knowledge base."""
        print(f"[rag] Processing: {filename}")
        
        # Extract text
        text = self._extract_text(file_path)
        if not text.strip():
            raise ValueError("No text extracted from PDF")
        
        # Chunk
        chunks = self._chunk_text(text)
        print(f"[rag] Extracted {len(text)} chars, split into {len(chunks)} chunks")
        
        # Generate doc ID
        doc_id = hashlib.md5(f"{filename}_{datetime.now()}".encode()).hexdigest()[:8]
        
        # Get embeddings
        print(f"[rag] Generating embeddings for {len(chunks)} chunks...")
        embeddings = self._get_embeddings_batch(chunks)
        
        # Store in ChromaDB
        ids = [f"{doc_id}_chunk_{i}" for i in range(len(chunks))]
        metadatas = [
            {
                "doc_id": doc_id,
                "filename": filename,
                "chunk_index": i,
                "total_chunks": len(chunks),
            }
            for i in range(len(chunks))
        ]
        
        self.collection.add(
            ids=ids,
            embeddings=embeddings,
            documents=chunks,
            metadatas=metadatas,
        )
        
        print(f"[rag] Added {len(chunks)} chunks to collection")
        
        return {
            "doc_id": doc_id,
            "filename": filename,
            "chunks": len(chunks),
            "total_chars": len(text),
        }
    
    def query(self, question: str, doc_id: str | None = None) -> dict:
        """Query the knowledge base and generate an answer."""
        import requests
        
        # Get query embedding
        query_embedding = self._get_embedding(question)
        
        # Build where filter
        where = {"doc_id": doc_id} if doc_id else None
        
        # Search similar chunks
        results = self.collection.query(
            query_embeddings=[query_embedding],
            n_results=CONFIG["top_k"],
            where=where,
            include=["documents", "metadatas", "distances"],
        )
        
        # Format context
        context_parts = []
        sources = []
        for i, (doc, meta, dist) in enumerate(zip(
            results["documents"][0],
            results["metadatas"][0],
            results["distances"][0],
        )):
            context_parts.append(f"[{i+1}] {doc}")
            sources.append({
                "chunk": i + 1,
                "filename": meta["filename"],
                "doc_id": meta["doc_id"],
                "relevance": round(1 - dist, 3),  # convert distance to similarity
                "preview": doc[:150] + "..." if len(doc) > 150 else doc,
            })
        
        context = "\n\n".join(context_parts)
        
        # Generate answer with LLM
        prompt = f"""You are a helpful assistant that answers questions based on the provided context.

Context from documents:
---
{context}
---

Question: {question}

Answer the question based only on the context above. If the answer is not in the context, say "I don't have enough information to answer that question." Be concise and cite which document chunks support your answer."""

        response = requests.post(
            f"{CONFIG['ollama_url']}/api/generate",
            json={
                "model": CONFIG["llm_model"],
                "prompt": prompt,
                "stream": False,
                "options": {
                    "temperature": 0.3,
                    "num_ctx": 4096,
                }
            }
        )
        response.raise_for_status()
        
        answer = response.json()["response"]
        
        return {
            "answer": answer,
            "sources": sources,
            "model": CONFIG["llm_model"],
        }
    
    def list_documents(self) -> list[dict]:
        """List all documents in the knowledge base."""
        # Get unique doc_ids
        all_data = self.collection.get(include=["metadatas"])
        
        docs = {}
        for meta in all_data["metadatas"]:
            doc_id = meta["doc_id"]
            if doc_id not in docs:
                docs[doc_id] = {
                    "doc_id": doc_id,
                    "filename": meta["filename"],
                    "chunks": meta["total_chunks"],
                }
        
        return list(docs.values())
    
    def delete_document(self, doc_id: str) -> bool:
        """Delete a document from the knowledge base."""
        # Get all chunk IDs for this doc
        all_data = self.collection.get(
            where={"doc_id": doc_id},
            include=["metadatas"]
        )
        
        if not all_data["ids"]:
            return False
        
        self.collection.delete(ids=all_data["ids"])
        print(f"[rag] Deleted {len(all_data['ids'])} chunks for doc {doc_id}")
        return True


# ── Initialize ──────────────────────────────────────────────────────────

engine = RAGEngine()

# ── Routes ──────────────────────────────────────────────────────────────

@app.get("/", response_class=HTMLResponse)
async def root():
    """Serve the web UI."""
    html_path = Path(__file__).parent / "index.html"
    if html_path.exists():
        return HTMLResponse(html_path.read_text(encoding="utf-8"))
    return HTMLResponse("<h1>RAG Demo</h1><p>UI not found. Use /docs for API.</p>")

@app.post("/upload")
async def upload_file(file: UploadFile = File(...)):
    """Upload and process a PDF document."""
    if not file.filename.endswith(".pdf"):
        raise HTTPException(400, "Only PDF files are supported")
    
    # Save uploaded file
    upload_dir = Path(CONFIG["data_dir"])
    upload_dir.mkdir(parents=True, exist_ok=True)
    
    file_path = upload_dir / file.filename
    with open(file_path, "wb") as f:
        content = await file.read()
        f.write(content)
    
    try:
        result = engine.add_document(str(file_path), file.filename)
        return JSONResponse(result)
    except Exception as e:
        raise HTTPException(500, f"Error processing document: {str(e)}")

@app.post("/query", response_model=QueryResponse)
async def query_documents(req: QueryRequest):
    """Ask a question about the uploaded documents."""
    if engine.collection.count() == 0:
        raise HTTPException(400, "No documents in knowledge base. Upload a PDF first.")
    
    try:
        result = engine.query(req.question, req.doc_id)
        return QueryResponse(**result)
    except Exception as e:
        raise HTTPException(500, f"Error generating answer: {str(e)}")

@app.get("/documents")
async def list_documents():
    """List all documents in the knowledge base."""
    return {"documents": engine.list_documents()}

@app.delete("/documents/{doc_id}")
async def delete_document(doc_id: str):
    """Delete a document from the knowledge base."""
    if engine.delete_document(doc_id):
        return {"deleted": doc_id}
    raise HTTPException(404, "Document not found")

@app.get("/health")
async def health():
    """Health check endpoint."""
    import requests
    try:
        resp = requests.get(f"{CONFIG['ollama_url']}/api/tags", timeout=5)
        ollama_ok = resp.status_code == 200
    except:
        ollama_ok = False
    
    return {
        "status": "ok" if ollama_ok else "degraded",
        "ollama": ollama_ok,
        "documents": engine.collection.count(),
        "model": CONFIG["llm_model"],
    }

# ── Main ────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    print("=" * 60)
    print("  RAG Demo — Chat with your PDFs")
    print(f"  Ollama: {CONFIG['ollama_url']}")
    print(f"  Model:  {CONFIG['llm_model']}")
    print(f"  Embed:  {CONFIG['embedding_model']}")
    print("=" * 60)
    print()
    
    uvicorn.run(app, host="0.0.0.0", port=8000)
