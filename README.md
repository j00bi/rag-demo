# 📚 RAG Demo — Chat with your PDFs

**A simple Retrieval-Augmented Generation (RAG) system that lets you chat with your PDF documents.**

Upload PDFs, ask questions, and get AI-powered answers based on your document content. Uses ChromaDB for vector storage and Ollama for local LLM inference — no data leaves your machine.

[![Python 3.10+](https://img.shields.io/badge/python-3.10+-blue.svg)](https://www.python.org/downloads/)
[![License: MIT](https://img.shields.io/badge/license-MIT-green.svg)](LICENSE)
[![Docker](https://img.shields.io/badge/docker-ready-2496ED.svg?logo=docker)](Dockerfile)

---

## ✨ Features

- **PDF chat** — Upload PDFs and ask questions about their content
- **Local inference** — Runs entirely on your machine with Ollama
- **Vector search** — ChromaDB for fast similarity search
- **Source citations** — See which document chunks support each answer
- **Web UI** — Clean, dark-themed interface
- **Docker support** — One-command deployment

## 🏗️ Architecture

```
┌─────────────────────────────────────────────────────────────┐
│                      User Interface                         │
│                   (HTML + JavaScript)                       │
└─────────────────────────┬───────────────────────────────────┘
                          │
                          ▼
┌─────────────────────────────────────────────────────────────┐
│                     FastAPI Server                          │
│                    (server.py)                              │
└─────────┬───────────────────────────────────┬───────────────┘
          │                                   │
          ▼                                   ▼
┌─────────────────────┐           ┌─────────────────────────┐
│    ChromaDB         │           │       Ollama            │
│  (Vector Store)     │           │   (LLM + Embeddings)    │
│                     │           │                         │
│  - Document chunks  │           │  - nomic-embed-text     │
│  - Embeddings       │           │  - llama3.2             │
│  - Metadata         │           │                         │
└─────────────────────┘           └─────────────────────────┘
```

## 🚀 Quick Start

### Prerequisites

1. **Ollama** — Install from [ollama.ai](https://ollama.ai)
2. **Pull models:**
   ```bash
   ollama pull llama3.2
   ollama pull nomic-embed-text
   ```

### Option 1: Docker (Recommended)

```bash
# Build and run
docker build -t rag-demo .
docker run -p 8000:8000 -v ollama:/root/.ollama rag-demo
```

### Option 2: Manual Setup

```bash
# Clone the repo
git clone https://github.com/j00bi/rag-demo.git
cd rag-demo

# Install dependencies
pip install -r requirements.txt

# Start Ollama (in another terminal)
ollama serve

# Run the server
python server.py
```

### Usage

1. Open http://localhost:8000
2. Upload a PDF document
3. Ask questions about its content
4. Get AI-powered answers with source citations

## ⚙️ Configuration

Environment variables:

| Variable | Default | Description |
|----------|---------|-------------|
| `OLLAMA_URL` | `http://localhost:11434` | Ollama server URL |
| `LLM_MODEL` | `llama3.2` | LLM model for generation |
| `EMBEDDING_MODEL` | `nomic-embed-text` | Embedding model |

## 📁 Project Structure

```
rag-demo/
├── server.py           # FastAPI server + RAG engine
├── index.html          # Web UI
├── requirements.txt    # Python dependencies
├── Dockerfile          # Docker deployment
├── LICENSE             # MIT License
└── README.md           # This file
```

## 🔧 How It Works

1. **Upload** — PDF is uploaded and text is extracted using PyMuPDF
2. **Chunking** — Text split into 500-character chunks with 50-character overlap
3. **Embedding** — Chunks embedded using Ollama's nomic-embed-text model
4. **Storage** — Embeddings stored in ChromaDB with metadata
5. **Query** — User question embedded and相似 chunks retrieved
6. **Generation** — Context + question sent to LLM for answer generation

## 🛠️ Tech Stack

- **Backend:** Python 3.10+, FastAPI, Uvicorn
- **Vector DB:** ChromaDB (persistent)
- **LLM:** Ollama (llama3.2)
- **Embeddings:** Ollama (nomic-embed-text)
- **PDF Processing:** PyMuPDF
- **Frontend:** Vanilla HTML/CSS/JS

## 📄 License

MIT License — see [LICENSE](LICENSE) for details.

## 🤝 Contributing

Contributions welcome! Feel free to open issues or submit PRs.

---

**Built with ❤️ by [Husni Sarafi](https://github.com/j00bi)**
