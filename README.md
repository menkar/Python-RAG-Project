<div align="center">

# 🧠 MenkarAI — Document Intelligence Platform

**A production-grade Retrieval-Augmented Generation (RAG) system with an interactive AI chat interface**

[![Python](https://img.shields.io/badge/Python-3.10%2B-3776AB?style=for-the-badge&logo=python&logoColor=white)](https://python.org)
[![Streamlit](https://img.shields.io/badge/Streamlit-1.58-FF4B4B?style=for-the-badge&logo=streamlit&logoColor=white)](https://streamlit.io)
[![LangChain](https://img.shields.io/badge/LangChain-Latest-1C3C3C?style=for-the-badge&logo=langchain&logoColor=white)](https://langchain.com)
[![MistralAI](https://img.shields.io/badge/Mistral_AI-Small_2506-FF7000?style=for-the-badge)](https://mistral.ai)
[![ChromaDB](https://img.shields.io/badge/ChromaDB-Vector_Store-8B5CF6?style=for-the-badge)](https://trychroma.com)
[![License](https://img.shields.io/badge/License-MIT-10B981?style=for-the-badge)](LICENSE)

> Upload any PDF document, index it into a semantic vector database, and chat with it using state-of-the-art AI — all inside a sleek, dark-themed web interface.

</div>

---

## 📸 Application Screenshots

<table>
<tr>
<td align="center" width="50%">

**🏠 Main Dashboard**

![Main Dashboard](assets/c__Users_ClassInTown_AppData_Roaming_Cursor_User_workspaceStorage_dda2aa5348cb7e63818bbb717aa7213c_images_image-b07b7af1-a615-49e1-85c9-f5f8c91d9fb3.png)

*Clean two-panel layout — upload controls on the left, AI chat on the right*

</td>
<td align="center" width="50%">

**🔒 Safe Delete Confirmation**

![Delete Confirmation](assets/c__Users_ClassInTown_AppData_Roaming_Cursor_User_workspaceStorage_dda2aa5348cb7e63818bbb717aa7213c_images_image-56bc43c8-b335-4c85-9982-cfccf804b020.png)

*Confirmation dialog before any destructive action*

</td>
</tr>
<tr>
<td align="center" width="50%">

**⚡ PDF Processing & Indexing**

![Processing](assets/c__Users_ClassInTown_AppData_Roaming_Cursor_User_workspaceStorage_dda2aa5348cb7e63818bbb717aa7213c_images_image-8280c8b7-4a2b-4b70-a202-df587e301a65.png)

*Real-time progress bar while chunking and embedding the document*

</td>
<td align="center" width="50%">

**✅ Indexing Complete**

![Indexing Complete](assets/c__Users_ClassInTown_AppData_Roaming_Cursor_User_workspaceStorage_dda2aa5348cb7e63818bbb717aa7213c_images_image-f32a2a5b-84fa-4ea5-9dce-182505896f1a.png)

*Success summary: 534 pages · 1145 chunks indexed into ChromaDB*

</td>
</tr>
<tr>
<td align="center">

**💬 AI Chat with Source References**

![AI Chat](assets/c__Users_ClassInTown_AppData_Roaming_Cursor_User_workspaceStorage_dda2aa5348cb7e63818bbb717aa7213c_images_image-f68d6268-7eeb-4f10-b114-dd2f7df3db14.png)

*Contextual AI responses grounded in your document, with expandable source chunk references*

</td>
</tr>
</table>

---

## 📋 Table of Contents

- [Overview](#-overview)
- [Architecture](#-architecture)
- [Key Features](#-key-features)
- [Tech Stack](#-tech-stack)
- [Project Structure](#-project-structure)
- [Installation & Setup](#-installation--setup)
- [Running the Application](#-running-the-application)
- [How It Works](#-how-it-works)
- [RAG Pipeline Deep Dive](#-rag-pipeline-deep-dive)
- [Retrieval Strategies](#-retrieval-strategies)
- [UI Walkthrough](#-ui-walkthrough)
- [Configuration](#-configuration)
- [Author](#-author)

---

## 🔍 Overview

**MenkarAI** is a full-stack Retrieval-Augmented Generation (RAG) application that allows you to upload PDF documents and ask natural-language questions about them. The system uses semantic search to retrieve the most relevant passages from your documents and passes them as context to a large language model (LLM) to generate accurate, grounded answers.

Unlike generic chatbots, MenkarAI **never hallucuates from general training data** — it answers only from the documents you provide, and cites its sources with every response.

---

## 🏗️ Architecture

```
┌─────────────────────────────────────────────────────────────────┐
│                        MenkarAI System                           │
│                                                                   │
│  ┌──────────────┐    ┌──────────────┐    ┌──────────────────┐   │
│  │  PDF Upload  │───▶│  Text Splitter│───▶│ MistralAI        │   │
│  │  (PyPDFLoader│    │  (Recursive   │    │ Embeddings       │   │
│  │   via UI)    │    │   Char Split) │    │ (1024-dim)       │   │
│  └──────────────┘    └──────────────┘    └────────┬─────────┘   │
│                                                    │              │
│                                                    ▼              │
│  ┌──────────────────────────────────────────────────────────┐   │
│  │              ChromaDB  (Persistent Vector Store)          │   │
│  │              chroma_db/  — cosine similarity index        │   │
│  └──────────────────────────┬─────────────────────────────┘    │
│                              │                                    │
│  ┌───────────┐               │   MMR Retrieval (k=4)             │
│  │  User     │──── query ───▶│◀─────────────────────────        │
│  │  Question │               ▼                                    │
│  └───────────┘    ┌─────────────────┐                           │
│                   │  Relevant Chunks │                           │
│                   │  (context)       │                           │
│                   └────────┬────────┘                           │
│                            │                                      │
│                            ▼                                      │
│                   ┌─────────────────┐    ┌───────────────────┐  │
│                   │  Prompt Template │───▶│  Mistral Small    │  │
│                   │  (System +       │    │  2506  (LLM)      │  │
│                   │   Human msg)     │    └────────┬──────────┘  │
│                   └─────────────────┘             │              │
│                                                    ▼              │
│                                         ┌──────────────────┐    │
│                                         │  Grounded Answer  │    │
│                                         │  + Source Refs    │    │
│                                         └──────────────────┘    │
└─────────────────────────────────────────────────────────────────┘
```

---

## ✨ Key Features

### 📄 Document Management
| Feature | Description |
|---|---|
| **PDF Upload** | Drag-and-drop or click-to-browse PDF upload via Streamlit's file uploader |
| **Auto Chunking** | Recursive character text splitter with 1000-char chunks and 200-char overlap |
| **Batch Indexing** | All chunks are embedded and stored in ChromaDB with a single click |
| **Duplicate Detection** | Detects already-indexed documents within the session to prevent re-indexing |
| **Progress Tracking** | Real-time animated progress bar during processing and vector store saving |
| **Index Summary** | After indexing shows exact page count and chunk count for each document |

### 💬 AI Chat Interface
| Feature | Description |
|---|---|
| **Contextual Q&A** | Answers grounded strictly in uploaded document content |
| **Chat History** | Persistent full conversation history with alternating user/AI bubbles |
| **Source References** | Expandable panel showing the exact document chunks used to generate each answer |
| **Chunk Count Badge** | Shows how many context chunks were retrieved per answer |
| **Out-of-scope Guard** | Responds with *"I could not find the answer in the document"* when answer is unavailable |
| **Real-time Streaming UI** | Smooth loading states during LLM inference |

### 🗄️ Vector Database Management
| Feature | Description |
|---|---|
| **Persistent Storage** | ChromaDB persists to disk (`chroma_db/` directory) across sessions |
| **Live Metrics** | Dashboard cards show live Queries, Docs, Chunks, and DB status |
| **Clear DB** | One-click database wipe with a safety confirmation dialog |
| **Clear Chat** | Clears conversation history without touching the vector store |

### 🎨 Professional UI/UX
| Feature | Description |
|---|---|
| **Dark Theme** | Deep navy `#050d1a` background with cyan/blue accent palette |
| **Two-Panel Layout** | Controls panel (left) + Chat panel (right) — no hidden sidebar |
| **Responsive Design** | Adapts to different screen widths |
| **Custom Typography** | Inter font family throughout with consistent sizing hierarchy |
| **Animated Elements** | Gradient progress bars, hover effects on buttons and cards |
| **Footer** | Branded footer with author info on every page |

---

## 🛠️ Tech Stack

```
┌─────────────────────────────────────────────────────┐
│  Layer              │  Technology                    │
├─────────────────────┼────────────────────────────────┤
│  UI Framework       │  Streamlit 1.58                │
│  LLM                │  Mistral Small 2506            │
│  Embeddings         │  MistralAI Embeddings (1024-d) │
│  Vector Store       │  ChromaDB (persistent)         │
│  RAG Framework      │  LangChain                     │
│  Document Loader    │  PyPDFLoader (LangChain)       │
│  Text Splitter      │  RecursiveCharacterTextSplitter│
│  Retrieval Strategy │  MMR (Max Marginal Relevance)  │
│  Env Management     │  python-dotenv                 │
│  Language           │  Python 3.10+                  │
└─────────────────────┴────────────────────────────────┘
```

---

## 📁 Project Structure

```
Python-RAG-Project/
│
├── 📄 app.py                          # Main Streamlit UI application
├── 📄 main_final_project.py           # Core RAG pipeline (CLI version)
├── 📄 create_database.py              # Script to pre-build ChromaDB from PDF
├── 📄 requirements.txt                # Python dependencies
├── 📄 .env                            # API keys (not committed to git)
│
├── 📁 .streamlit/
│   └── config.toml                    # Streamlit theme configuration
│
├── 📁 chroma_db/                      # Persisted ChromaDB vector store
│
├── 📁 document-loaders/
│   ├── pdf-loader.py                  # PDF loading examples
│   ├── web-based-loader.py            # Web content loader
│   └── text-loader.py                 # Plain text loader
│
├── 📁 splitters/
│   ├── recursive-based.py             # RecursiveCharacterTextSplitter demo
│   ├── token-splitter.py              # Token-based splitter demo
│   └── text-splitter.py               # Basic text splitter demo
│
├── 📁 retrievers/
│   ├── arixv-data-source.py           # ArXiv retriever integration
│   └── retriever-strategies/
│       ├── similarity_search.py       # Cosine similarity retrieval
│       ├── maximum_marginal_relevance.py  # MMR retrieval
│       └── multi_query.py             # Multi-query retrieval
│
└── 📁 vector-store/
    └── DB.py                          # Vector store operations demo
```

---

## ⚙️ Installation & Setup

### Prerequisites

- Python 3.10 or higher
- A **Mistral AI API key** (get one at [console.mistral.ai](https://console.mistral.ai))

### Step 1 — Clone the Repository

```bash
git clone https://github.com/swapnil-menkar/Python-RAG-Project.git
cd Python-RAG-Project
```

### Step 2 — Create a Virtual Environment

```bash
# Windows (PowerShell)
python -m venv .venv
.venv\Scripts\activate

# macOS / Linux
python3 -m venv .venv
source .venv/bin/activate
```

### Step 3 — Install Dependencies

```bash
pip install -r requirements.txt
```

### Step 4 — Configure Environment Variables

Create a `.env` file in the project root:

```env
MISTRAL_API_KEY=your_mistral_api_key_here
```

> ⚠️ **Never commit your `.env` file to version control.** It is listed in `.gitignore`.

---

## 🚀 Running the Application

### Option A — Streamlit Web UI (Recommended)

```bash
# Activate virtual environment first
.venv\Scripts\activate          # Windows
source .venv/bin/activate       # macOS/Linux

# Launch the app
streamlit run app.py
```

Then open your browser at **http://localhost:8501**

### Option B — CLI RAG Pipeline

```bash
python main_final_project.py
```

This runs the core RAG loop in the terminal — type your question and get an AI answer based on the pre-built ChromaDB vector store.

### Option C — Pre-Build the Vector Database

If you want to pre-populate ChromaDB from a specific PDF (e.g., for the CLI version):

```bash
python create_database.py
```

> Edit `create_database.py` to point to your PDF path before running.

---

## 🔄 How It Works

### End-to-End Flow

```
User uploads PDF
      │
      ▼
PyPDFLoader extracts text page by page
      │
      ▼
RecursiveCharacterTextSplitter
  chunk_size=1000, chunk_overlap=200
      │
      ▼
MistralAI Embeddings converts each chunk
  to a 1024-dimensional vector
      │
      ▼
ChromaDB stores vectors + metadata
  persisted in chroma_db/ on disk
      │
      ▼  (at query time)
User types a question
      │
      ▼
Question is also embedded (1024-dim)
      │
      ▼
MMR retrieval fetches top-k=4 chunks
  from the 10 most similar (fetch_k=10)
  balancing relevance AND diversity
      │
      ▼
Context chunks + question → Prompt Template
      │
      ▼
Mistral Small 2506 LLM generates answer
      │
      ▼
Response + source chunk references
  displayed in the chat UI
```

---

## 🔬 RAG Pipeline Deep Dive

### Document Chunking Strategy

```python
splitter = RecursiveCharacterTextSplitter(
    chunk_size    = 1000,   # characters per chunk
    chunk_overlap = 200     # overlap between consecutive chunks
)
```

The **recursive** strategy tries to split on natural boundaries in order:
`\n\n` → `\n` → ` ` → character

This preserves semantic coherence — paragraphs stay together whenever possible.

### Embedding Model

```
Model  : MistralAI Embeddings (mistral-embed)
Output : 1024-dimensional float vector
Purpose: Dense semantic representation of text
```

Every chunk and every user query is converted to the same 1024-dim embedding space, enabling cosine-similarity-based retrieval.

### Retrieval: Maximum Marginal Relevance (MMR)

```python
retriever = vector_store.as_retriever(
    search_type   = "mmr",
    search_kwargs = {
        "k"           : 4,    # final number of chunks returned
        "fetch_k"     : 10,   # candidate pool size
        "lambda_mult" : 0.5   # 0=max diversity, 1=max relevance
    }
)
```

**MMR** solves the "redundant chunks" problem by:
1. Fetching the top 10 most similar chunks
2. Iteratively selecting chunks that are **relevant to the query** but **diverse from each other**
3. Returning the best 4 balanced candidates

### Prompt Design

```
[SYSTEM]
You are a helpful AI assistant.
Use ONLY the provided context to answer the question.
If the answer is not present in the context,
say: "I could not find the answer in the document."

[HUMAN]
Context:
{retrieved_chunks}

Question:
{user_question}
```

The strict system prompt prevents the LLM from using its training data — answers are 100% document-grounded.

---

## 📊 Retrieval Strategies (Explorer Scripts)

The `retrievers/retriever-strategies/` folder contains standalone demos of different retrieval approaches:

| Script | Strategy | Best For |
|---|---|---|
| `similarity_search.py` | Pure cosine similarity | Precise factual lookup |
| `maximum_marginal_relevance.py` | MMR — relevance + diversity | General Q&A (used in production) |
| `multi_query.py` | Multiple query variants | Ambiguous or complex questions |

---

## 🖥️ UI Walkthrough

### Left Panel — Controls

```
┌──────────────────────────────┐
│  📊 Metrics Row               │
│  ┌────┐ ┌────┐ ┌────┐ ┌────┐ │
│  │ Q  │ │Docs│ │Chnk│ │ DB │ │
│  └────┘ └────┘ └────┘ └────┘ │
│                               │
│  📄 UPLOAD PDF DOCUMENT       │
│  ┌─────────────────────────┐  │
│  │  ⬆ Upload  200MB • PDF  │  │
│  └─────────────────────────┘  │
│  [File info card shown here]  │
│  [⚡ Process & Index Document] │
│                               │
│  ⚙ ACTIONS                    │
│  [🗑 Clear Chat History]       │
│  [🔴 Clear Vector Database]   │
│                               │
│  📋 INDEXED DOCUMENTS         │
│  • deeplearning.pdf           │
│                               │
│  ⚙ CONFIGURATION              │
│  LLM        Mistral Small...  │
│  Embeddings MistralAI 1024-d  │
│  Vector DB  ChromaDB          │
│  Retrieval  MMR k=4 λ=0.5     │
│  Chunk      1000 / overlap 200│
└──────────────────────────────┘
```

### Right Panel — AI Chat

```
┌─────────────────────────────────────────┐
│  💬 AI CHAT                              │
│                                          │
│  ┌──────────────────────────────────┐    │
│  │  👤 YOU                           │    │
│  │  What is Word2Vec?                │    │
│  └──────────────────────────────────┘    │
│                                          │
│  ┌──────────────────────────────────┐    │
│  │  🤖 MENKARAI                      │    │
│  │  Word2Vec is a framework for...   │    │
│  │  [▶ Source References (4 chunks)] │    │
│  └──────────────────────────────────┘    │
│                                          │
│  ┌───────────────────────┐  ┌────────┐  │
│  │ Ask anything...        │  │ Send ▶ │  │
│  └───────────────────────┘  └────────┘  │
└─────────────────────────────────────────┘
```

---

## 🔧 Configuration

### `.streamlit/config.toml`

```toml
[theme]
base                     = "dark"
primaryColor             = "#06b6d4"
backgroundColor          = "#050d1a"
secondaryBackgroundColor = "#0d1b2e"
textColor                = "#f0f6fc"
font                     = "sans serif"

[server]
headless = true
```

### Environment Variables

| Variable | Required | Description |
|---|---|---|
| `MISTRAL_API_KEY` | ✅ Yes | Mistral AI platform API key |

---

## 📦 Dependencies Summary

```
Core AI/ML
├── langchain              – RAG orchestration framework
├── langchain-core         – Core LangChain abstractions
├── langchain-community    – Community integrations
├── langchain-mistralai    – Mistral AI LangChain integration
├── langchain-chroma       – ChromaDB LangChain integration
├── mistralai              – Mistral AI Python SDK
└── chromadb               – Local vector database

Document Processing
├── pypdf                  – PDF text extraction
├── unstructured           – Unstructured document parsing
├── beautifulsoup4         – HTML/XML parsing
├── lxml                   – XML/HTML processing
└── tiktoken               – Token counting

UI & API
├── streamlit              – Web application framework
├── fastapi                – REST API framework (optional)
└── uvicorn                – ASGI server (optional)

Utilities
├── python-dotenv          – Environment variable management
├── pandas                 – Data manipulation
├── numpy                  – Numerical computing
├── tqdm                   – Progress bars
└── requests               – HTTP client
```

---

## 👤 Author

<div align="center">

### Swapnil Menkar

*AI/ML Engineer & Full-Stack Developer*

| | |
|---|---|
| 📱 **Mobile** | [8149005578](tel:+918149005578) |
| 💼 **LinkedIn** | [linkedin.com/in/swapnil-menkar-7051852b](https://www.linkedin.com/in/swapnil-menkar-7051852b/) |

</div>

---

<div align="center">

**MenkarAI** · *Document Intelligence Platform*

*Powered by Mistral AI & ChromaDB*

</div>
