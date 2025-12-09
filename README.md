# 🔥 MIRA — Multi-Modal Information Retrieval Assistant

![Python](https://img.shields.io/badge/Python-3.10+-blue)
![FastAPI](https://img.shields.io/badge/FastAPI-Backend-green)
![Pinecone](https://img.shields.io/badge/Pinecone-VectorDB-blueviolet)
![Gemini](https://img.shields.io/badge/Google-Gemini-orange)
![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)


MIRA is a powerful **Multi-Modal RAG System** designed to process and understand complex PDFs by extracting:

- 📄 Text  
- 📊 Tables  
- 🖼️ Images  
- 🔢 Mathematical formulas

MIRA is a multi-modal Retrieval-Augmented Generation (RAG) system for PDFs. It extracts text, tables, images, and formulas, embeds them, stores vectors in Pinecone, and serves a FastAPI chat UI. It runs fully locally (free) with optional Gemini fallback.

## Features
- Multi-modal extraction: text chunks, tables → Markdown, images → captions, formulas
- Retrieval-Augmented Generation: SentenceTransformer embeddings → Pinecone search → context-aware answers
- Local LLM (Hugging Face flan-t5-base) with repetition controls; optional Gemini fallback
- FastAPI chat API + web UI (`index.html`)
- Azure Blob download for PDFs

## Tech Stack
- Python, FastAPI
- Pinecone (vector DB)
- SentenceTransformers (all-MiniLM-L6-v2)
- Transformers (flan-t5-base local QA)
- PyMuPDF, Camelot
- Azure Blob Storage

## Project Structure
```
├── main.py          # Ingestion pipeline (download, extract, embed, upsert to Pinecone)
├── fast_api.py      # FastAPI server serving UI + /chat API
├── chat_app.py      # Retrieval + answer generation (local model + Gemini fallback)
├── chunking.py      # Text extraction & chunking
├── embedding.py     # Embedding generation (SentenceTransformers)
├── vector_store.py  # Pinecone init/upsert
├── formula.py       # Formula extraction
├── table.py         # Table extraction
├── img.py           # Image extraction & captioning
├── read_data.py     # Azure Blob download
├── index.html       # Chat UI
├── requirements.txt
├── .gitignore
└── README.md
```

## Setup
1) Clone
```bash
git clone https://github.com/Omanshugupta/MIRA-Multi-Modal-Information-Retrieval-Assistant.git
cd MIRA-Multi-Modal-Information-Retrieval-Assistant
```

2) Create venv
```bash
python -m venv mm_rag_env
mm_rag_env\Scripts\activate        # Windows
# source mm_rag_env/bin/activate   # Mac/Linux
```

3) Install deps
```bash
pip install -r requirements.txt
```

4) Configure `.env`
```env
connection_url=your_azure_connection_string
container_name=your_container_name
blob_name=your_pdf_file.pdf
PINECONE_API_KEY=your_pinecone_key
PINECONE_INDEX_NAME=your_index_name
Gemini_Api=your_gemini_api_key   # optional fallback
```

## Run
### 1) Index the PDF → vectors
```bash
python main.py
```
Downloads the PDF from Azure, extracts text/tables/images/formulas, generates embeddings, and upserts to Pinecone.

### 2) Start chat server + UI
```bash
python fast_api.py
```
Open: http://localhost:8000

## API
- `POST /chat` → `{ "query": "your question" }`
- Swagger docs: `http://localhost:8000/docs`

## Notes
- Free/local by default: flan-t5-base for answers, all-MiniLM-L6-v2 for embeddings
- Optional Gemini fallback if `Gemini_Api` is provided
- Outputs (`output_images/`, `output_tables/`, `output_formulas/`) are git-ignored


