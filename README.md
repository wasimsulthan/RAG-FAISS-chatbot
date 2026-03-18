# RAG Chatbot

A Retrieval-Augmented Generation (RAG) chatbot that uses Dense Passage Retrieval (DPR) to find relevant documents from a PostgreSQL vector database, then generates answers using BART.

## How It Works

1. **Indexing**: Documents from a CSV/JSON file are encoded using Facebook's DPR context encoder and stored as 768-dimensional vectors in PostgreSQL (via `pgvector`).
2. **Retrieval**: User questions are encoded with the DPR question encoder, then the top-K most similar documents are fetched using L2 vector distance.
3. **Generation**: Retrieved documents are passed to `facebook/bart-large-cnn` which generates a natural language answer.

## Models Used

| Role | Model |
|------|-------|
| Context encoder | `facebook/dpr-ctx_encoder-single-nq-base` |
| Question encoder | `facebook/dpr-question_encoder-single-nq-base` |
| Answer generator | `facebook/bart-large-cnn` |

## Prerequisites

- Python 3.8+
- PostgreSQL with the [`pgvector`](https://github.com/pgvector/pgvector) extension installed
- GPU recommended (CUDA 11.8 or 12.1) — falls back to CPU automatically

## Setup

### 1. Install PyTorch

Install PyTorch **before** the other dependencies:

```bash
# CPU only
pip install torch>=2.0.0

# CUDA 11.8
pip install torch>=2.0.0 --index-url https://download.pytorch.org/whl/cu118

# CUDA 12.1
pip install torch>=2.0.0 --index-url https://download.pytorch.org/whl/cu121
```

### 2. Install dependencies

```bash
pip install -r rag_requirements.txt
```

### 3. Configure PostgreSQL

The database connection is configured at the top of [RAG_chatbot.py](RAG_chatbot.py):

```python
DB_CONFIG = {
    'host': 'localhost',
    'port': 6024,
    'database': 'langchain',
    'user': 'langchain',
    'password': 'langchain'
}
```

Ensure PostgreSQL is running and the `vector` extension is available. The script creates the required table and index automatically on first run.

### 4. Prepare your data

Provide a file named `articles.csv` (or `.json`) in the working directory. It must contain at least these two columns:

| Column | Description |
|--------|-------------|
| `title` | Article title |
| `article` | Article body text |

## Usage

```bash
python RAG_chatbot.py
```

On the first run the script will:
1. Initialize the database schema
2. Load and embed all documents from `articles.csv`
3. Store embeddings in PostgreSQL

On subsequent runs it skips indexing and goes straight to the chat loop.

```
RAG Chatbot ready. Type 'q' to exit.

Question: What is photosynthesis?

Best Answer:
Title: Photosynthesis
Photosynthesis is the process by which plants use sunlight, water, and carbon dioxide...
```

Type `q` to exit.

## Project Structure

```
RAG_src/
├── RAG_chatbot.py        # Main application
├── rag_requirements.txt  # Python dependencies
├── articles.csv          # Your document dataset (user-provided)
└── README.md
```

## Database Schema

```sql
CREATE TABLE document_embeddings (
    id        SERIAL PRIMARY KEY,
    title     TEXT NOT NULL,
    article   TEXT NOT NULL,
    combined_text TEXT NOT NULL,
    embedding vector(768)
);
```

An `ivfflat` index with 100 lists is created on the `embedding` column for fast approximate nearest-neighbour search.
