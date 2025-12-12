# RAG Support Bot

A Q&A support bot that uses Retrieval Augmented Generation (RAG) to answer questions from crawled website content.

## Project Structure

```
rag-support-bot/
├── app/
│   ├── __init__.py
│   ├── crawler.py      # Website crawling
│   ├── extractor.py    # Text extraction from HTML
│   ├── chunker.py      # Text chunking
│   ├── embedder.py     # Generate embeddings
│   ├── vactorstore.py  # Vector database operations
│   └── api.py          # REST API endpoint
├── data/               # Store crawled content
├── script/             # Utility scripts
└── requirements.txt    # Python dependencies
```

## Setup

1. **Activate your virtual environment:**
   ```bash
   # Windows
   .\venv\Scripts\activate
   
   # Linux/Mac
   source venv/bin/activate
   ```

2. **Install dependencies:**
   ```bash
   pip install -r requirements.txt
   ```

3. **Run the project:**
   ```bash
   python -m app
   ```
   (or specific command once we build it)

## Workflow

1. **Crawling** - Visit website pages and collect HTML
2. **Text Extraction** - Clean HTML and extract readable text
3. **Chunking** - Split text into smaller pieces
4. **Embeddings** - Convert text chunks into vectors
5. **Vector Storage** - Store embeddings in a database
6. **Retrieval** - Find relevant chunks for questions
7. **API** - Answer questions using retrieved content

## Next Steps

- [ ] Set up crawling functionality
- [ ] Implement text extraction
- [ ] Create chunking logic
- [ ] Generate embeddings
- [ ] Set up vector database
- [ ] Build API endpoint

