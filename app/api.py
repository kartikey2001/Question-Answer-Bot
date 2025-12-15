"""
REST API endpoint for the RAG Support Bot.
Uses FastAPI to serve question-answering endpoints.
"""
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel
from typing import List, Optional
import logging

from app.crawler import WebCrawler
from app.extractor import ContentExtractor
from app.chunker import TextChunker
from app.embedder import EmbeddingGenerator
from app.vactorstore import VectorStore
from app.rag_engine import RAGEngine

# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)

# Initialize FastAPI app
app = FastAPI(
    title="RAG Support Bot API",
    description="Q&A support bot using Retrieval Augmented Generation",
    version="1.0.0"
)

# Global instances
vector_store: Optional[VectorStore] = None
rag_engine: Optional[RAGEngine] = None


# Request/Response models
class CrawlRequest(BaseModel):
    """Request model for crawl endpoint."""
    baseUrl: str
    maxPages: Optional[int] = 50


class CrawlResponse(BaseModel):
    """Response model for crawl endpoint."""
    status: str
    message: str
    stats: dict


class QuestionRequest(BaseModel):
    """Request model for question endpoint."""
    question: str
    top_k: Optional[int] = 5


class AnswerResponse(BaseModel):
    """Response model for answer endpoint."""
    answer: str
    sources: List[str]
    metadata: Optional[dict] = None


def run_crawl_pipeline(base_url: str, max_pages: int = 50) -> dict:
    """
    Run the complete crawl pipeline:
    1. Crawling
    2. Extraction
    3. Chunking
    4. Embeddings
    5. Index in vector store
    
    Args:
        base_url: Base URL to crawl
        max_pages: Maximum pages to crawl
        
    Returns:
        Dictionary with statistics
    """
    global vector_store, rag_engine
    
    logger.info(f"Starting crawl pipeline for: {base_url}")
    
    # Step 1: Crawling
    logger.info("[1/5] Running crawling...")
    crawler = WebCrawler(base_url=base_url, max_pages=max_pages, delay=1.0)
    crawled_pages = crawler.crawl()
    logger.info(f"✓ Crawled {len(crawled_pages)} pages")
    
    if not crawled_pages:
        raise HTTPException(status_code=400, detail="No pages crawled. Check the URL.")
    
    # Step 2: Extraction
    logger.info("[2/5] Running extraction...")
    extractor = ContentExtractor()
    extracted_pages = extractor.extract_from_pages(crawled_pages)
    logger.info(f"✓ Extracted text from {len(extracted_pages)} pages")
    
    # Step 3: Chunking
    logger.info("[3/5] Running chunking...")
    chunker = TextChunker(chunk_size=500, overlap=50, method='character')
    all_chunks = chunker.chunk_pages(extracted_pages)
    logger.info(f"✓ Created {len(all_chunks)} chunks")
    
    # Step 4: Generate embeddings
    logger.info("[4/5] Generating embeddings...")
    try:
        generator = EmbeddingGenerator()
        chunks_with_embeddings = generator.generate_embeddings_for_chunks(all_chunks)
        logger.info(f"✓ Generated embeddings for {len(chunks_with_embeddings)} chunks")
    except Exception as e:
        raise HTTPException(
            status_code=500,
            detail=f"Error generating embeddings: {str(e)}"
        )
    
    # Step 5: Index in vector store
    logger.info("[5/5] Indexing in vector store...")
    try:
        # Initialize or get vector store
        if vector_store is None:
            vector_store = VectorStore(collection_name="rag_chunks")
        
        # Clear existing data and add new chunks
        vector_store.clear_collection()
        vector_store.add_chunks(chunks_with_embeddings)
        
        info = vector_store.get_collection_info()
        logger.info(f"✓ Indexed {info['total_chunks']} chunks in vector store")
        
        # Reinitialize RAG engine with new vector store
        rag_engine = RAGEngine(vector_store=vector_store)
        logger.info("✓ RAG Engine reinitialized with new data")
        
        return {
            'pages_crawled': len(crawled_pages),
            'pages_extracted': len(extracted_pages),
            'chunks_created': len(all_chunks),
            'chunks_indexed': info['total_chunks']
        }
        
    except Exception as e:
        raise HTTPException(
            status_code=500,
            detail=f"Error indexing in vector store: {str(e)}"
        )


@app.get("/")
async def root():
    """Root endpoint - API information."""
    return {
        "message": "RAG Support Bot API",
        "version": "1.0.0",
        "endpoints": {
            "/": "API information",
            "/health": "Health check",
            "/crawl": "Crawl website (POST)",
            "/ask": "Ask a question (POST)",
            "/docs": "API documentation (Swagger UI)"
        }
    }


@app.get("/health")
async def health_check():
    """Health check endpoint."""
    if rag_engine is None or vector_store is None:
        return {
            "status": "unhealthy",
            "message": "Vector store not initialized. Run /crawl first."
        }
    
    try:
        info = vector_store.get_collection_info()
        return {
            "status": "healthy",
            "rag_engine": "initialized",
            "vector_store": {
                "collection": info['collection_name'],
                "total_chunks": info['total_chunks']
            }
        }
    except Exception as e:
        return {
            "status": "unhealthy",
            "message": str(e)
        }


@app.post("/crawl", response_model=CrawlResponse)
async def crawl_website(request: CrawlRequest):
    """
    POST /crawl endpoint
    
    Inputs:
    - baseUrl: Base URL to crawl
    
    Actions:
    - Run crawling
    - Run extraction
    - Run chunking
    - Run embeddings
    - Index everything in vector store
    
    Output:
    - Success message with statistics
    """
    try:
        logger.info(f"Received crawl request for: {request.baseUrl}")
        
        # Run the complete pipeline
        stats = run_crawl_pipeline(request.baseUrl, request.maxPages)
        
        return CrawlResponse(
            status="success",
            message="Successfully crawled and indexed website",
            stats=stats
        )
        
    except HTTPException:
        raise
    except Exception as e:
        logger.error(f"Error in crawl endpoint: {e}")
        raise HTTPException(
            status_code=500,
            detail=f"Error crawling website: {str(e)}"
        )


@app.post("/ask", response_model=AnswerResponse)
async def ask_question(request: QuestionRequest):
    """
    POST /ask endpoint
    
    Inputs:
    - question: User question
    
    Actions:
    - Run retrieval
    - Generate final answer
    
    Output:
    - answer text
    - source URLs
    """
    if rag_engine is None:
        raise HTTPException(
            status_code=503,
            detail="RAG Engine not initialized. Please run /crawl first."
        )
    
    if not request.question or not request.question.strip():
        raise HTTPException(
            status_code=400,
            detail="Question cannot be empty"
        )
    
    try:
        logger.info(f"Received question: '{request.question}'")
        
        # Query the RAG engine
        result = rag_engine.query(
            question=request.question,
            top_k=request.top_k
        )
        
        logger.info(f"Generated answer (length: {len(result['answer'])} chars)")
        
        return AnswerResponse(
            answer=result['answer'],
            sources=result['sources'],
            metadata=result.get('metadata')
        )
        
    except Exception as e:
        logger.error(f"Error processing question: {e}")
        raise HTTPException(
            status_code=500,
            detail=f"Error processing question: {str(e)}"
        )


@app.get("/stats")
async def get_stats():
    """Get statistics about the vector store."""
    if vector_store is None:
        raise HTTPException(
            status_code=503,
            detail="Vector store not initialized. Run /crawl first."
        )
    
    try:
        info = vector_store.get_collection_info()
        return {
            "vector_store": info,
            "rag_engine": {
                "initialized": rag_engine is not None,
                "llm_model": rag_engine.llm_model if rag_engine else None,
                "embedding_model": rag_engine.embedding_generator.model if rag_engine else None
            }
        }
    except Exception as e:
        raise HTTPException(
            status_code=500,
            detail=f"Error getting stats: {str(e)}"
        )


if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8000)
