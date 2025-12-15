"""
Test script to verify the complete RAG pipeline: 
Crawler -> Extractor -> Chunker -> Embedder -> Vector Store -> RAG Engine
"""
from app.crawler import WebCrawler
from app.extractor import ContentExtractor
from app.chunker import TextChunker
from app.embedder import EmbeddingGenerator
from app.vactorstore import VectorStore
from app.rag_engine import RAGEngine
import logging

# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)


def test_pipeline(base_url: str, max_pages: int = 3):
    """
    Test the complete RAG pipeline: Crawl -> Extract -> Chunk -> Embed -> Store -> Query
    
    Args:
        base_url: URL to crawl
        max_pages: Maximum pages to crawl (keep small for testing)
    """
    print("\n" + "="*80)
    print("TESTING COMPLETE RAG PIPELINE")
    print("="*80)
    
    # STEP 1: CRAWL
    print("\n[STEP 1] CRAWLING WEBSITE...")
    print("-" * 80)
    crawler = WebCrawler(
        base_url=base_url,
        max_pages=max_pages,
        delay=1.0
    )
    
    crawled_pages = crawler.crawl()
    print(f"\n✓ Crawled {len(crawled_pages)} pages")
    
    if not crawled_pages:
        print("❌ No pages crawled! Check the URL and try again.")
        return
    
    # Print crawled URLs
    crawler.print_crawled_urls()
    
    # STEP 2: EXTRACT
    print("\n[STEP 2] EXTRACTING TEXT FROM HTML...")
    print("-" * 80)
    extractor = ContentExtractor()
    
    extracted_pages = extractor.extract_from_pages(crawled_pages)
    print(f"\n✓ Extracted text from {len(extracted_pages)} pages")
    
    if not extracted_pages:
        print("❌ No pages extracted! Check extractor.")
        return
    
    # Log sample extracted texts
    extractor.log_sample_texts(extracted_pages, sample_size=2)
    
    # STEP 3: CHUNK
    print("\n[STEP 3] CHUNKING TEXT...")
    print("-" * 80)
    chunker = TextChunker(
        chunk_size=500,
        overlap=50,
        method='character'
    )
    
    all_chunks = chunker.chunk_pages(extracted_pages)
    print(f"\n✓ Created {len(all_chunks)} chunks")
    
    if not all_chunks:
        print("❌ No chunks created! Check chunker.")
        return
    
    # Print chunk summary
    chunker.print_chunk_summary(all_chunks)
    
    # STEP 4: GENERATE EMBEDDINGS
    print("\n[STEP 4] GENERATING EMBEDDINGS...")
    print("-" * 80)
    try:
        generator = EmbeddingGenerator()
        chunks_with_embeddings = generator.generate_embeddings_for_chunks(all_chunks)
        print(f"\n✓ Generated embeddings for {len(chunks_with_embeddings)} chunks")
    except Exception as e:
        print(f"❌ Error generating embeddings: {e}")
        print("Make sure OPENAI_API_KEY is set in .env file")
        return
    
    # STEP 5: STORE IN VECTOR DATABASE
    print("\n[STEP 5] STORING IN VECTOR DATABASE...")
    print("-" * 80)
    try:
        store = VectorStore(collection_name="test_rag")
        store.clear_collection()
        store.add_chunks(chunks_with_embeddings)
        info = store.get_collection_info()
        print(f"\n✓ Stored {info['total_chunks']} chunks in vector database")
    except Exception as e:
        print(f"❌ Error storing in vector database: {e}")
        return
    
    # STEP 6: TEST RETRIEVAL AND GENERATION
    print("\n[STEP 6] TESTING RETRIEVAL AND GENERATION...")
    print("-" * 80)
    try:
        rag = RAGEngine(vector_store=store)
        print("✓ RAG Engine initialized")
        
        # Test query
        test_question = "What is this website about?"
        print(f"\nTest Question: '{test_question}'")
        
        # Test retrieval
        retrieved_chunks = rag.retrieve(test_question, top_k=3)
        print(f"✓ Retrieved {len(retrieved_chunks)} relevant chunks")
        
        # Test generation
        result = rag.generate_answer(test_question, retrieved_chunks)
        print(f"\n✓ Generated answer:")
        print(f"  Answer: {result['answer'][:200]}...")
        print(f"  Sources: {result['sources']}")
        
        # Test complete query
        complete_result = rag.query(test_question, top_k=3)
        print(f"\n✓ Complete RAG pipeline working!")
        
    except Exception as e:
        print(f"❌ Error in RAG engine: {e}")
        return
    
    # STEP 7: VERIFY DATA STRUCTURE
    print("\n[STEP 7] VERIFYING DATA STRUCTURES...")
    print("-" * 80)
    
    # Check crawled page structure
    if crawled_pages:
        print("\n✓ Crawled page structure:")
        sample_crawled = crawled_pages[0]
        print(f"  Keys: {list(sample_crawled.keys())}")
        print(f"  Has 'url': {'url' in sample_crawled}")
        print(f"  Has 'title': {'title' in sample_crawled}")
        print(f"  Has 'html': {'html' in sample_crawled}")
    
    # Check extracted page structure
    if extracted_pages:
        print("\n✓ Extracted page structure:")
        sample_extracted = extracted_pages[0]
        print(f"  Keys: {list(sample_extracted.keys())}")
        print(f"  Has 'url': {'url' in sample_extracted}")
        print(f"  Has 'title': {'title' in sample_extracted}")
        print(f"  Has 'text': {'text' in sample_extracted}")
        print(f"  Text length: {sample_extracted.get('text_length', 0)} chars")
    
    # Check chunk structure
    if all_chunks:
        print("\n✓ Chunk structure:")
        sample_chunk = all_chunks[0]
        print(f"  Keys: {list(sample_chunk.keys())}")
        print(f"  Has 'chunk_id': {'chunk_id' in sample_chunk}")
        print(f"  Has 'parent_url': {'parent_url' in sample_chunk}")
        print(f"  Has 'page_title': {'page_title' in sample_chunk}")
        print(f"  Has 'chunk_text': {'chunk_text' in sample_chunk}")
        print(f"  Chunk ID: {sample_chunk.get('chunk_id')}")
        print(f"  Chunk length: {sample_chunk.get('chunk_length', 0)} chars")
    
    # FINAL SUMMARY
    print("\n" + "="*80)
    print("COMPLETE PIPELINE TEST SUMMARY")
    print("="*80)
    print(f"✓ Crawled pages: {len(crawled_pages)}")
    print(f"✓ Extracted pages: {len(extracted_pages)}")
    print(f"✓ Total chunks: {len(all_chunks)}")
    print(f"✓ Chunks with embeddings: {len(chunks_with_embeddings)}")
    print(f"✓ Stored in vector DB: {info['total_chunks']}")
    print(f"✓ Retrieval: Working")
    print(f"✓ Answer generation: Working")
    
    chunks_per_page = chunker.get_chunks_per_page(all_chunks)
    print(f"✓ Average chunks per page: {len(all_chunks) / len(extracted_pages):.1f}")
    
    print("\n✅ ALL TESTS PASSED! Complete RAG pipeline is working correctly.")
    print("="*80)
    
    return {
        'crawled_pages': crawled_pages,
        'extracted_pages': extracted_pages,
        'chunks': all_chunks,
        'chunks_with_embeddings': chunks_with_embeddings,
        'vector_store': store,
        'rag_engine': rag
    }


if __name__ == "__main__":
    # Test with a simple website
    # You can change this to any website you want to test
    test_url = "https://example.com"
    
    print("\n⚠️  NOTE: This will crawl a real website.")
    print(f"Testing with: {test_url}")
    print("Max pages: 3 (for quick testing)")
    
    try:
        results = test_pipeline(test_url, max_pages=3)
        print("\n✅ Test completed successfully!")
    except Exception as e:
        print(f"\n❌ Test failed with error: {e}")
        import traceback
        traceback.print_exc()

