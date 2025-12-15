"""
Text chunking module for splitting long text into smaller chunks with overlap.
Each chunk includes metadata for embedding and retrieval.
"""
from typing import List, Dict, Optional
import logging


# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)


class TextChunker:
    """
    Splits long text into smaller chunks with overlap.
    Each chunk includes chunk_id, parent_url, page_title, and chunk_text.
    """
    
    def __init__(self, chunk_size: int = 500, overlap: int = 50, method: str = 'character'):
        """
        Initialize the text chunker.
        
        Args:
            chunk_size: Maximum characters per chunk (for character method)
            overlap: Characters to overlap between chunks
            method: Chunking method - 'character', 'sentence', or 'paragraph'
        """
        self.chunk_size = chunk_size
        self.overlap = overlap
        self.method = method
        self.chunk_counter = 0  # Global counter for unique chunk IDs
    
    def chunk_by_characters(self, text: str) -> List[str]:
        """
        Split text into chunks by character count with overlap.
    
        Args:
            text: Input text to chunk
            
        Returns:
            List of text chunks
        """
        chunks = []
        start = 0
        
        while start < len(text):
            end = start + self.chunk_size
            chunk = text[start:end]
            chunks.append(chunk)
            start = end - self.overlap  # Move back for overlap
        
        return chunks
    
    def chunk_by_sentences(self, text: str, sentences_per_chunk: int = 3) -> List[str]:
        """
        Split text into chunks by sentence count.
        More natural boundaries than character splitting.
     
        Args:
            text: Input text to chunk
            sentences_per_chunk: Number of sentences per chunk
            
        Returns:
            List of text chunks
        """
        # Simple sentence splitter (production would use NLTK or spaCy)
        sentences = text.replace('!', '.').replace('?', '.').split('.')
        sentences = [s.strip() for s in sentences if s.strip()]
        
        chunks = []
        for i in range(0, len(sentences), sentences_per_chunk):
            chunk = '. '.join(sentences[i:i + sentences_per_chunk]) + '.'
            chunks.append(chunk)
        
        return chunks
    
    def chunk_by_paragraphs(self, text: str) -> List[str]:
        """
        Split text by paragraphs - preserves semantic boundaries.
        
        Args:
            text: Input text to chunk
            
        Returns:
            List of paragraph chunks
        """
        paragraphs = text.split('\n\n')
        return [p.strip() for p in paragraphs if p.strip()]
    
    def chunk_text(self, text: str) -> List[str]:
        """
        Chunk text using the specified method.
        
        Args:
            text: Text to chunk
            
        Returns:
            List of text chunks
        """
        if self.method == 'character':
            return self.chunk_by_characters(text)
        elif self.method == 'sentence':
            return self.chunk_by_sentences(text)
        elif self.method == 'paragraph':
            return self.chunk_by_paragraphs(text)
        else:
            logger.warning(f"Unknown method '{self.method}', using character method")
            return self.chunk_by_characters(text)
    
    def create_chunk(self, chunk_text: str, parent_url: str, page_title: str) -> Dict[str, any]:
        """
        Create a chunk dictionary with all required metadata.
        
        Args:
            chunk_text: The text content of the chunk
            parent_url: URL of the parent page
            page_title: Title of the parent page
            
        Returns:
            Dictionary with chunk_id, parent_url, page_title, chunk_text
        """
        self.chunk_counter += 1
        
        return {
            'chunk_id': f"chunk_{self.chunk_counter}",
            'parent_url': parent_url,
            'page_title': page_title,
            'chunk_text': chunk_text,
            'chunk_length': len(chunk_text)
        }
    
    def chunk_page(self, page_data: Dict[str, any]) -> List[Dict[str, any]]:
        """
        Chunk a single extracted page.
        
        Args:
            page_data: Dictionary with 'url', 'title', 'text' keys
            
        Returns:
            List of chunk dictionaries
        """
        url = page_data.get('url', '')
        title = page_data.get('title', 'No title')
        text = page_data.get('text', '')
        
        # Chunk the text
        text_chunks = self.chunk_text(text)
        
        # Create chunk objects with metadata
        chunks = []
        for chunk_text in text_chunks:
            chunk = self.create_chunk(chunk_text, url, title)
            chunks.append(chunk)
        
        return chunks
    
    def chunk_pages(self, extracted_pages: List[Dict[str, any]]) -> List[Dict[str, any]]:
        """
        Chunk multiple extracted pages.
        
        Args:
            extracted_pages: List of page dictionaries with 'url', 'title', 'text'
            
        Returns:
            List of all chunk dictionaries
        """
        all_chunks = []
        
        for i, page in enumerate(extracted_pages, 1):
            try:
                page_chunks = self.chunk_page(page)
                all_chunks.extend(page_chunks)
                
                logger.info(
                    f"Chunked page [{i}/{len(extracted_pages)}]: {page.get('url', 'unknown')} "
                    f"-> {len(page_chunks)} chunks"
                )
            except Exception as e:
                logger.error(f"Error chunking page {page.get('url', 'unknown')}: {e}")
                continue
        
        logger.info(f"\nTotal chunks created: {len(all_chunks)}")
        return all_chunks
    
    def get_chunks_per_page(self, all_chunks: List[Dict[str, any]]) -> Dict[str, int]:
        """
        Get count of chunks generated per page (for testing).
        
        Args:
            all_chunks: List of all chunk dictionaries
            
        Returns:
            Dictionary mapping parent_url to chunk count
        """
        chunks_per_page = {}
        
        for chunk in all_chunks:
            url = chunk.get('parent_url', 'unknown')
            chunks_per_page[url] = chunks_per_page.get(url, 0) + 1
        
        return chunks_per_page
    
    def print_chunk_summary(self, all_chunks: List[Dict[str, any]]) -> None:
        """
        Print summary of chunks for testing.
        
        Args:
            all_chunks: List of all chunk dictionaries
        """
        chunks_per_page = self.get_chunks_per_page(all_chunks)
        
        logger.info("=" * 80)
        logger.info("CHUNK SUMMARY")
        logger.info("=" * 80)
        logger.info(f"Total chunks: {len(all_chunks)}")
        logger.info(f"Total pages: {len(chunks_per_page)}")
        logger.info("\nChunks per page:")
        logger.info("-" * 80)
        
        for url, count in chunks_per_page.items():
            logger.info(f"  {url}: {count} chunks")
        
        logger.info("=" * 80)
        
        # Show sample chunks
        if all_chunks:
            logger.info("\nSample chunks (first 3):")
            logger.info("-" * 80)
            for i, chunk in enumerate(all_chunks[:3], 1):
                logger.info(f"\nChunk {i}:")
                logger.info(f"  ID: {chunk['chunk_id']}")
                logger.info(f"  URL: {chunk['parent_url']}")
                logger.info(f"  Title: {chunk['page_title']}")
                logger.info(f"  Length: {chunk['chunk_length']} chars")
                logger.info(f"  Text Preview: {chunk['chunk_text'][:100]}...")


if __name__ == "__main__":
    # Example usage and testing
    chunker = TextChunker(chunk_size=500, overlap=50, method='character')
    
    # Sample extracted page (from extractor)
    sample_page = {
        'url': 'https://example.com/test',
        'title': 'Test Page',
        'text': """
        Artificial Intelligence has transformed how we interact with technology. 
        Machine learning models can now understand and generate human language with remarkable accuracy.
        
        Large Language Models (LLMs) are trained on vast amounts of text data. 
        They learn patterns, context, and even reasoning capabilities. However, they have limitations.
        
        One major limitation is that LLMs don't know about data they weren't trained on. 
        This is where Retrieval Augmented Generation comes in. RAG systems retrieve relevant information and provide it to the LLM.
        
        By combining retrieval with generation, we get the best of both worlds. 
        The LLM can leverage its reasoning capabilities while having access to up-to-date, specific information.
        """
    }
    
    # Chunk the page
    chunks = chunker.chunk_page(sample_page)
    
    print(f"\nCreated {len(chunks)} chunks from sample page")
    print("\nChunk details:")
    for i, chunk in enumerate(chunks, 1):
        print(f"\n{i}. {chunk['chunk_id']}")
        print(f"   URL: {chunk['parent_url']}")
        print(f"   Title: {chunk['page_title']}")
        print(f"   Text: {chunk['chunk_text'][:80]}...")

