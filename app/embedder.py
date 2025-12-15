"""
Embedding generation module for converting text chunks into vector embeddings.
Uses OpenAI embeddings API.
Based on reference: https://github.com/sanchittanwar7/airtribe-bel-c14-gen-ai/blob/master/lec4-rag-embeddings-1/embeddings-demo.py
"""
import os
from typing import List, Dict, Optional
from dotenv import load_dotenv
from openai import OpenAI
import logging

# Load environment variables
load_dotenv()

# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)


class EmbeddingGenerator:
    """
    Generates embeddings for text chunks using OpenAI API.
    """
    
    def __init__(self, model: str = "text-embedding-3-small", api_key: Optional[str] = None):
        """
        Initialize the embedding generator.
        
        Args:
            model: OpenAI embedding model to use
            api_key: OpenAI API key (if None, reads from environment)
        """
        self.model = model
        api_key = api_key or os.getenv("OPENAI_API_KEY")
        
        if not api_key:
            raise ValueError(
                "OpenAI API key not found! "
                "Set OPENAI_API_KEY in .env file or pass as parameter."
            )
        
        self.client = OpenAI(api_key=api_key)
        logger.info(f"Initialized EmbeddingGenerator with model: {self.model}")
    
    def get_embedding(self, text: str) -> List[float]:
        """
        Generate embedding for a single text string.
        Based on reference: https://github.com/sanchittanwar7/airtribe-bel-c14-gen-ai/blob/master/lec4-rag-embeddings-1/embeddings-demo.py
        
        Args:
            text: Input text string
            
        Returns:
            List of floats (the embedding vector)
        """
        # Clean the text
        text = text.replace("\n", " ").strip()
        
        if not text:
            logger.warning("Empty text provided, returning zero vector")
            # Return a zero vector (dimension depends on model)
            # text-embedding-3-small has 1536 dimensions
            return [0.0] * 1536
        
        try:
            # Call OpenAI API
            response = self.client.embeddings.create(
                input=[text],
                model=self.model
            )
            
            # Extract embedding from response
            embedding = response.data[0].embedding
            
            return embedding
            
        except Exception as e:
            logger.error(f"Error generating embedding: {e}")
            raise
    
    def generate_embeddings_for_chunks(self, chunks: List[Dict[str, any]]) -> List[Dict[str, any]]:
        """
        Generate embeddings for multiple chunks.
        
        Args:
            chunks: List of chunk dictionaries with 'chunk_text' key
            
        Returns:
            List of chunk dictionaries with added 'embedding' key
        """
        chunks_with_embeddings = []
        
        for i, chunk in enumerate(chunks, 1):
            try:
                chunk_text = chunk.get('chunk_text', '')
                
                # Generate embedding
                embedding = self.get_embedding(chunk_text)
                
                # Add embedding to chunk
                chunk_with_embedding = chunk.copy()
                chunk_with_embedding['embedding'] = embedding
                chunk_with_embedding['embedding_dim'] = len(embedding)
                
                chunks_with_embeddings.append(chunk_with_embedding)
                
                # Log progress
                if i % 10 == 0 or i == len(chunks):
                    logger.info(
                        f"Generated embeddings [{i}/{len(chunks)}]: "
                        f"{chunk.get('chunk_id', 'unknown')}"
                    )
                    
            except Exception as e:
                logger.error(
                    f"Error generating embedding for chunk {chunk.get('chunk_id', 'unknown')}: {e}"
                )
                continue
        
        logger.info(f"\n✓ Generated embeddings for {len(chunks_with_embeddings)} chunks")
        return chunks_with_embeddings
    
    def get_embedding_info(self, embedding: List[float]) -> Dict[str, any]:
        """
        Get information about an embedding vector.
        
        Args:
            embedding: Embedding vector
            
        Returns:
            Dictionary with embedding statistics
        """
        import numpy as np
        
        embedding_array = np.array(embedding)
        
        return {
            'dimensions': len(embedding),
            'min_value': float(embedding_array.min()),
            'max_value': float(embedding_array.max()),
            'mean': float(embedding_array.mean()),
            'std_dev': float(embedding_array.std()),
            'magnitude': float(np.linalg.norm(embedding_array))
        }


if __name__ == "__main__":
    # Example usage and testing
    print("="*70)
    print("EMBEDDING GENERATOR DEMO")
    print("="*70)
    
    try:
        generator = EmbeddingGenerator()
        
        sample_text = "Machine learning is a subset of artificial intelligence"
        embedding = generator.get_embedding(sample_text)
        
        print(f"\nOriginal Text:")
        print(f"  '{sample_text}'")
        
        info = generator.get_embedding_info(embedding)
        print(f"\nEmbedding Properties:")
        print(f"  - Dimensions: {info['dimensions']}")
        print(f"  - Min value: {info['min_value']:.4f}")
        print(f"  - Max value: {info['max_value']:.4f}")
        print(f"  - Mean: {info['mean']:.4f}")
        print(f"  - Std dev: {info['std_dev']:.4f}")
        print(f"  - Vector magnitude: {info['magnitude']:.4f}")
        print(f"  - First 10 values: {embedding[:10]}")
        
    except Exception as e:
        print(f"\n❌ Error: {e}")
        print("Make sure you have OPENAI_API_KEY set in your .env file")
