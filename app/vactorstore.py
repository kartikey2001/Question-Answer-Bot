"""
Vector database module for storing and retrieving embeddings.
Uses ChromaDB as the vector database.
"""
import chromadb
from chromadb.config import Settings
from typing import List, Dict, Optional, Any
import logging
import os

# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)


class VectorStore:
    """
    Manages vector database operations using ChromaDB.
    Stores embeddings with metadata for retrieval.
    """
    
    def __init__(
        self,
        collection_name: str = "rag_chunks",
        persist_directory: str = "data/chroma_db"
    ):
        """
        Initialize the vector store.
        
        Args:
            collection_name: Name of the ChromaDB collection
            persist_directory: Directory to persist the database
        """
        self.collection_name = collection_name
        self.persist_directory = persist_directory
        
        # Create directory if it doesn't exist
        os.makedirs(persist_directory, exist_ok=True)
        
        # Initialize ChromaDB client
        self.client = chromadb.PersistentClient(
            path=persist_directory,
            settings=Settings(anonymized_telemetry=False)
        )
        
        # Get or create collection
        self.collection = self.client.get_or_create_collection(
            name=collection_name,
            metadata={"hnsw:space": "cosine"}  # Use cosine similarity
        )
        
        logger.info(f"Initialized VectorStore: collection='{collection_name}'")
    
    def add_chunks(self, chunks_with_embeddings: List[Dict[str, any]]) -> None:
        """
        Insert chunks with embeddings into the vector store.
        
        Args:
            chunks_with_embeddings: List of chunk dictionaries with 'embedding' key
        """
        if not chunks_with_embeddings:
            logger.warning("No chunks provided to add")
            return
        
        # Prepare data for ChromaDB
        ids = []
        embeddings = []
        documents = []
        metadatas = []
        
        for chunk in chunks_with_embeddings:
            # Extract required fields
            chunk_id = chunk.get('chunk_id', '')
            embedding = chunk.get('embedding', [])
            chunk_text = chunk.get('chunk_text', '')
            
            # Skip if missing required data
            if not chunk_id or not embedding or not chunk_text:
                logger.warning(f"Skipping chunk {chunk_id}: missing required data")
                continue
            
            ids.append(chunk_id)
            embeddings.append(embedding)
            documents.append(chunk_text)
            
            # Store metadata (everything except embedding)
            metadata = {
                'parent_url': chunk.get('parent_url', ''),
                'page_title': chunk.get('page_title', ''),
                'chunk_length': chunk.get('chunk_length', 0),
            }
            metadatas.append(metadata)
        
        # Add to collection
        try:
            self.collection.add(
                ids=ids,
                embeddings=embeddings,
                documents=documents,
                metadatas=metadatas
            )
            
            logger.info(f"✓ Added {len(ids)} chunks to vector store")
            
        except Exception as e:
            logger.error(f"Error adding chunks to vector store: {e}")
            raise
    
    def search(
        self,
        query_text: str,
        query_embedding: List[float],
        n_results: int = 5
    ) -> List[Dict[str, any]]:
        """
        Search for similar chunks using a query embedding.
        
        Args:
            query_text: The original query text (for logging)
            query_embedding: Embedding vector of the query
            n_results: Number of results to return
            
        Returns:
            List of similar chunks with metadata
        """
        try:
            results = self.collection.query(
                query_embeddings=[query_embedding],
                n_results=n_results,
                include=['documents', 'metadatas', 'distances']
            )
            
            # Format results
            formatted_results = []
            
            if results['ids'] and len(results['ids'][0]) > 0:
                for i in range(len(results['ids'][0])):
                    result = {
                        'chunk_id': results['ids'][0][i],
                        'chunk_text': results['documents'][0][i],
                        'parent_url': results['metadatas'][0][i].get('parent_url', ''),
                        'page_title': results['metadatas'][0][i].get('page_title', ''),
                        'distance': results['distances'][0][i],  # Lower is more similar
                        'similarity': 1 - results['distances'][0][i]  # Convert distance to similarity
                    }
                    formatted_results.append(result)
            
            logger.info(
                f"Search query: '{query_text[:50]}...' -> Found {len(formatted_results)} results"
            )
            
            return formatted_results
            
        except Exception as e:
            logger.error(f"Error searching vector store: {e}")
            raise
    
    def get_collection_info(self) -> Dict[str, any]:
        """
        Get information about the collection.
        
        Returns:
            Dictionary with collection statistics
        """
        count = self.collection.count()
        
        return {
            'collection_name': self.collection_name,
            'total_chunks': count,
            'persist_directory': self.persist_directory
        }
    
    def clear_collection(self) -> None:
        """
        Clear all data from the collection.
        Use with caution!
        """
        try:
            self.client.delete_collection(name=self.collection_name)
            self.collection = self.client.get_or_create_collection(
                name=self.collection_name,
                metadata={"hnsw:space": "cosine"}
            )
            logger.info(f"✓ Cleared collection '{self.collection_name}'")
        except Exception as e:
            logger.error(f"Error clearing collection: {e}")
            raise


if __name__ == "__main__":
    # Example usage
    print("="*70)
    print("VECTOR STORE DEMO")
    print("="*70)
    
    # This is just a structure demo - actual usage requires embeddings
    store = VectorStore()
    
    info = store.get_collection_info()
    print(f"\nCollection Info:")
    print(f"  Name: {info['collection_name']}")
    print(f"  Total chunks: {info['total_chunks']}")
    print(f"  Directory: {info['persist_directory']}")
