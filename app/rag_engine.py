"""
RAG Engine: Retrieval and Generation module.
Handles query retrieval and answer generation using LLM.
"""
import os
from typing import List, Dict, Optional, Any
from dotenv import load_dotenv
from openai import OpenAI
import logging

from app.embedder import EmbeddingGenerator
from app.vactorstore import VectorStore

# Load environment variables
load_dotenv()

# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)


class RAGEngine:
    """
    Retrieval Augmented Generation Engine.
    Combines retrieval (vector search) with generation (LLM).
    """
    
    def __init__(
        self,
        vector_store: Optional[VectorStore] = None,
        embedding_generator: Optional[EmbeddingGenerator] = None,
        llm_model: str = "gpt-3.5-turbo",
        api_key: Optional[str] = None
    ):
        """
        Initialize the RAG Engine.
        
        Args:
            vector_store: VectorStore instance (if None, creates new one)
            embedding_generator: EmbeddingGenerator instance (if None, creates new one)
            llm_model: OpenAI LLM model to use for generation
            api_key: OpenAI API key (if None, reads from environment)
        """
        # Initialize vector store
        self.vector_store = vector_store or VectorStore()
        
        # Initialize embedding generator
        self.embedding_generator = embedding_generator or EmbeddingGenerator()
        
        # Initialize LLM client
        self.llm_model = llm_model
        api_key = api_key or os.getenv("OPENAI_API_KEY")
        
        if not api_key:
            raise ValueError(
                "OpenAI API key not found! "
                "Set OPENAI_API_KEY in .env file or pass as parameter."
            )
        
        self.llm_client = OpenAI(api_key=api_key)
        
        logger.info(f"Initialized RAGEngine with LLM model: {self.llm_model}")
    
    def retrieve(self, query: str, top_k: int = 5) -> List[Dict[str, any]]:
        """
        Build a retrieval function:
        - Embed the user query
        - Fetch top relevant chunks
        - Return chunks and metadata
        
        Args:
            query: User query/question
            top_k: Number of top chunks to retrieve
            
        Returns:
            List of relevant chunks with metadata
        """
        logger.info(f"Retrieving chunks for query: '{query}'")
        
        try:
            # Step 1: Embed the user query
            query_embedding = self.embedding_generator.get_embedding(query)
            logger.info(f"✓ Generated query embedding (dimensions: {len(query_embedding)})")
            
            # Step 2: Fetch top relevant chunks from vector store
            retrieved_chunks = self.vector_store.search(
                query_text=query,
                query_embedding=query_embedding,
                n_results=top_k
            )
            
            logger.info(f"✓ Retrieved {len(retrieved_chunks)} relevant chunks")
            
            # Step 3: Return chunks and metadata
            return retrieved_chunks
            
        except Exception as e:
            logger.error(f"Error in retrieval: {e}")
            raise
    
    def generate_answer(
        self,
        query: str,
        retrieved_chunks: List[Dict[str, any]],
        max_context_length: int = 2000
    ) -> Dict[str, any]:
        """
        Build an answer generation function:
        - Prepare a prompt with retrieved context
        - Call the language model
        - Instruct it to answer only from the given context
        - Return final answer and list of source URLs
        
        Args:
            query: User query/question
            retrieved_chunks: List of retrieved chunks with metadata
            max_context_length: Maximum characters of context to include
            
        Returns:
            Dictionary with 'answer', 'sources', and 'metadata'
        """
        logger.info(f"Generating answer for query: '{query}'")
        
        if not retrieved_chunks:
            return {
                'answer': "I couldn't find any relevant information to answer your question.",
                'sources': [],
                'metadata': {
                    'chunks_used': 0,
                    'model': self.llm_model
                }
            }
        
        try:
            # Step 1: Prepare context from retrieved chunks
            context_parts = []
            total_length = 0
            source_urls = set()
            
            for chunk in retrieved_chunks:
                chunk_text = chunk.get('chunk_text', '')
                chunk_length = len(chunk_text)
                
                # Check if adding this chunk would exceed max length
                if total_length + chunk_length > max_context_length:
                    break
                
                context_parts.append(chunk_text)
                total_length += chunk_length
                
                # Collect source URLs
                url = chunk.get('parent_url', '')
                if url:
                    source_urls.add(url)
            
            context = "\n\n".join(context_parts)
            
            # Step 2: Prepare prompt with retrieved context
            prompt = f"""You are a helpful assistant that answers questions based ONLY on the provided context.

Context:
{context}

Question: {query}

Instructions:
1. Answer the question using ONLY the information from the context above.
2. If the context doesn't contain enough information to answer the question, say "I don't have enough information to answer this question based on the provided context."
3. Do not use any information outside of the provided context.
4. Be concise and accurate.
5. If you reference specific information, mention it naturally in your answer.

Answer:"""
            
            # Step 3: Call the language model
            logger.info(f"Calling LLM ({self.llm_model}) to generate answer...")
            
            response = self.llm_client.chat.completions.create(
                model=self.llm_model,
                messages=[
                    {
                        "role": "system",
                        "content": "You are a helpful assistant that answers questions based only on the provided context. Do not use any information outside the given context."
                    },
                    {
                        "role": "user",
                        "content": prompt
                    }
                ],
                temperature=0.7,
                max_tokens=500
            )
            
            # Extract answer
            answer = response.choices[0].message.content.strip()
            
            logger.info(f"✓ Generated answer (length: {len(answer)} chars)")
            
            # Step 4: Return final answer and list of source URLs
            return {
                'answer': answer,
                'sources': list(source_urls),
                'metadata': {
                    'chunks_used': len(context_parts),
                    'total_chunks_retrieved': len(retrieved_chunks),
                    'model': self.llm_model,
                    'context_length': total_length
                }
            }
            
        except Exception as e:
            logger.error(f"Error generating answer: {e}")
            raise
    
    def query(self, question: str, top_k: int = 5) -> Dict[str, any]:
        """
        Complete RAG pipeline: Retrieve + Generate.
        
        Args:
            question: User question
            top_k: Number of chunks to retrieve
            
        Returns:
            Complete response with answer, sources, and metadata
        """
        # Step 1: Retrieve relevant chunks
        retrieved_chunks = self.retrieve(question, top_k=top_k)
        
        # Step 2: Generate answer
        result = self.generate_answer(question, retrieved_chunks)
        
        # Add retrieval metadata
        result['metadata']['retrieved_chunks'] = len(retrieved_chunks)
        
        return result

