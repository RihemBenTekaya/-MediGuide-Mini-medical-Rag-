"""
Embeddings Module for MediGuide
Generates multilingual embeddings using E5-small model for cross-lingual retrieval
"""

import os
import json
import numpy as np
from typing import List, Dict, Any, Union
from sentence_transformers import SentenceTransformer
from tqdm import tqdm
import torch


class MultilingualEmbedder:
    """Generate multilingual embeddings for documents and queries"""
    
    def __init__(self, model_name: str = "intfloat/multilingual-e5-small"):
        """
        Initialize the multilingual embedder
        
        Args:
            model_name: Name of the sentence transformer model
        """
        self.model_name = model_name
        self.model = None
        self.embedding_dim = None
        
        print(f"Initializing embedder: {model_name}")
        self._load_model()
    
    def _load_model(self):
        """Load the sentence transformer model"""
        try:
            # Check if CUDA is available
            device = "cuda" if torch.cuda.is_available() else "cpu"
            print(f"Using device: {device}")
            
            self.model = SentenceTransformer(self.model_name, device=device)
            
            # Get embedding dimension
            self.embedding_dim = self.model.get_sentence_embedding_dimension()
            
            print(f"✓ Model loaded successfully")
            print(f"  Embedding dimension: {self.embedding_dim}")
            print(f"  Max sequence length: {self.model.max_seq_length}")
            
        except Exception as e:
            print(f"✗ Error loading model: {e}")
            raise
    
    def encode_documents(self, documents: List[str], 
                        batch_size: int = 32, 
                        show_progress: bool = True) -> np.ndarray:
        """
        Encode documents with passage prefix for E5 models
        
        Args:
            documents: List of document texts
            batch_size: Batch size for encoding
            show_progress: Whether to show progress bar
            
        Returns:
            Array of embeddings (num_docs x embedding_dim)
        """
        if not documents:
            return np.array([])
        
        # Add E5 passage prefix
        documents_with_prefix = [f"passage: {doc}" for doc in documents]
        
        if show_progress:
            print(f"\nEncoding {len(documents)} documents...")
        
        # Encode with progress bar
        embeddings = self.model.encode(
            documents_with_prefix,
            batch_size=batch_size,
            show_progress_bar=show_progress,
            convert_to_numpy=True,
            normalize_embeddings=True  # L2 normalization for cosine similarity
        )
        
        if show_progress:
            print(f"✓ Generated embeddings: {embeddings.shape}")
        
        return embeddings
    
    def encode_queries(self, queries: List[str], 
                      batch_size: int = 32, 
                      show_progress: bool = True) -> np.ndarray:
        """
        Encode queries with query prefix for E5 models
        
        Args:
            queries: List of query texts
            batch_size: Batch size for encoding
            show_progress: Whether to show progress bar
            
        Returns:
            Array of embeddings (num_queries x embedding_dim)
        """
        if not queries:
            return np.array([])
        
        # Add E5 query prefix
        queries_with_prefix = [f"query: {query}" for query in queries]
        
        if show_progress:
            print(f"\nEncoding {len(queries)} queries...")
        
        # Encode with progress bar
        embeddings = self.model.encode(
            queries_with_prefix,
            batch_size=batch_size,
            show_progress_bar=show_progress,
            convert_to_numpy=True,
            normalize_embeddings=True
        )
        
        if show_progress:
            print(f"✓ Generated query embeddings: {embeddings.shape}")
        
        return embeddings
    
    def embed_documents_from_list(self, documents: List[Dict[str, Any]], 
                                 content_field: str = 'content',
                                 batch_size: int = 32) -> List[Dict[str, Any]]:
        """
        Add embeddings to list of document dictionaries
        
        Args:
            documents: List of document dictionaries
            content_field: Field containing the text to embed
            batch_size: Batch size for encoding
            
        Returns:
            List of documents with added 'embedding' field
        """
        print(f"\nEmbedding {len(documents)} documents...")
        
        # Extract texts
        texts = [doc.get(content_field, '') for doc in documents]
        
        # Generate embeddings
        embeddings = self.encode_documents(texts, batch_size=batch_size, show_progress=True)
        
        # Add embeddings to documents
        documents_with_embeddings = []
        for doc, embedding in zip(documents, embeddings):
            doc_copy = doc.copy()
            doc_copy['embedding'] = embedding.tolist()  # Convert to list for JSON serialization
            documents_with_embeddings.append(doc_copy)
        
        print(f"✓ Added embeddings to {len(documents_with_embeddings)} documents")
        
        return documents_with_embeddings
    
    def save_embeddings(self, documents_with_embeddings: List[Dict[str, Any]], 
                       output_path: str):
        """
        Save documents with embeddings to disk
        
        Args:
            documents_with_embeddings: Documents with embedding field
            output_path: Path to save the file
        """
        # Ensure directory exists
        os.makedirs(os.path.dirname(output_path), exist_ok=True)
        
        with open(output_path, 'w', encoding='utf-8') as f:
            json.dump(documents_with_embeddings, f, indent=2, ensure_ascii=False)
        
        print(f"✓ Saved embeddings to {output_path}")
    
    def load_embeddings(self, input_path: str) -> List[Dict[str, Any]]:
        """
        Load documents with embeddings from disk
        
        Args:
            input_path: Path to the embeddings file
            
        Returns:
            List of documents with embeddings
        """
        with open(input_path, 'r', encoding='utf-8') as f:
            documents = json.load(f)
        
        # Convert embeddings back to numpy arrays
        for doc in documents:
            if 'embedding' in doc:
                doc['embedding'] = np.array(doc['embedding'])
        
        print(f"Loaded {len(documents)} documents with embeddings from {input_path}")
        
        return documents
    
    def test_cross_lingual_similarity(self, 
                                     french_queries: List[str], 
                                     english_docs: List[str]) -> np.ndarray:
        """
        Test cross-lingual similarity between French queries and English documents
        
        Args:
            french_queries: List of French queries
            english_docs: List of English documents
            
        Returns:
            Similarity matrix (num_queries x num_docs)
        """
        print("\n--- Testing Cross-Lingual Similarity ---")
        print(f"French queries: {len(french_queries)}")
        print(f"English documents: {len(english_docs)}")
        
        # Encode queries and documents
        query_embeddings = self.encode_queries(french_queries, show_progress=False)
        doc_embeddings = self.encode_documents(english_docs, show_progress=False)
        
        # Calculate cosine similarity (already normalized, so just dot product)
        similarity = np.dot(query_embeddings, doc_embeddings.T)
        
        print(f"✓ Similarity matrix shape: {similarity.shape}")
        
        return similarity
    
    def get_model_info(self) -> Dict[str, Any]:
        """
        Get information about the embedding model
        
        Returns:
            Dictionary with model information
        """
        return {
            'model_name': self.model_name,
            'embedding_dim': self.embedding_dim,
            'max_seq_length': self.model.max_seq_length,
            'device': str(self.model.device),
            'tokenizer': type(self.model.tokenizer).__name__
        }


def main():
    """Main function to demonstrate usage"""
    import json
    
    print("=" * 60)
    print("MediGuide - Multilingual Embeddings")
    print("=" * 60)
    
    # Initialize embedder
    embedder = MultilingualEmbedder(model_name="intfloat/multilingual-e5-small")
    
    # Display model info
    model_info = embedder.get_model_info()
    print("\n--- Model Information ---")
    for key, value in model_info.items():
        print(f"{key}: {value}")
    
    # Test cross-lingual similarity
    french_queries = [
        "Quels sont les symptômes de l'anémie ?",
        "Comment prévenir le diabète ?",
        "Qu'est-ce qu'une IRM ?"
    ]
    
    english_docs = [
        "Anemia symptoms include fatigue, weakness, pale skin, and shortness of breath.",
        "Diabetes prevention involves maintaining a healthy weight, exercising regularly, and eating a balanced diet.",
        "MRI (Magnetic Resonance Imaging) is a medical imaging technique that uses magnetic fields to create detailed images of organs and tissues."
    ]
    
    similarity = embedder.test_cross_lingual_similarity(french_queries, english_docs)
    
    print("\n--- Cross-Lingual Similarity Scores ---")
    for i, query in enumerate(french_queries):
        print(f"\nQuery {i+1} (FR): {query}")
        for j, doc in enumerate(english_docs):
            print(f"  Doc {j+1} (EN): {similarity[i, j]:.4f} - {doc[:60]}...")
    
    # Load preprocessed documents
    chunks_path = "data/processed/chunks.json"
    
    if os.path.exists(chunks_path):
        print(f"\n--- Processing Chunks from {chunks_path} ---")
        
        with open(chunks_path, 'r', encoding='utf-8') as f:
            chunks = json.load(f)
        
        # Limit for demo (use all in production)
        # chunks = chunks[:100]  # Uncomment to test with smaller subset
        
        print(f"Loaded {len(chunks)} chunks")
        
        # Generate embeddings
        chunks_with_embeddings = embedder.embed_documents_from_list(
            chunks, 
            content_field='content',
            batch_size=32
        )
        
        # Save embeddings
        output_path = "data/processed/chunks_with_embeddings.json"
        embedder.save_embeddings(chunks_with_embeddings, output_path)
        
        # Display statistics
        print("\n--- Embedding Statistics ---")
        print(f"Total chunks embedded: {len(chunks_with_embeddings)}")
        print(f"Embedding dimension: {len(chunks_with_embeddings[0]['embedding'])}")
        
        # Calculate average embedding norm (should be ~1.0 due to normalization)
        embeddings_array = np.array([doc['embedding'] for doc in chunks_with_embeddings])
        avg_norm = np.mean(np.linalg.norm(embeddings_array, axis=1))
        print(f"Average embedding norm: {avg_norm:.4f}")
        
        print("\n✓ Embeddings generation completed successfully!")
    else:
        print(f"\n✗ Chunks file not found at {chunks_path}")
        print("  Please run preprocessing.py first")


if __name__ == "__main__":
    main()
