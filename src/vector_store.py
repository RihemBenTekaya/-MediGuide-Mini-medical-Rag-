"""
Vector Store Module for MediGuide
Manages ChromaDB for storing and retrieving medical document embeddings
"""

import os
import json
import chromadb
from chromadb.config import Settings
from typing import List, Dict, Any, Optional
import numpy as np
from tqdm import tqdm


class ChromaVectorStore:
    """Vector store using ChromaDB for document retrieval"""
    
    def __init__(self, 
                 persist_directory: str = "chroma_db",
                 collection_name: str = "medquad_collection"):
        """
        Initialize ChromaDB vector store
        
        Args:
            persist_directory: Directory to persist the database
            collection_name: Name of the collection
        """
        self.persist_directory = persist_directory
        self.collection_name = collection_name
        self.client = None
        self.collection = None
        
        self._initialize_client()
    
    def _initialize_client(self):
        """Initialize ChromaDB client and collection"""
        print(f"Initializing ChromaDB...")
        print(f"  Persist directory: {self.persist_directory}")
        print(f"  Collection name: {self.collection_name}")
        
        # Create persist directory if it doesn't exist
        os.makedirs(self.persist_directory, exist_ok=True)
        
        # Initialize client with persistence
        self.client = chromadb.PersistentClient(path=self.persist_directory)
        
        print("✓ ChromaDB client initialized")
    
    def create_collection(self, reset: bool = False):
        """
        Create or get collection
        
        Args:
            reset: If True, delete existing collection and create new one
        """
        if reset and self.collection_name in [col.name for col in self.client.list_collections()]:
            print(f"Deleting existing collection: {self.collection_name}")
            self.client.delete_collection(name=self.collection_name)
        
        # Get or create collection
        self.collection = self.client.get_or_create_collection(
            name=self.collection_name,
            metadata={"hnsw:space": "cosine"}  # Use cosine similarity
        )
        
        print(f"✓ Collection ready: {self.collection_name}")
        print(f"  Current document count: {self.collection.count()}")
    
    def add_documents(self, 
                     documents: List[Dict[str, Any]], 
                     batch_size: int = 100,
                     show_progress: bool = True):
        """
        Add documents with embeddings to the vector store
        
        Args:
            documents: List of document dictionaries with 'embedding' field
            batch_size: Number of documents to add per batch
            show_progress: Whether to show progress bar
        """
        if not self.collection:
            raise ValueError("Collection not initialized. Call create_collection() first.")
        
        print(f"\nAdding {len(documents)} documents to vector store...")
        
        # Prepare data for ChromaDB
        ids = []
        embeddings = []
        metadatas = []
        documents_text = []
        
        iterator = tqdm(documents, desc="Preparing documents") if show_progress else documents
        
        for doc in iterator:
            # Get document ID
            doc_id = doc.get('id', doc.get('chunk_id', str(len(ids))))
            ids.append(str(doc_id))
            
            # Get embedding
            embedding = doc.get('embedding')
            if isinstance(embedding, list):
                embedding = np.array(embedding)
            embeddings.append(embedding.tolist())
            
            # Get document text
            content = doc.get('content', '')
            documents_text.append(content)
            
            # Prepare metadata (ChromaDB doesn't support nested dicts well)
            metadata = doc.get('metadata', {})
            flat_metadata = {
                'source': metadata.get('source', 'unknown'),
                'source_url': metadata.get('source_url', ''),
                'question_type': metadata.get('question_type', 'general'),
                'language': metadata.get('language', 'en'),
                'parent_id': metadata.get('parent_id', ''),
                'chunk_index': metadata.get('chunk_index', 0),
                'original_question': metadata.get('original_question', '')
            }
            metadatas.append(flat_metadata)
        
        # Add documents in batches
        total_batches = (len(documents) + batch_size - 1) // batch_size
        
        for i in tqdm(range(0, len(documents), batch_size), 
                     total=total_batches, 
                     desc="Adding batches",
                     disable=not show_progress):
            
            batch_end = min(i + batch_size, len(documents))
            
            self.collection.add(
                ids=ids[i:batch_end],
                embeddings=embeddings[i:batch_end],
                documents=documents_text[i:batch_end],
                metadatas=metadatas[i:batch_end]
            )
        
        print(f"✓ Added {len(documents)} documents to collection")
        print(f"  Total documents in collection: {self.collection.count()}")
    
    def query(self, 
             query_embedding: np.ndarray, 
             top_k: int = 5,
             filter_metadata: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
        """
        Query the vector store with an embedding
        
        Args:
            query_embedding: Query embedding vector
            top_k: Number of results to return
            filter_metadata: Optional metadata filters
            
        Returns:
            Dictionary with ids, documents, distances, and metadatas
        """
        if not self.collection:
            raise ValueError("Collection not initialized. Call create_collection() first.")
        
        # Convert embedding to list if numpy array
        if isinstance(query_embedding, np.ndarray):
            query_embedding = query_embedding.tolist()
        
        # Query the collection
        results = self.collection.query(
            query_embeddings=[query_embedding],
            n_results=top_k,
            where=filter_metadata
        )
        
        # Format results
        formatted_results = {
            'ids': results['ids'][0] if results['ids'] else [],
            'documents': results['documents'][0] if results['documents'] else [],
            'distances': results['distances'][0] if results['distances'] else [],
            'metadatas': results['metadatas'][0] if results['metadatas'] else []
        }
        
        return formatted_results
    
    def query_by_text(self,
                     query_text: str,
                     embedder,
                     top_k: int = 5,
                     filter_metadata: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
        """
        Query using text (will be embedded internally)
        
        Args:
            query_text: Query text
            embedder: MultilingualEmbedder instance
            top_k: Number of results to return
            filter_metadata: Optional metadata filters
            
        Returns:
            Dictionary with retrieved documents and metadata
        """
        # Encode query
        query_embedding = embedder.encode_queries([query_text], show_progress=False)[0]
        
        # Query vector store
        return self.query(query_embedding, top_k=top_k, filter_metadata=filter_metadata)
    
    def get_by_ids(self, ids: List[str]) -> Dict[str, Any]:
        """
        Get documents by their IDs
        
        Args:
            ids: List of document IDs
            
        Returns:
            Dictionary with documents and metadata
        """
        if not self.collection:
            raise ValueError("Collection not initialized. Call create_collection() first.")
        
        results = self.collection.get(ids=ids)
        
        return {
            'ids': results['ids'],
            'documents': results['documents'],
            'metadatas': results['metadatas']
        }
    
    def delete_collection(self):
        """Delete the collection"""
        if self.collection_name in [col.name for col in self.client.list_collections()]:
            self.client.delete_collection(name=self.collection_name)
            print(f"✓ Deleted collection: {self.collection_name}")
            self.collection = None
    
    def get_collection_stats(self) -> Dict[str, Any]:
        """
        Get statistics about the collection
        
        Returns:
            Dictionary with collection statistics
        """
        if not self.collection:
            return {'error': 'Collection not initialized'}
        
        count = self.collection.count()
        
        # Sample a few documents to get metadata info
        sample = self.collection.peek(limit=10)
        
        stats = {
            'collection_name': self.collection_name,
            'total_documents': count,
            'persist_directory': self.persist_directory
        }
        
        # Count question types from sample
        if sample and sample['metadatas']:
            qtypes = [m.get('question_type', 'unknown') for m in sample['metadatas']]
            stats['sample_question_types'] = list(set(qtypes))
        
        return stats
    
    def export_collection(self, output_path: str):
        """
        Export collection data to JSON
        
        Args:
            output_path: Path to save the export
        """
        if not self.collection:
            raise ValueError("Collection not initialized")
        
        print(f"Exporting collection to {output_path}...")
        
        # Get all documents
        all_data = self.collection.get()
        
        export_data = {
            'collection_name': self.collection_name,
            'total_documents': len(all_data['ids']),
            'documents': []
        }
        
        for i in range(len(all_data['ids'])):
            doc = {
                'id': all_data['ids'][i],
                'content': all_data['documents'][i],
                'metadata': all_data['metadatas'][i]
            }
            export_data['documents'].append(doc)
        
        with open(output_path, 'w', encoding='utf-8') as f:
            json.dump(export_data, f, indent=2, ensure_ascii=False)
        
        print(f"✓ Exported {len(all_data['ids'])} documents")


def main():
    """Main function to demonstrate usage"""
    
    print("=" * 60)
    print("MediGuide - Vector Store Setup")
    print("=" * 60)
    
    # Initialize vector store
    vector_store = ChromaVectorStore(
        persist_directory="chroma_db",
        collection_name="medquad_collection"
    )
    
    # Create collection (reset if exists)
    vector_store.create_collection(reset=True)
    
    # Load documents with embeddings
    embeddings_path = "data/processed/chunks_with_embeddings.json"
    
    if not os.path.exists(embeddings_path):
        print(f"\n✗ Embeddings file not found at {embeddings_path}")
        print("  Please run embeddings.py first to generate embeddings")
        return
    
    print(f"\nLoading documents from {embeddings_path}...")
    with open(embeddings_path, 'r', encoding='utf-8') as f:
        documents = json.load(f)
    
    print(f"Loaded {len(documents)} documents with embeddings")
    
    # Add documents to vector store
    vector_store.add_documents(documents, batch_size=100)
    
    # Get collection statistics
    stats = vector_store.get_collection_stats()
    
    print("\n--- Collection Statistics ---")
    for key, value in stats.items():
        print(f"{key}: {value}")
    
    # Test retrieval with sample query
    print("\n--- Testing Retrieval ---")
    
    # We need the embedder to encode queries
    from embeddings import MultilingualEmbedder
    
    embedder = MultilingualEmbedder(model_name="intfloat/multilingual-e5-small")
    
    # Test queries in different languages
    test_queries = [
        "What are the symptoms of anemia?",  # English
        "Quels sont les symptômes de l'anémie ?"  # French
    ]
    
    for query in test_queries:
        print(f"\nQuery: {query}")
        
        results = vector_store.query_by_text(
            query_text=query,
            embedder=embedder,
            top_k=3
        )
        
        print(f"Retrieved {len(results['documents'])} documents:")
        
        for i, (doc, distance, metadata) in enumerate(zip(
            results['documents'],
            results['distances'],
            results['metadatas']
        )):
            print(f"\n  Result {i+1}:")
            print(f"  Distance: {distance:.4f}")
            print(f"  Source: {metadata.get('source', 'unknown')}")
            print(f"  Type: {metadata.get('question_type', 'unknown')}")
            print(f"  Content: {doc[:150]}...")
    
    # Export collection for backup
    export_path = "results/vector_store_export.json"
    os.makedirs("results", exist_ok=True)
    vector_store.export_collection(export_path)
    
    print("\n✓ Vector store setup completed successfully!")


if __name__ == "__main__":
    main()
