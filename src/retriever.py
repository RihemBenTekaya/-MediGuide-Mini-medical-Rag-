"""
Retriever Module for MediGuide
Implements dense, sparse (BM25), and hybrid retrieval methods
"""

import json
import numpy as np
from typing import List, Dict, Any, Optional, Tuple
from rank_bm25 import BM25Okapi
from collections import defaultdict


class MedicalRetriever:
    """Multi-strategy retriever for medical documents"""
    
    def __init__(self, 
                 vector_store=None, 
                 embedder=None,
                 documents: Optional[List[Dict[str, Any]]] = None):
        """
        Initialize the retriever
        
        Args:
            vector_store: ChromaVectorStore instance for dense retrieval
            embedder: MultilingualEmbedder instance for encoding queries
            documents: List of documents for BM25 (optional)
        """
        self.vector_store = vector_store
        self.embedder = embedder
        self.documents = documents or []
        self.bm25 = None
        self.doc_id_to_idx = {}
        
        if documents:
            self._initialize_bm25()
    
    def _initialize_bm25(self):
        """Initialize BM25 for sparse retrieval with better tokenization"""
        print(f"Initializing BM25 with {len(self.documents)} documents...")
        
        # Tokenize documents with better preprocessing
        tokenized_docs = []
        for idx, doc in enumerate(self.documents):
            content = doc.get('content', '')
            # Better tokenization: lowercase, remove punctuation, split
            import re
            # Remove punctuation but keep letters and numbers
            content_clean = re.sub(r'[^\w\s]', ' ', content.lower())
            # Split and filter empty tokens
            tokens = [t for t in content_clean.split() if t.strip()]
            tokenized_docs.append(tokens)
            
            # Map document ID to index
            doc_id = doc.get('id', str(idx))
            self.doc_id_to_idx[doc_id] = idx
        
        # Create BM25 index
        self.bm25 = BM25Okapi(tokenized_docs)
        
        print(f"✓ BM25 initialized with {len(tokenized_docs)} documents")
        
        # Debug: check if anemia docs are indexed
        anemia_count = sum(1 for tokens in tokenized_docs if 'anemia' in tokens)
        print(f"  Documents containing 'anemia': {anemia_count}")
    
    def dense_retrieve(self, 
                      query: str, 
                      top_k: int = 5,
                      filter_metadata: Optional[Dict[str, Any]] = None) -> List[Dict[str, Any]]:
        """
        Dense retrieval using vector embeddings
        
        Args:
            query: Query text
            top_k: Number of results to return
            filter_metadata: Optional metadata filters
            
        Returns:
            List of retrieved documents with scores
        """
        if not self.vector_store or not self.embedder:
            raise ValueError("Vector store and embedder required for dense retrieval")
        
        # Query vector store
        results = self.vector_store.query_by_text(
            query_text=query,
            embedder=self.embedder,
            top_k=top_k,
            filter_metadata=filter_metadata
        )
        
        # Format results
        retrieved_docs = []
        for i, (doc_id, content, distance, metadata) in enumerate(zip(
            results['ids'],
            results['documents'],
            results['distances'],
            results['metadatas']
        )):
            retrieved_docs.append({
                'id': doc_id,
                'content': content,
                'score': 1 - distance,  # Convert distance to similarity score
                'distance': distance,
                'metadata': metadata,
                'rank': i + 1,
                'method': 'dense'
            })
        
        return retrieved_docs
    
    def sparse_retrieve(self, 
                       query: str, 
                       top_k: int = 5) -> List[Dict[str, Any]]:
        """
        Sparse retrieval using BM25
        
        Args:
            query: Query text
            top_k: Number of results to return
            
        Returns:
            List of retrieved documents with scores
        """
        if not self.bm25:
            raise ValueError("BM25 not initialized. Provide documents during initialization.")
        
        # Tokenize query with same preprocessing as documents
        import re
        query_clean = re.sub(r'[^\w\s]', ' ', query.lower())
        query_tokens = [t for t in query_clean.split() if t.strip()]
        
        # Get BM25 scores
        scores = self.bm25.get_scores(query_tokens)
        
        # Get top-k indices
        top_indices = np.argsort(scores)[::-1][:top_k]
        
        # Format results
        retrieved_docs = []
        for rank, idx in enumerate(top_indices):
            doc = self.documents[idx]
            retrieved_docs.append({
                'id': doc.get('id', str(idx)),
                'content': doc.get('content', ''),
                'score': float(scores[idx]),
                'metadata': doc.get('metadata', {}),
                'rank': rank + 1,
                'method': 'sparse'
            })
        
        return retrieved_docs
    
    def hybrid_retrieve(self, 
                       query: str, 
                       top_k: int = 5,
                       dense_weight: float = 0.5,
                       sparse_weight: float = 0.5,
                       filter_metadata: Optional[Dict[str, Any]] = None) -> List[Dict[str, Any]]:
        """
        Hybrid retrieval combining dense and sparse methods
        
        Args:
            query: Query text
            top_k: Number of results to return
            dense_weight: Weight for dense retrieval scores
            sparse_weight: Weight for sparse retrieval scores
            filter_metadata: Optional metadata filters
            
        Returns:
            List of retrieved documents with combined scores
        """
        # Get results from both methods
        dense_results = self.dense_retrieve(query, top_k=top_k * 2, filter_metadata=filter_metadata)
        sparse_results = self.sparse_retrieve(query, top_k=top_k * 2)
        
        # Normalize scores
        dense_scores = [doc['score'] for doc in dense_results]
        sparse_scores = [doc['score'] for doc in sparse_results]
        
        # Min-max normalization
        def normalize_scores(scores):
            if not scores or max(scores) == min(scores):
                return [0.5] * len(scores)
            return [(s - min(scores)) / (max(scores) - min(scores)) for s in scores]
        
        dense_norm = normalize_scores(dense_scores)
        sparse_norm = normalize_scores(sparse_scores)
        
        # Update normalized scores
        for doc, norm_score in zip(dense_results, dense_norm):
            doc['norm_score'] = norm_score
        
        for doc, norm_score in zip(sparse_results, sparse_norm):
            doc['norm_score'] = norm_score
        
        # Combine scores
        combined_scores = defaultdict(lambda: {'score': 0, 'doc': None, 'methods': []})
        
        for doc in dense_results:
            doc_id = doc['id']
            combined_scores[doc_id]['score'] += doc['norm_score'] * dense_weight
            combined_scores[doc_id]['doc'] = doc
            combined_scores[doc_id]['methods'].append('dense')
        
        for doc in sparse_results:
            doc_id = doc['id']
            if combined_scores[doc_id]['doc'] is None:
                combined_scores[doc_id]['doc'] = doc
            combined_scores[doc_id]['score'] += doc['norm_score'] * sparse_weight
            combined_scores[doc_id]['methods'].append('sparse')
        
        # Sort by combined score
        sorted_results = sorted(
            combined_scores.items(),
            key=lambda x: x[1]['score'],
            reverse=True
        )[:top_k]
        
        # Format final results
        retrieved_docs = []
        for rank, (doc_id, data) in enumerate(sorted_results):
            doc = data['doc']
            doc['score'] = data['score']
            doc['rank'] = rank + 1
            doc['method'] = 'hybrid'
            doc['retrieval_methods'] = data['methods']
            retrieved_docs.append(doc)
        
        return retrieved_docs
    
    def retrieve(self, 
                query: str, 
                method: str = 'hybrid',
                top_k: int = 5,
                **kwargs) -> List[Dict[str, Any]]:
        """
        Main retrieval method with strategy selection
        
        Args:
            query: Query text
            method: Retrieval method ('dense', 'sparse', or 'hybrid')
            top_k: Number of results to return
            **kwargs: Additional arguments for specific methods
            
        Returns:
            List of retrieved documents
        """
        if method == 'dense':
            return self.dense_retrieve(query, top_k=top_k, **kwargs)
        elif method == 'sparse':
            return self.sparse_retrieve(query, top_k=top_k)
        elif method == 'hybrid':
            return self.hybrid_retrieve(query, top_k=top_k, **kwargs)
        else:
            raise ValueError(f"Unknown retrieval method: {method}")
    
    def format_retrieved_context(self, 
                                retrieved_docs: List[Dict[str, Any]],
                                max_context_length: int = 2000) -> Tuple[str, List[Dict[str, Any]]]:
        """
        Format retrieved documents into context string for LLM
        
        Args:
            retrieved_docs: List of retrieved documents
            max_context_length: Maximum character length for context
            
        Returns:
            Tuple of (context_string, sources_list)
        """
        context_parts = []
        sources = []
        current_length = 0
        
        for i, doc in enumerate(retrieved_docs):
            content = doc['content']
            metadata = doc.get('metadata', {})
            
            # Create context snippet
            snippet = f"[Document {i+1}]\n{content}\n"
            snippet_length = len(snippet)
            
            # Check if adding this would exceed max length
            if current_length + snippet_length > max_context_length:
                # Truncate last document
                remaining = max_context_length - current_length
                if remaining > 100:
                    snippet = f"[Document {i+1}]\n{content[:remaining-20]}...\n"
                    context_parts.append(snippet)
                break
            
            context_parts.append(snippet)
            current_length += snippet_length
            
            # Add to sources
            source_info = {
                'rank': doc.get('rank', i + 1),
                'score': doc.get('score', 0),
                'source': metadata.get('source', 'Unknown'),
                'question_type': metadata.get('question_type', 'general'),
                'method': doc.get('method', 'unknown')
            }
            sources.append(source_info)
        
        context_string = "\n".join(context_parts)
        
        return context_string, sources
    
    def get_retriever_stats(self) -> Dict[str, Any]:
        """
        Get statistics about the retriever
        
        Returns:
            Dictionary with retriever statistics
        """
        stats = {
            'has_vector_store': self.vector_store is not None,
            'has_embedder': self.embedder is not None,
            'has_bm25': self.bm25 is not None,
            'num_documents': len(self.documents)
        }
        
        if self.vector_store:
            stats.update(self.vector_store.get_collection_stats())
        
        return stats


def main():
    """Main function to demonstrate usage"""
    import os
    from embeddings import MultilingualEmbedder
    from vector_store import ChromaVectorStore
    
    print("=" * 60)
    print("MediGuide - Retrieval System")
    print("=" * 60)
    
    # Initialize components
    print("\n--- Initializing Components ---")
    
    # Load embedder
    embedder = MultilingualEmbedder(model_name="intfloat/multilingual-e5-small")
    
    # Load vector store
    vector_store = ChromaVectorStore(
        persist_directory="chroma_db",
        collection_name="medquad_collection"
    )
    vector_store.create_collection(reset=False)
    
    # Load documents for BM25
    chunks_path = "data/processed/chunks.json"
    if os.path.exists(chunks_path):
        with open(chunks_path, 'r', encoding='utf-8') as f:
            documents = json.load(f)
        print(f"Loaded {len(documents)} documents for BM25")
    else:
        documents = []
        print("Warning: No documents loaded for BM25")
    
    # Initialize retriever
    retriever = MedicalRetriever(
        vector_store=vector_store,
        embedder=embedder,
        documents=documents
    )
    
    # Get retriever stats
    stats = retriever.get_retriever_stats()
    print("\n--- Retriever Statistics ---")
    for key, value in stats.items():
        print(f"{key}: {value}")
    
    # Test queries
    test_queries = [
        ("What are the symptoms of anemia?", "English"),
        ("Quels sont les symptômes de l'anémie ?", "French"),
        ("How to prevent diabetes?", "English"),
        ("Comment prévenir le diabète ?", "French")
    ]
    
    # Test different retrieval methods
    methods = ['dense', 'sparse', 'hybrid']
    
    for query, lang in test_queries[:2]:  # Test first 2 queries
        print("\n" + "=" * 60)
        print(f"Query ({lang}): {query}")
        print("=" * 60)
        
        for method in methods:
            print(f"\n--- {method.upper()} Retrieval ---")
            
            try:
                results = retriever.retrieve(
                    query=query,
                    method=method,
                    top_k=3
                )
                
                print(f"Retrieved {len(results)} documents:")
                
                for doc in results:
                    print(f"\n  Rank {doc['rank']}:")
                    print(f"  Score: {doc['score']:.4f}")
                    print(f"  Method: {doc.get('method', 'unknown')}")
                    if 'retrieval_methods' in doc:
                        print(f"  Combined from: {doc['retrieval_methods']}")
                    print(f"  Content: {doc['content'][:100]}...")
                    
            except Exception as e:
                print(f"  Error: {e}")
        
        # Test context formatting
        print(f"\n--- Formatted Context (Hybrid) ---")
        results = retriever.retrieve(query=query, method='hybrid', top_k=5)
        context, sources = retriever.format_retrieved_context(results, max_context_length=1000)
        
        print(f"Context length: {len(context)} characters")
        print(f"Number of sources: {len(sources)}")
        print(f"\nContext preview:\n{context[:500]}...\n")
        
        print("Sources:")
        for i, source in enumerate(sources):
            print(f"  {i+1}. Score: {source['score']:.4f} | Type: {source['question_type']} | Method: {source['method']}")
    
    print("\n✓ Retrieval system testing completed!")


if __name__ == "__main__":
    main()
