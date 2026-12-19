"""
Text Preprocessing Module for MediGuide
Cleans and prepares medical text for embedding and retrieval
"""

import re
import unicodedata
from typing import List, Dict, Any
from tqdm import tqdm


class TextPreprocessor:
    """Preprocess medical text documents"""
    
    def __init__(self, lowercase: bool = False, remove_urls: bool = True):
        """
        Initialize text preprocessor
        
        Args:
            lowercase: Whether to convert text to lowercase
            remove_urls: Whether to remove URLs from text
        """
        self.lowercase = lowercase
        self.remove_urls = remove_urls
    
    def clean_text(self, text: str) -> str:
        """
        Clean and normalize text
        
        Args:
            text: Raw text string
            
        Returns:
            Cleaned text
        """
        if not text or not isinstance(text, str):
            return ""
        
        # Normalize unicode characters
        text = unicodedata.normalize('NFKC', text)
        
        # Remove URLs if specified
        if self.remove_urls:
            text = re.sub(r'http[s]?://(?:[a-zA-Z]|[0-9]|[$-_@.&+]|[!*\\(\\),]|(?:%[0-9a-fA-F][0-9a-fA-F]))+', '', text)
        
        # Remove HTML tags
        text = re.sub(r'<[^>]+>', '', text)
        
        # Remove excessive whitespace
        text = re.sub(r'\s+', ' ', text)
        
        # Remove leading/trailing whitespace
        text = text.strip()
        
        # Lowercase if specified
        if self.lowercase:
            text = text.lower()
        
        return text
    
    def remove_duplicates(self, documents: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
        """
        Remove duplicate documents based on content
        
        Args:
            documents: List of document dictionaries
            
        Returns:
            List of unique documents
        """
        seen_content = set()
        unique_docs = []
        
        for doc in documents:
            content = doc.get('content', '')
            
            # Create a simplified version for comparison
            normalized = self.clean_text(content).lower()
            
            if normalized not in seen_content and len(normalized) > 10:
                seen_content.add(normalized)
                unique_docs.append(doc)
        
        removed = len(documents) - len(unique_docs)
        if removed > 0:
            print(f"Removed {removed} duplicate documents")
        
        return unique_docs
    
    def filter_by_length(self, documents: List[Dict[str, Any]], 
                        min_length: int = 50, 
                        max_length: int = 10000) -> List[Dict[str, Any]]:
        """
        Filter documents by content length
        
        Args:
            documents: List of document dictionaries
            min_length: Minimum character count
            max_length: Maximum character count
            
        Returns:
            Filtered list of documents
        """
        filtered_docs = []
        
        for doc in documents:
            content_length = len(doc.get('content', ''))
            
            if min_length <= content_length <= max_length:
                filtered_docs.append(doc)
        
        removed = len(documents) - len(filtered_docs)
        if removed > 0:
            print(f"Filtered out {removed} documents (length constraints: {min_length}-{max_length} chars)")
        
        return filtered_docs
    
    def process_documents(self, documents: List[Dict[str, Any]], 
                         verbose: bool = True) -> List[Dict[str, Any]]:
        """
        Process a list of documents
        
        Args:
            documents: List of document dictionaries
            verbose: Whether to show progress
            
        Returns:
            List of processed documents
        """
        if verbose:
            print(f"\nPreprocessing {len(documents)} documents...")
        
        processed_docs = []
        
        iterator = tqdm(documents, desc="Preprocessing") if verbose else documents
        
        for doc in iterator:
            # Clean content
            cleaned_content = self.clean_text(doc.get('content', ''))
            
            # Clean question if present
            cleaned_question = self.clean_text(doc.get('question', ''))
            
            # Skip if content is too short after cleaning
            if len(cleaned_content) < 20:
                continue
            
            # Create processed document
            processed_doc = {
                'id': doc.get('id', ''),
                'content': cleaned_content,
                'question': cleaned_question,
                'metadata': doc.get('metadata', {})
            }
            
            processed_docs.append(processed_doc)
        
        if verbose:
            print(f"✓ Processed {len(processed_docs)} documents")
            print(f"  Removed {len(documents) - len(processed_docs)} invalid documents")
        
        return processed_docs
    
    def chunk_text(self, text: str, 
                   chunk_size: int = 500, 
                   chunk_overlap: int = 50) -> List[str]:
        """
        Split text into overlapping chunks (memory-efficient generator-based)
        
        Args:
            text: Text to chunk
            chunk_size: Maximum characters per chunk
            chunk_overlap: Number of overlapping characters
            
        Returns:
            List of text chunks
        """
        if not text:
            return []
        
        if len(text) <= chunk_size:
            return [text]
        
        # Use generator to save memory, then convert to list
        def generate_chunks():
            start = 0
            text_len = len(text)
            
            while start < text_len:
                end = min(start + chunk_size, text_len)
                
                # Try to break at sentence boundary (simpler approach)
                if end < text_len:
                    # Look for period followed by space
                    for i in range(end, max(start, end - 100), -1):
                        if text[i-1:i+1] == '. ':
                            end = i
                            break
                
                chunk = text[start:end].strip()
                if chunk:
                    yield chunk
                
                # Move start position
                start = end - chunk_overlap if end < text_len else text_len
                
                # Prevent infinite loop
                if start <= 0 or (start >= text_len):
                    break
        
        return list(generate_chunks())
    
    def create_chunks(self, documents: List[Dict[str, Any]], 
                     chunk_size: int = 500, 
                     chunk_overlap: int = 50,
                     verbose: bool = True,
                     batch_size: int = 1000) -> List[Dict[str, Any]]:
        """
        Create chunks from documents with metadata preservation (memory-efficient)
        
        Args:
            documents: List of document dictionaries
            chunk_size: Maximum characters per chunk
            chunk_overlap: Number of overlapping characters
            verbose: Whether to show progress
            batch_size: Process documents in batches to save memory
            
        Returns:
            List of chunk dictionaries with metadata
        """
        if verbose:
            print(f"\nCreating chunks (size={chunk_size}, overlap={chunk_overlap})...")
            print(f"Processing in batches of {batch_size} documents...")
        
        all_chunks = []
        chunk_id = 0
        
        # Process in batches to avoid memory issues
        num_batches = (len(documents) + batch_size - 1) // batch_size
        
        for batch_idx in range(num_batches):
            start_idx = batch_idx * batch_size
            end_idx = min(start_idx + batch_size, len(documents))
            batch = documents[start_idx:end_idx]
            
            if verbose:
                print(f"Batch {batch_idx + 1}/{num_batches}: Processing documents {start_idx}-{end_idx}")
            
            iterator = tqdm(batch, desc=f"Chunking batch {batch_idx + 1}") if verbose else batch
            
            for doc in iterator:
                content = doc.get('content', '')
                
                # Skip if content is too long (optimization)
                if len(content) > 10000:
                    # For very long documents, use simpler chunking
                    num_chunks = (len(content) + chunk_size - 1) // chunk_size
                    text_chunks = [content[i*chunk_size:(i+1)*chunk_size] for i in range(num_chunks)]
                else:
                    # Create chunks with overlap
                    text_chunks = self.chunk_text(content, chunk_size, chunk_overlap)
                
                # Create chunk documents
                for i, chunk_text in enumerate(text_chunks):
                    chunk_doc = {
                        'id': f"{doc.get('id', 'doc')}_{i}",
                        'chunk_id': chunk_id,
                        'content': chunk_text,
                        'metadata': {
                            **doc.get('metadata', {}),
                            'parent_id': doc.get('id', ''),
                            'chunk_index': i,
                            'total_chunks': len(text_chunks),
                            'original_question': doc.get('question', '')
                        }
                    }
                    
                    all_chunks.append(chunk_doc)
                    chunk_id += 1
        
        if verbose:
            print(f"✓ Created {len(all_chunks)} chunks from {len(documents)} documents")
            avg_chunks = len(all_chunks) / len(documents) if documents else 0
            print(f"  Average {avg_chunks:.1f} chunks per document")
        
        return all_chunks
    
    def get_preprocessing_stats(self, original_docs: List[Dict[str, Any]], 
                               processed_docs: List[Dict[str, Any]]) -> Dict[str, Any]:
        """
        Get statistics about preprocessing
        
        Args:
            original_docs: Original documents
            processed_docs: Processed documents
            
        Returns:
            Dictionary with statistics
        """
        stats = {
            'original_count': len(original_docs),
            'processed_count': len(processed_docs),
            'removed_count': len(original_docs) - len(processed_docs),
            'removal_rate': (len(original_docs) - len(processed_docs)) / len(original_docs) * 100 if original_docs else 0
        }
        
        if processed_docs:
            lengths = [len(doc['content']) for doc in processed_docs]
            stats['avg_length'] = sum(lengths) / len(lengths)
            stats['min_length'] = min(lengths)
            stats['max_length'] = max(lengths)
        
        return stats


def main():
    """Main function to demonstrate usage"""
    import json
    import os
    
    print("=" * 60)
    print("MediGuide - Text Preprocessing")
    print("=" * 60)
    
    # Load processed documents
    doc_path = "data/processed/documents.json"
    
    if not os.path.exists(doc_path):
        print(f"✗ Documents not found at {doc_path}")
        print("  Please run ingestion.py first")
        return
    
    with open(doc_path, 'r', encoding='utf-8') as f:
        documents = json.load(f)
    
    print(f"Loaded {len(documents)} documents")
    
    # Initialize preprocessor
    preprocessor = TextPreprocessor(lowercase=False, remove_urls=True)
    
    # Process documents
    processed_docs = preprocessor.process_documents(documents)
    
    # Remove duplicates
    processed_docs = preprocessor.remove_duplicates(processed_docs)
    
    # Filter by length
    processed_docs = preprocessor.filter_by_length(processed_docs, min_length=50, max_length=5000)
    
    # Get statistics
    stats = preprocessor.get_preprocessing_stats(documents, processed_docs)
    
    print("\n--- Preprocessing Statistics ---")
    for key, value in stats.items():
        if isinstance(value, float):
            print(f"{key}: {value:.2f}")
        else:
            print(f"{key}: {value}")
    
    # Save preprocessed documents
    output_path = "data/processed/documents_cleaned.json"
    with open(output_path, 'w', encoding='utf-8') as f:
        json.dump(processed_docs, f, indent=2, ensure_ascii=False)
    
    print(f"\n✓ Saved preprocessed documents to {output_path}")
    
    # Create chunks
    chunks = preprocessor.create_chunks(processed_docs, chunk_size=500, chunk_overlap=50)
    
    # Save chunks
    chunks_path = "data/processed/chunks.json"
    with open(chunks_path, 'w', encoding='utf-8') as f:
        json.dump(chunks, f, indent=2, ensure_ascii=False)
    
    print(f"✓ Saved {len(chunks)} chunks to {chunks_path}")
    
    # Display sample chunks
    print("\n--- Sample Chunks ---")
    for i, chunk in enumerate(chunks[:3]):
        print(f"\nChunk {i+1}:")
        print(f"ID: {chunk['id']}")
        print(f"Content: {chunk['content'][:200]}...")
        print(f"Metadata: {chunk['metadata']}")
    
    print("\n✓ Preprocessing completed successfully!")


if __name__ == "__main__":
    main()
