"""
Fast Preprocessing Module for MediGuide (Memory-Optimized)
Processes a subset of data for testing
"""

from preprocessing import TextPreprocessor
import json
import os

def main():
    """Main function with memory optimization"""
    
    print("=" * 60)
    print("MediGuide - Fast Text Preprocessing (Subset)")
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
    
    # USE SUBSET FOR FASTER PROCESSING
    subset_size = 5000  # Process first 5000 documents
    documents = documents[:subset_size]
    print(f"Using subset: {len(documents)} documents for faster processing")
    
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
    
    # Create chunks with batch processing
    print("\n⚡ Using FAST chunking (larger chunks, less memory)...")
    chunks = preprocessor.create_chunks(
        processed_docs, 
        chunk_size=800,  # Larger chunks = fewer chunks = less memory
        chunk_overlap=100,
        batch_size=500  # Process in smaller batches
    )
    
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
    
    print("\n✓ Fast preprocessing completed successfully!")
    print(f"\n📊 Summary:")
    print(f"  - Processed {len(processed_docs)} documents")
    print(f"  - Created {len(chunks)} chunks")
    print(f"  - Chunk size: 800 characters")
    print(f"  - Ready for embeddings!")


if __name__ == "__main__":
    main()
