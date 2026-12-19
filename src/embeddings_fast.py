"""
Fast Embeddings Module for MediGuide (Optimized for CPU)
Processes fewer chunks for faster testing
"""

from embeddings import MultilingualEmbedder
import json
import numpy as np
import os

def main():
    """Main function with speed optimization"""
    
    print("=" * 60)
    print("MediGuide - Fast Multilingual Embeddings")
    print("=" * 60)
    
    # Load chunks
    chunks_path = "data/processed/chunks.json"
    
    if not os.path.exists(chunks_path):
        print(f"✗ Chunks not found at {chunks_path}")
        print("  Please run preprocessing_fast.py first")
        return
    
    with open(chunks_path, 'r', encoding='utf-8') as f:
        chunks = json.load(f)
    
    print(f"Loaded {len(chunks)} chunks")
    
    # USE SUBSET FOR FASTER TESTING
    subset_size = 3000  # Use only first 3000 chunks (instead of 9866)
    chunks = chunks[:subset_size]
    print(f"⚡ Using subset: {len(chunks)} chunks for faster processing")
    
    # Initialize embedder
    model_name = "intfloat/multilingual-e5-small"
    print(f"Initializing embedder: {model_name}")
    
    embedder = MultilingualEmbedder(model_name=model_name)
    print(f"Embedding dimension: {embedder.embedding_dim}")
    
    # Encode documents with smaller batch size for CPU
    print(f"\n⚡ Encoding {len(chunks)} chunks with batch_size=16...")
    embeddings = embedder.encode_documents(
        chunks, 
        batch_size=16,  # Smaller batch = slower but more reliable on CPU
        show_progress=True
    )
    
    print(f"✓ Generated {len(embeddings)} embeddings")
    print(f"  Shape: {embeddings.shape}")
    print(f"  Dtype: {embeddings.dtype}")
    
    # Save embeddings
    output_path = "data/processed/embeddings.npy"
    np.save(output_path, embeddings)
    print(f"✓ Saved embeddings to {output_path}")
    
    # Save metadata mapping
    metadata = {
        'model_name': model_name,
        'embedding_dim': embedder.embedding_dim,
        'num_embeddings': len(embeddings),
        'chunk_ids': [chunk['id'] for chunk in chunks]
    }
    
    metadata_path = "data/processed/embeddings_metadata.json"
    with open(metadata_path, 'w', encoding='utf-8') as f:
        json.dump(metadata, f, indent=2)
    
    print(f"✓ Saved metadata to {metadata_path}")
    
    # Display sample embeddings
    print("\n--- Sample Embeddings ---")
    for i in range(min(3, len(embeddings))):
        print(f"\nChunk {i+1} ({chunks[i]['id']}):")
        print(f"  Content: {chunks[i]['content'][:100]}...")
        print(f"  Embedding: [{embeddings[i][:5]}...] (showing first 5 dims)")
        print(f"  Norm: {np.linalg.norm(embeddings[i]):.4f}")
    
    print("\n✓ Fast embeddings generation completed successfully!")
    print(f"\n📊 Summary:")
    print(f"  - Processed {len(chunks)} chunks")
    print(f"  - Generated {len(embeddings)} embeddings")
    print(f"  - Dimension: {embedder.embedding_dim}")
    print(f"  - Ready for vector store!")


if __name__ == "__main__":
    main()
