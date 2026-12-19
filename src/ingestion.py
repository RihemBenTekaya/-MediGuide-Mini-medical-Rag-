"""
Data Ingestion Module for MediGuide
Loads and processes the MedQuAD dataset from Hugging Face
"""

import os
import json
import pandas as pd
from datasets import load_dataset
from typing import List, Dict, Any
from tqdm import tqdm


class MedQuADLoader:
    """Load and process MedQuAD dataset"""
    
    def __init__(self, data_dir: str = "data"):
        """
        Initialize the MedQuAD loader
        
        Args:
            data_dir: Directory to store raw and processed data
        """
        self.data_dir = data_dir
        self.raw_dir = os.path.join(data_dir, "raw")
        self.processed_dir = os.path.join(data_dir, "processed")
        
        # Create directories if they don't exist
        os.makedirs(self.raw_dir, exist_ok=True)
        os.makedirs(self.processed_dir, exist_ok=True)
    
    def load_from_huggingface(self, dataset_name: str = "keivalya/MedQuad-MedicalQnADataset") -> pd.DataFrame:
        """
        Load MedQuAD dataset from Hugging Face
        
        Args:
            dataset_name: Name of the dataset on Hugging Face
            
        Returns:
            DataFrame with questions, answers, and metadata
        """
        print(f"Loading dataset from Hugging Face: {dataset_name}")
        
        try:
            dataset = load_dataset(dataset_name, split="train")
            df = pd.DataFrame(dataset)
            
            print(f"✓ Loaded {len(df)} examples from Hugging Face")
            print(f"Columns: {list(df.columns)}")
            
            # Save raw data
            raw_path = os.path.join(self.raw_dir, "medquad_raw.json")
            df.to_json(raw_path, orient="records", indent=2)
            print(f"✓ Saved raw data to {raw_path}")
            
            return df
            
        except Exception as e:
            print(f"✗ Error loading from Hugging Face: {e}")
            raise
    
    def process_documents(self, df: pd.DataFrame) -> List[Dict[str, Any]]:
        """
        Process raw dataset into documents suitable for RAG
        
        Args:
            df: Raw dataframe from MedQuAD
            
        Returns:
            List of document dictionaries with content and metadata
        """
        print("\nProcessing documents for RAG pipeline...")
        
        documents = []
        
        for idx, row in tqdm(df.iterrows(), total=len(df), desc="Processing"):
            # Extract fields (adjust based on actual column names)
            question = row.get('Question', row.get('question', ''))
            answer = row.get('Answer', row.get('answer', ''))
            qtype = row.get('qtype', 'general')
            
            # Skip if answer is empty or too short
            if not answer or len(str(answer).strip()) < 10:
                continue
            
            # Create document structure
            doc = {
                "id": f"medquad_{idx}",
                "content": str(answer).strip(),
                "question": str(question).strip(),
                "metadata": {
                    "source": "MedQuAD",
                    "source_url": "https://github.com/abachaa/MedQuAD",
                    "question_type": str(qtype),
                    "language": "en",
                    "doc_id": idx
                }
            }
            
            documents.append(doc)
        
        print(f"✓ Processed {len(documents)} valid documents")
        
        # Save processed documents
        processed_path = os.path.join(self.processed_dir, "documents.json")
        with open(processed_path, 'w', encoding='utf-8') as f:
            json.dump(documents, f, indent=2, ensure_ascii=False)
        
        print(f"✓ Saved processed documents to {processed_path}")
        
        return documents
    
    def create_evaluation_set(self, df: pd.DataFrame, test_size: int = 100) -> pd.DataFrame:
        """
        Create evaluation set with questions and reference answers
        
        Args:
            df: Raw dataframe
            test_size: Number of examples for evaluation
            
        Returns:
            DataFrame with evaluation examples
        """
        print(f"\nCreating evaluation set ({test_size} examples)...")
        
        # Handle both 'answer' and 'Answer' column names
        answer_col = 'Answer' if 'Answer' in df.columns else 'answer'
        
        # Sample questions that have answers
        df_valid = df[df[answer_col].notna() & (df[answer_col].str.len() > 10)].copy()
        
        if len(df_valid) < test_size:
            test_size = len(df_valid)
        
        eval_df = df_valid.sample(n=test_size, random_state=42)
        
        # Save evaluation set
        eval_path = os.path.join(self.processed_dir, "evaluation_set.json")
        eval_df.to_json(eval_path, orient="records", indent=2)
        
        print(f"✓ Created evaluation set: {len(eval_df)} examples")
        print(f"✓ Saved to {eval_path}")
        
        return eval_df
    
    def load_documents(self) -> List[Dict[str, Any]]:
        """
        Load processed documents from disk
        
        Returns:
            List of document dictionaries
        """
        processed_path = os.path.join(self.processed_dir, "documents.json")
        
        if not os.path.exists(processed_path):
            raise FileNotFoundError(
                f"Processed documents not found at {processed_path}. "
                "Run load_from_huggingface() and process_documents() first."
            )
        
        with open(processed_path, 'r', encoding='utf-8') as f:
            documents = json.load(f)
        
        print(f"Loaded {len(documents)} documents from {processed_path}")
        return documents
    
    def get_statistics(self, documents: List[Dict[str, Any]]) -> Dict[str, Any]:
        """
        Get statistics about the document collection
        
        Args:
            documents: List of document dictionaries
            
        Returns:
            Dictionary with statistics
        """
        if not documents:
            return {}
        
        total_docs = len(documents)
        
        # Calculate content lengths
        content_lengths = [len(doc['content']) for doc in documents]
        avg_length = sum(content_lengths) / len(content_lengths)
        
        # Count question types
        qtypes = [doc['metadata']['question_type'] for doc in documents]
        qtype_counts = pd.Series(qtypes).value_counts().to_dict()
        
        stats = {
            "total_documents": total_docs,
            "avg_content_length": round(avg_length, 2),
            "min_content_length": min(content_lengths),
            "max_content_length": max(content_lengths),
            "question_types": qtype_counts
        }
        
        return stats


def main():
    """Main function to demonstrate usage"""
    
    print("=" * 60)
    print("MediGuide - Data Ingestion")
    print("=" * 60)
    
    # Initialize loader
    loader = MedQuADLoader()
    
    # Load dataset from Hugging Face
    df = loader.load_from_huggingface()
    
    # Display sample
    print("\n--- Sample Data ---")
    print(df.head(2))
    
    # Process documents
    documents = loader.process_documents(df)
    
    # Create evaluation set
    eval_df = loader.create_evaluation_set(df, test_size=100)
    
    # Get statistics
    stats = loader.get_statistics(documents)
    
    print("\n--- Dataset Statistics ---")
    for key, value in stats.items():
        if key != "question_types":
            print(f"{key}: {value}")
    
    print("\n--- Question Types Distribution ---")
    for qtype, count in list(stats.get("question_types", {}).items())[:10]:
        print(f"{qtype}: {count}")
    
    print("\n✓ Data ingestion completed successfully!")


if __name__ == "__main__":
    main()
