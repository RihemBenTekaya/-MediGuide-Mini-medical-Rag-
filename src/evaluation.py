"""
Evaluation Module for MediGuide
Evaluates retrieval quality and answer generation performance
"""

import json
import numpy as np
from typing import List, Dict, Any, Tuple
from sklearn.metrics.pairwise import cosine_similarity
from collections import defaultdict


class RAGEvaluator:
    """Evaluate RAG system performance"""
    
    def __init__(self):
        """Initialize evaluator"""
        self.results = defaultdict(list)
    
    # ===== Retrieval Metrics =====
    
    def calculate_recall_at_k(self, 
                             retrieved_ids: List[str], 
                             relevant_ids: List[str], 
                             k: int = 5) -> float:
        """
        Calculate Recall@K
        
        Args:
            retrieved_ids: List of retrieved document IDs
            relevant_ids: List of relevant document IDs
            k: Cutoff rank
            
        Returns:
            Recall@K score
        """
        if not relevant_ids:
            return 0.0
        
        retrieved_at_k = set(retrieved_ids[:k])
        relevant_set = set(relevant_ids)
        
        hits = len(retrieved_at_k & relevant_set)
        recall = hits / len(relevant_set)
        
        return recall
    
    def calculate_precision_at_k(self,
                                retrieved_ids: List[str],
                                relevant_ids: List[str],
                                k: int = 5) -> float:
        """
        Calculate Precision@K
        
        Args:
            retrieved_ids: List of retrieved document IDs
            relevant_ids: List of relevant document IDs
            k: Cutoff rank
            
        Returns:
            Precision@K score
        """
        if not retrieved_ids[:k]:
            return 0.0
        
        retrieved_at_k = set(retrieved_ids[:k])
        relevant_set = set(relevant_ids)
        
        hits = len(retrieved_at_k & relevant_set)
        precision = hits / k
        
        return precision
    
    def calculate_mrr(self,
                     retrieved_ids: List[str],
                     relevant_ids: List[str]) -> float:
        """
        Calculate Mean Reciprocal Rank (MRR)
        
        Args:
            retrieved_ids: List of retrieved document IDs
            relevant_ids: List of relevant document IDs
            
        Returns:
            MRR score
        """
        relevant_set = set(relevant_ids)
        
        for rank, doc_id in enumerate(retrieved_ids, start=1):
            if doc_id in relevant_set:
                return 1.0 / rank
        
        return 0.0
    
    def calculate_ndcg_at_k(self,
                           retrieved_ids: List[str],
                           relevant_ids: List[str],
                           k: int = 5) -> float:
        """
        Calculate Normalized Discounted Cumulative Gain (NDCG@K)
        
        Args:
            retrieved_ids: List of retrieved document IDs
            relevant_ids: List of relevant document IDs
            k: Cutoff rank
            
        Returns:
            NDCG@K score
        """
        def dcg_at_k(relevances, k):
            relevances = np.array(relevances)[:k]
            if relevances.size == 0:
                return 0.0
            discounts = np.log2(np.arange(2, relevances.size + 2))
            return np.sum(relevances / discounts)
        
        relevant_set = set(relevant_ids)
        
        # Create relevance list (1 if relevant, 0 if not)
        relevances = [1 if doc_id in relevant_set else 0 for doc_id in retrieved_ids[:k]]
        
        # Calculate DCG
        dcg = dcg_at_k(relevances, k)
        
        # Calculate IDCG (ideal DCG)
        ideal_relevances = [1] * min(len(relevant_ids), k)
        idcg = dcg_at_k(ideal_relevances, k)
        
        if idcg == 0:
            return 0.0
        
        return dcg / idcg
    
    def evaluate_retrieval(self,
                          retrieved_docs: List[Dict[str, Any]],
                          relevant_ids: List[str],
                          k_values: List[int] = [1, 3, 5, 10]) -> Dict[str, Any]:
        """
        Evaluate retrieval performance with multiple metrics
        
        Args:
            retrieved_docs: List of retrieved document dictionaries
            relevant_ids: List of relevant document IDs
            k_values: List of K values to evaluate
            
        Returns:
            Dictionary with evaluation metrics
        """
        retrieved_ids = [doc['id'] for doc in retrieved_docs]
        
        metrics = {}
        
        for k in k_values:
            metrics[f'recall@{k}'] = self.calculate_recall_at_k(retrieved_ids, relevant_ids, k)
            metrics[f'precision@{k}'] = self.calculate_precision_at_k(retrieved_ids, relevant_ids, k)
            metrics[f'ndcg@{k}'] = self.calculate_ndcg_at_k(retrieved_ids, relevant_ids, k)
        
        metrics['mrr'] = self.calculate_mrr(retrieved_ids, relevant_ids)
        
        return metrics
    
    # ===== Answer Quality Metrics =====
    
    def calculate_answer_similarity(self,
                                   generated_answer: str,
                                   reference_answer: str,
                                   embedder) -> float:
        """
        Calculate semantic similarity between generated and reference answers
        
        Args:
            generated_answer: Generated answer text
            reference_answer: Reference answer text
            embedder: MultilingualEmbedder instance
            
        Returns:
            Cosine similarity score
        """
        if not generated_answer or not reference_answer:
            return 0.0
        
        # Encode both answers
        embeddings = embedder.encode_documents(
            [generated_answer, reference_answer],
            show_progress=False
        )
        
        # Calculate cosine similarity
        similarity = cosine_similarity([embeddings[0]], [embeddings[1]])[0][0]
        
        return float(similarity)
    
    def check_faithfulness(self,
                          answer: str,
                          context: str) -> Dict[str, Any]:
        """
        Simple faithfulness check (keyword-based)
        
        Args:
            answer: Generated answer
            context: Retrieved context
            
        Returns:
            Dictionary with faithfulness metrics
        """
        # Extract key medical terms from answer
        answer_words = set(answer.lower().split())
        context_words = set(context.lower().split())
        
        # Calculate overlap
        common_words = answer_words & context_words
        
        if not answer_words:
            return {'faithfulness_score': 0.0, 'coverage': 0.0}
        
        coverage = len(common_words) / len(answer_words)
        
        # Check for hallucination indicators
        hallucination_phrases = [
            'i don\'t have information',
            'based on my knowledge',
            'i cannot find',
            'according to external sources',
            'je n\'ai pas d\'information',
            'selon mes connaissances'
        ]
        
        has_hallucination_indicator = any(
            phrase in answer.lower() for phrase in hallucination_phrases
        )
        
        return {
            'faithfulness_score': coverage,
            'coverage': coverage,
            'has_refusal': has_hallucination_indicator
        }
    
    def evaluate_answer_quality(self,
                               generated_answer: str,
                               reference_answer: str,
                               context: str,
                               embedder) -> Dict[str, Any]:
        """
        Evaluate answer quality with multiple metrics
        
        Args:
            generated_answer: Generated answer
            reference_answer: Reference answer (if available)
            context: Retrieved context
            embedder: MultilingualEmbedder instance
            
        Returns:
            Dictionary with quality metrics
        """
        metrics = {}
        
        # Answer similarity
        if reference_answer:
            metrics['answer_similarity'] = self.calculate_answer_similarity(
                generated_answer,
                reference_answer,
                embedder
            )
        
        # Faithfulness
        faithfulness = self.check_faithfulness(generated_answer, context)
        metrics.update(faithfulness)
        
        # Answer length
        metrics['answer_length'] = len(generated_answer)
        metrics['answer_words'] = len(generated_answer.split())
        
        return metrics
    
    # ===== Cross-Lingual Evaluation =====
    
    def evaluate_cross_lingual_retrieval(self,
                                        queries_en: List[str],
                                        queries_fr: List[str],
                                        retriever,
                                        top_k: int = 5) -> Dict[str, Any]:
        """
        Compare retrieval quality for English vs French queries
        
        Args:
            queries_en: English queries
            queries_fr: Corresponding French queries
            retriever: MedicalRetriever instance
            top_k: Number of documents to retrieve
            
        Returns:
            Dictionary with cross-lingual comparison
        """
        results = {
            'english': [],
            'french': [],
            'overlap': []
        }
        
        for query_en, query_fr in zip(queries_en, queries_fr):
            # Retrieve for English
            docs_en = retriever.retrieve(query_en, method='dense', top_k=top_k)
            ids_en = set([doc['id'] for doc in docs_en])
            
            # Retrieve for French
            docs_fr = retriever.retrieve(query_fr, method='dense', top_k=top_k)
            ids_fr = set([doc['id'] for doc in docs_fr])
            
            # Calculate overlap
            overlap = len(ids_en & ids_fr) / top_k
            
            results['english'].append(ids_en)
            results['french'].append(ids_fr)
            results['overlap'].append(overlap)
        
        avg_overlap = np.mean(results['overlap'])
        
        return {
            'average_overlap': avg_overlap,
            'overlap_scores': results['overlap'],
            'num_queries': len(queries_en)
        }
    
    # ===== Batch Evaluation =====
    
    def evaluate_batch(self,
                      test_cases: List[Dict[str, Any]],
                      retriever,
                      generator,
                      embedder,
                      method: str = 'hybrid',
                      top_k: int = 5) -> Dict[str, Any]:
        """
        Evaluate RAG system on a batch of test cases
        
        Args:
            test_cases: List of test case dictionaries
            retriever: MedicalRetriever instance
            generator: MedicalAnswerGenerator instance
            embedder: MultilingualEmbedder instance
            method: Retrieval method
            top_k: Number of documents to retrieve
            
        Returns:
            Aggregated evaluation results
        """
        all_metrics = {
            'retrieval': [],
            'answer_quality': [],
            'per_question': []
        }
        
        print(f"\nEvaluating {len(test_cases)} test cases...")
        
        for i, test_case in enumerate(test_cases):
            question = test_case.get('question', '')
            relevant_ids = test_case.get('relevant_ids', [])
            reference_answer = test_case.get('answer', '')
            
            # Retrieve documents
            retrieved_docs = retriever.retrieve(
                question,
                method=method,
                top_k=top_k
            )
            
            # Evaluate retrieval
            if relevant_ids:
                retrieval_metrics = self.evaluate_retrieval(
                    retrieved_docs,
                    relevant_ids,
                    k_values=[1, 3, 5]
                )
                all_metrics['retrieval'].append(retrieval_metrics)
            
            # Generate answer
            context, sources = retriever.format_retrieved_context(retrieved_docs)
            result = generator.generate_answer(
                question=question,
                context=context,
                sources=sources,
                language='auto'
            )
            
            # Evaluate answer quality
            if reference_answer:
                quality_metrics = self.evaluate_answer_quality(
                    result['answer'],
                    reference_answer,
                    context,
                    embedder
                )
                all_metrics['answer_quality'].append(quality_metrics)
            
            # Store per-question results
            all_metrics['per_question'].append({
                'question': question,
                'retrieval': retrieval_metrics if relevant_ids else None,
                'quality': quality_metrics if reference_answer else None,
                'answer': result['answer']
            })
            
            if (i + 1) % 10 == 0:
                print(f"  Processed {i + 1}/{len(test_cases)} cases")
        
        # Aggregate metrics
        aggregated = self._aggregate_metrics(all_metrics)
        
        return aggregated
    
    def _aggregate_metrics(self, all_metrics: Dict[str, List]) -> Dict[str, Any]:
        """
        Aggregate metrics from multiple evaluations
        
        Args:
            all_metrics: Dictionary with lists of metrics
            
        Returns:
            Aggregated metrics
        """
        aggregated = {}
        
        # Aggregate retrieval metrics
        if all_metrics['retrieval']:
            retrieval_agg = defaultdict(list)
            for metrics in all_metrics['retrieval']:
                for key, value in metrics.items():
                    retrieval_agg[key].append(value)
            
            aggregated['retrieval'] = {
                key: {
                    'mean': float(np.mean(values)),
                    'std': float(np.std(values)),
                    'min': float(np.min(values)),
                    'max': float(np.max(values))
                }
                for key, values in retrieval_agg.items()
            }
        
        # Aggregate answer quality metrics
        if all_metrics['answer_quality']:
            quality_agg = defaultdict(list)
            for metrics in all_metrics['answer_quality']:
                for key, value in metrics.items():
                    if isinstance(value, (int, float)):
                        quality_agg[key].append(value)
            
            aggregated['answer_quality'] = {
                key: {
                    'mean': float(np.mean(values)),
                    'std': float(np.std(values))
                }
                for key, values in quality_agg.items()
            }
        
        aggregated['num_cases'] = len(all_metrics['per_question'])
        
        return aggregated
    
    def save_results(self, results: Dict[str, Any], output_path: str):
        """
        Save evaluation results to JSON
        
        Args:
            results: Evaluation results dictionary
            output_path: Path to save results
        """
        with open(output_path, 'w', encoding='utf-8') as f:
            json.dump(results, f, indent=2, ensure_ascii=False)
        
        print(f"✓ Saved evaluation results to {output_path}")


def main():
    """Main function to demonstrate usage"""
    
    print("=" * 60)
    print("MediGuide - Evaluation System")
    print("=" * 60)
    
    # Initialize evaluator
    evaluator = RAGEvaluator()
    
    # Example test case
    print("\n--- Testing Retrieval Metrics ---")
    
    retrieved_ids = ['doc1', 'doc2', 'doc3', 'doc4', 'doc5']
    relevant_ids = ['doc2', 'doc5', 'doc7']
    
    metrics = evaluator.evaluate_retrieval(
        [{'id': id} for id in retrieved_ids],
        relevant_ids,
        k_values=[1, 3, 5]
    )
    
    print("Retrieval Metrics:")
    for key, value in metrics.items():
        print(f"  {key}: {value:.4f}")
    
    # Test answer quality
    print("\n--- Testing Answer Quality Metrics ---")
    
    generated_answer = "Anemia symptoms include fatigue, weakness, and pale skin."
    reference_answer = "Common symptoms of anemia are tiredness, weakness, and pallor."
    context = "Anemia causes fatigue, weakness, pale skin, and shortness of breath."
    
    # Note: Would need actual embedder instance for similarity
    print("Answer length:", len(generated_answer))
    print("Answer words:", len(generated_answer.split()))
    
    faithfulness = evaluator.check_faithfulness(generated_answer, context)
    print(f"Faithfulness score: {faithfulness['faithfulness_score']:.4f}")
    print(f"Coverage: {faithfulness['coverage']:.4f}")
    
    print("\n✓ Evaluation system testing completed!")


if __name__ == "__main__":
    main()
