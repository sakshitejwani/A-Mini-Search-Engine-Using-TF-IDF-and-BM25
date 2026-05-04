"""
Evaluation Module
=================

This module provides evaluation metrics and comparison functions
for search engine results.

Why Evaluation Matters:
-----------------------
We need metrics to measure how well our search engines work.
Without metrics, we just have opinions. With metrics, we have data.

Common IR Metrics:
------------------
1. Precision@k: What fraction of the top-k results are relevant?
   Formula: (# relevant results in top-k) / k
   Example: If top-5 results, 4 are relevant: Precision@5 = 4/5 = 0.8
   
2. Recall@k: What fraction of all relevant documents are in top-k?
   Formula: (# relevant results in top-k) / (total # relevant)
   Example: 4 relevant in top-5 out of 20 total relevant: Recall@5 = 4/20 = 0.2
   
3. Mean Average Precision (MAP): Average of precisions at each relevant result
   More sophisticated metric that considers ranking order

For this beginner project, we'll focus on Precision@5:
- Simple to understand
- Easy to compute
- Good for comparing methods

How Evaluation Works:
---------------------
1. Create a set of test queries
2. Manually mark which documents are relevant for each query
3. Run search with TF-IDF and BM25
4. For each query, check: how many top-5 results were relevant?
5. Calculate average Precision@5 across all queries
6. Compare TF-IDF vs BM25
"""

import pandas as pd
import numpy as np


# ============================================================================
# SAMPLE QUERIES AND RELEVANCE JUDGMENTS
# ============================================================================

# These are 12 sample queries for evaluation
# For each query, we'll manually decide which documents are relevant
# In a real evaluation, you would have annotators do this

SAMPLE_QUERIES = [
    # Space-related queries (for sci.space category)
    "space exploration missions",
    "planets and solar system",
    "NASA space shuttle",
    "astronomy stars galaxies",
    
    # Graphics-related queries (for comp.graphics category)
    "computer graphics rendering",
    "3D graphics programming",
    "image processing algorithms",
    
    # Baseball-related queries (for rec.sport.baseball category)
    "baseball games teams players",
    "sports league statistics",
    
    # Politics-related queries (for talk.politics.misc category)
    "government politics policy",
    "elections voting political"
]


class RelevanceJudgment:
    """
    Store and manage relevance judgments (ground truth).
    
    A relevance judgment says: for this query, these documents are relevant.
    
    In a real system, you would:
    1. Have annotators manually read documents and queries
    2. Mark each document as relevant or not relevant
    3. Build a dataset of judgments
    
    For this project, we simulate this process.
    """
    
    def __init__(self):
        """Initialize empty relevance judgments."""
        self.judgments = {}  # {query: [doc_ids]}
    
    def add_judgment(self, query, relevant_doc_ids):
        """
        Add a relevance judgment for a query.
        
        Parameters:
        -----------
        query : str
            The query text
        relevant_doc_ids : list
            List of document indices that are relevant to this query
        """
        self.judgments[query] = relevant_doc_ids
    
    def get_relevant_docs(self, query):
        """
        Get relevant documents for a query.
        
        Parameters:
        -----------
        query : str
            The query text
        
        Returns:
        --------
        list or None
            List of relevant document IDs, or None if query not found
        """
        return self.judgments.get(query, [])


class EvaluationMetrics:
    """
    Calculate evaluation metrics for search results.
    
    This class computes metrics like Precision@k and compares
    different search methods.
    """
    
    @staticmethod
    def precision_at_k(results_doc_ids, relevant_doc_ids, k=5):
        """
        Calculate Precision@k.
        
        Precision@k = (# relevant documents in top-k results) / k
        
        Example:
        --------
        Results: [5, 3, 8, 2, 10, ...]  (doc IDs)
        Relevant: [3, 8, 15]             (doc IDs that are relevant)
        k = 5
        
        Top-5 results: [5, 3, 8, 2, 10]
        Relevant in top-5: [3, 8]  (2 documents)
        Precision@5 = 2 / 5 = 0.4
        
        Parameters:
        -----------
        results_doc_ids : list
            Document IDs in rank order (best first)
        relevant_doc_ids : list or set
            Document IDs that are relevant
        k : int, default=5
            Number of top results to consider
        
        Returns:
        --------
        float
            Precision@k score between 0 and 1
        """
        # Get top-k results
        top_k_results = results_doc_ids[:k]
        
        # Count how many are relevant
        relevant_count = sum(1 for doc_id in top_k_results 
                            if doc_id in relevant_doc_ids)
        
        # Precision = relevant count / k
        precision = relevant_count / k if k > 0 else 0
        
        return precision
    
    @staticmethod
    def recall_at_k(results_doc_ids, relevant_doc_ids, k=5):
        """
        Calculate Recall@k.
        
        Recall@k = (# relevant in top-k) / (total # relevant)
        
        Parameters:
        -----------
        results_doc_ids : list
            Document IDs in rank order
        relevant_doc_ids : list or set
            All relevant document IDs
        k : int, default=5
            Number of top results to consider
        
        Returns:
        --------
        float
            Recall@k score between 0 and 1
        """
        top_k_results = results_doc_ids[:k]
        relevant_count = sum(1 for doc_id in top_k_results 
                            if doc_id in relevant_doc_ids)
        
        total_relevant = len(relevant_doc_ids)
        recall = relevant_count / total_relevant if total_relevant > 0 else 0
        
        return recall
    
    @staticmethod
    def f1_score(precision, recall):
        """
        Calculate F1 score (harmonic mean of precision and recall).
        
        F1 = 2 * (precision * recall) / (precision + recall)
        
        Balances precision and recall in one metric.
        Perfect score = 1.0, worst = 0.0
        
        Parameters:
        -----------
        precision : float
        recall : float
        
        Returns:
        --------
        float
            F1 score between 0 and 1
        """
        if precision + recall == 0:
            return 0
        return 2 * (precision * recall) / (precision + recall)


class EvaluationRunner:
    """
    Run evaluation on search results and generate comparison tables.
    
    This class:
    1. Runs queries on both TF-IDF and BM25
    2. Compares results with relevance judgments
    3. Calculates metrics
    4. Generates summary tables
    """
    
    def __init__(self, tfidf_search, bm25_search, preprocess_fn, 
                 original_texts, original_categories):
        """
        Initialize evaluation runner.
        
        Parameters:
        -----------
        tfidf_search : TFIDFSearch
            TF-IDF search engine
        bm25_search : BM25Search
            BM25 search engine
        preprocess_fn : function
            Function to preprocess query text
        original_texts : list
            Original document texts
        original_categories : list
            Document categories
        """
        self.tfidf_search = tfidf_search
        self.bm25_search = bm25_search
        self.preprocess_fn = preprocess_fn
        self.original_texts = original_texts
        self.original_categories = original_categories
    
    def evaluate_query(self, query, relevant_doc_ids, k=5):
        """
        Evaluate both search methods on a single query.
        
        Parameters:
        -----------
        query : str
            Query text
        relevant_doc_ids : list
            Document IDs relevant to this query
        k : int, default=5
            Number of top results to consider
        
        Returns:
        --------
        dict
            Evaluation results with metrics for both methods
        """
        # Preprocess query
        query_tokens = self.preprocess_fn(query)
        
        # Search with both methods
        tfidf_results = self.tfidf_search.search(query_tokens, top_k=k)
        bm25_results = self.bm25_search.search(query_tokens, top_k=k)
        
        # Extract document IDs from results
        tfidf_doc_ids = [r['doc_index'] for r in tfidf_results]
        bm25_doc_ids = [r['doc_index'] for r in bm25_results]
        
        # Calculate metrics
        tfidf_precision = EvaluationMetrics.precision_at_k(
            tfidf_doc_ids, relevant_doc_ids, k)
        bm25_precision = EvaluationMetrics.precision_at_k(
            bm25_doc_ids, relevant_doc_ids, k)
        
        tfidf_recall = EvaluationMetrics.recall_at_k(
            tfidf_doc_ids, relevant_doc_ids, k)
        bm25_recall = EvaluationMetrics.recall_at_k(
            bm25_doc_ids, relevant_doc_ids, k)
        
        tfidf_f1 = EvaluationMetrics.f1_score(tfidf_precision, tfidf_recall)
        bm25_f1 = EvaluationMetrics.f1_score(bm25_precision, bm25_recall)
        
        return {
            'query': query,
            'num_relevant': len(relevant_doc_ids),
            'tfidf_precision': tfidf_precision,
            'tfidf_recall': tfidf_recall,
            'tfidf_f1': tfidf_f1,
            'bm25_precision': bm25_precision,
            'bm25_recall': bm25_recall,
            'bm25_f1': bm25_f1
        }
    
    def evaluate_all_queries(self, queries, judgments, k=5):
        """
        Evaluate both methods on all queries.
        
        Parameters:
        -----------
        queries : list
            List of query strings
        judgments : dict
            {query: [relevant_doc_ids]}
        k : int, default=5
            Number of top results
        
        Returns:
        --------
        pd.DataFrame
            Evaluation results for all queries
        """
        results = []
        
        for query in queries:
            relevant_docs = judgments.get(query, [])
            if len(relevant_docs) == 0:
                print(f"Warning: No relevance judgments for query: '{query}'")
                continue
            
            result = self.evaluate_query(query, relevant_docs, k)
            results.append(result)
        
        return pd.DataFrame(results)


def print_evaluation_report(results_df, k=5):
    """
    Print a formatted evaluation report.
    
    Parameters:
    -----------
    results_df : pd.DataFrame
        Results from evaluation
    k : int
        Number of top results used (for display)
    """
    print("\n" + "=" * 100)
    print(f"EVALUATION REPORT (Precision@{k}, Recall@{k}, F1@{k})")
    print("=" * 100)
    
    # Display per-query results
    print("\nPer-Query Results:")
    print("-" * 100)
    
    for idx, row in results_df.iterrows():
        print(f"\nQuery {idx+1}: '{row['query']}'")
        print(f"  Relevant documents: {int(row['num_relevant'])}")
        print(f"  TF-IDF  - Precision: {row['tfidf_precision']:.3f}, Recall: {row['tfidf_recall']:.3f}, F1: {row['tfidf_f1']:.3f}")
        print(f"  BM25    - Precision: {row['bm25_precision']:.3f}, Recall: {row['bm25_recall']:.3f}, F1: {row['bm25_f1']:.3f}")
        print(f"  Winner: {'TF-IDF' if row['tfidf_f1'] > row['bm25_f1'] else 'BM25' if row['bm25_f1'] > row['tfidf_f1'] else 'TIE'}")
    
    # Overall statistics
    print("\n" + "-" * 100)
    print("Overall Statistics:")
    print("-" * 100)
    
    tfidf_avg_precision = results_df['tfidf_precision'].mean()
    bm25_avg_precision = results_df['bm25_precision'].mean()
    tfidf_avg_recall = results_df['tfidf_recall'].mean()
    bm25_avg_recall = results_df['bm25_recall'].mean()
    tfidf_avg_f1 = results_df['tfidf_f1'].mean()
    bm25_avg_f1 = results_df['bm25_f1'].mean()
    
    print(f"\nAverage Precision@{k}:")
    print(f"  TF-IDF: {tfidf_avg_precision:.4f}")
    print(f"  BM25:   {bm25_avg_precision:.4f}")
    print(f"  Difference: {abs(tfidf_avg_precision - bm25_avg_precision):.4f} {'(BM25 better)' if bm25_avg_precision > tfidf_avg_precision else '(TF-IDF better)'}")
    
    print(f"\nAverage Recall@{k}:")
    print(f"  TF-IDF: {tfidf_avg_recall:.4f}")
    print(f"  BM25:   {bm25_avg_recall:.4f}")
    
    print(f"\nAverage F1@{k}:")
    print(f"  TF-IDF: {tfidf_avg_f1:.4f}")
    print(f"  BM25:   {bm25_avg_f1:.4f}")
    print(f"  Winner: {'BM25' if bm25_avg_f1 > tfidf_avg_f1 else 'TF-IDF'}")
    
    print("\n" + "=" * 100 + "\n")


def save_evaluation_results(results_df, filename):
    """
    Save evaluation results to CSV file.
    
    Parameters:
    -----------
    results_df : pd.DataFrame
        Evaluation results
    filename : str
        Path to save CSV file
    """
    results_df.to_csv(filename, index=False)
    print(f"Evaluation results saved to: {filename}")


if __name__ == "__main__":
    # Example: Show how evaluation works
    print("=" * 70)
    print("EVALUATION EXAMPLE")
    print("=" * 70)
    
    # Example results
    print("\nExample 1: Precision@5")
    print("-" * 70)
    results = [1, 5, 3, 10, 12]  # Top 5 document IDs
    relevant = {1, 3, 5, 20}      # Relevant document IDs
    precision = EvaluationMetrics.precision_at_k(results, relevant, k=5)
    print(f"Top-5 results: {results}")
    print(f"Relevant docs: {relevant}")
    print(f"Relevant in top-5: {set(results) & relevant}")
    print(f"Precision@5 = {len(set(results) & relevant)} / 5 = {precision:.3f}")
    
    print("\nExample 2: Recall@5")
    print("-" * 70)
    recall = EvaluationMetrics.recall_at_k(results, relevant, k=5)
    print(f"Relevant in top-5: {len(set(results) & relevant)}")
    print(f"Total relevant: {len(relevant)}")
    print(f"Recall@5 = {len(set(results) & relevant)} / {len(relevant)} = {recall:.3f}")
