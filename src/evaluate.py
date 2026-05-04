import pandas as pd
import numpy as np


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

    def __init__(self):

        self.judgments = {}  # {query: [doc_ids]}
    
    def add_judgment(self, query, relevant_doc_ids):

        self.judgments[query] = relevant_doc_ids
    
    def get_relevant_docs(self, query):
 
        return self.judgments.get(query, [])


class EvaluationMetrics:

    @staticmethod
    def precision_at_k(results_doc_ids, relevant_doc_ids, k=5):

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

        top_k_results = results_doc_ids[:k]
        relevant_count = sum(1 for doc_id in top_k_results 
                            if doc_id in relevant_doc_ids)
        
        total_relevant = len(relevant_doc_ids)
        recall = relevant_count / total_relevant if total_relevant > 0 else 0
        
        return recall
    
    @staticmethod
    def f1_score(precision, recall):

        if precision + recall == 0:
            return 0
        return 2 * (precision * recall) / (precision + recall)


class EvaluationRunner:

    def __init__(self, tfidf_search, bm25_search, preprocess_fn, 
                 original_texts, original_categories):

        self.tfidf_search = tfidf_search
        self.bm25_search = bm25_search
        self.preprocess_fn = preprocess_fn
        self.original_texts = original_texts
        self.original_categories = original_categories
    
    def evaluate_query(self, query, relevant_doc_ids, k=5):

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
