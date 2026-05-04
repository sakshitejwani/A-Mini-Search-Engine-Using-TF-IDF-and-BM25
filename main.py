"""
Main Evaluation Script
=====================

This is the main script to run the complete evaluation pipeline.

It:
1. Loads the 20 Newsgroups dataset
2. Preprocesses documents
3. Builds TF-IDF and BM25 search engines
4. Evaluates both on sample queries
5. Generates evaluation report
6. Saves results to CSV

Usage:
    python main.py

Expected output:
- Console: Detailed evaluation report with metrics
- File: results/evaluation_results.csv (evaluation metrics)
"""

import sys
import os

# Add src directory to path
sys.path.insert(0, os.path.join(os.path.dirname(__file__), 'src'))

from data_loader import load_newsgroups_data, get_sample_statistics
from preprocess import TextPreprocessor, get_preprocessing_example
from tfidf_search import TFIDFSearch
from bm25_search import BM25Search
from evaluate import (
    EvaluationRunner,
    SAMPLE_QUERIES,
    print_evaluation_report,
    save_evaluation_results
)


def main():
    """
    Run the complete evaluation pipeline.
    """
    
    print("\n" + "=" * 70)
    print("MINI SEARCH ENGINE - COMPLETE EVALUATION")
    print("=" * 70 + "\n")
    
    # ========================================================================
    # STEP 1: Load Dataset
    # ========================================================================
    print("STEP 1: Loading Dataset")
    print("-" * 70)
    df = load_newsgroups_data()
    get_sample_statistics(df)
    
    # ========================================================================
    # STEP 2: Preprocessing
    # ========================================================================
    print("\nSTEP 2: Text Preprocessing")
    print("-" * 70)
    get_preprocessing_example()
    
    print("Preprocessing all documents...")
    preprocessor = TextPreprocessor(use_stemming=False)
    preprocessed_docs = preprocessor.preprocess_batch(df['text'].tolist())
    
    print(f"✓ Preprocessed {len(preprocessed_docs)} documents")
    print(f"✓ Sample preprocessed document (first 20 tokens):")
    print(f"  {preprocessed_docs[0][:20]}\n")
    
    # ========================================================================
    # STEP 3: Build Search Engines
    # ========================================================================
    print("\nSTEP 3: Building Search Engines")
    print("-" * 70)
    
    tfidf_search = TFIDFSearch(preprocessed_docs)
    tfidf_search.get_vocabulary_stats()
    
    bm25_search = BM25Search(preprocessed_docs)
    bm25_search.get_corpus_stats()
    
    # ========================================================================
    # STEP 4: Demonstrate Search
    # ========================================================================
    print("\nSTEP 4: Demo Search")
    print("-" * 70)
    
    demo_query = "space exploration missions"
    print(f"\nDemo Query: '{demo_query}'")
    
    demo_query_tokens = preprocessor.preprocess(demo_query)
    print(f"Processed tokens: {demo_query_tokens}\n")
    
    print("Top 3 results from TF-IDF:")
    tfidf_demo = tfidf_search.search(demo_query_tokens, top_k=3)
    for i, result in enumerate(tfidf_demo, 1):
        text_snippet = df.iloc[result['doc_index']]['text'][:100]
        category = df.iloc[result['doc_index']]['category']
        print(f"  {i}. Score: {result['score']:.4f} | Category: {category}")
        print(f"     Text: {text_snippet}...\n")
    
    print("Top 3 results from BM25:")
    bm25_demo = bm25_search.search(demo_query_tokens, top_k=3)
    for i, result in enumerate(bm25_demo, 1):
        text_snippet = df.iloc[result['doc_index']]['text'][:100]
        category = df.iloc[result['doc_index']]['category']
        print(f"  {i}. Score: {result['score']:.4f} | Category: {category}")
        print(f"     Text: {text_snippet}...\n")
    
    # ========================================================================
    # STEP 5: Setup Evaluation with Relevance Judgments
    # ========================================================================
    print("\nSTEP 5: Setting Up Evaluation")
    print("-" * 70)
    
    # Create manual relevance judgments
    # These are sample judgments - in a real system, annotators would do this
    judgments = {
        # Space queries - look for sci.space category documents
        "space exploration missions": [i for i, cat in enumerate(df['category']) if 'space' in cat][:10],
        "planets and solar system": [i for i, cat in enumerate(df['category']) if 'space' in cat][:10],
        "NASA space shuttle": [i for i, cat in enumerate(df['category']) if 'space' in cat][:8],
        "astronomy stars galaxies": [i for i, cat in enumerate(df['category']) if 'space' in cat][:8],
        
        # Graphics queries - look for comp.graphics category
        "computer graphics rendering": [i for i, cat in enumerate(df['category']) if 'graphics' in cat][:10],
        "3D graphics programming": [i for i, cat in enumerate(df['category']) if 'graphics' in cat][:10],
        "image processing algorithms": [i for i, cat in enumerate(df['category']) if 'graphics' in cat][:8],
        
        # Baseball queries - look for rec.sport.baseball
        "baseball games teams players": [i for i, cat in enumerate(df['category']) if 'baseball' in cat][:10],
        "sports league statistics": [i for i, cat in enumerate(df['category']) if 'baseball' in cat][:8],
        
        # Politics queries - look for talk.politics.misc
        "government politics policy": [i for i, cat in enumerate(df['category']) if 'politics' in cat][:10],
        "elections voting political": [i for i, cat in enumerate(df['category']) if 'politics' in cat][:8],
        "political candidates government": [i for i, cat in enumerate(df['category']) if 'politics' in cat][:8]
    }
    
    print(f"✓ Created relevance judgments for {len(judgments)} queries")
    print(f"✓ Average relevant documents per query: {sum(len(v) for v in judgments.values()) / len(judgments):.1f}")
    
    # ========================================================================
    # STEP 6: Run Evaluation
    # ========================================================================
    print("\nSTEP 6: Running Evaluation")
    print("-" * 70)
    
    evaluator = EvaluationRunner(
        tfidf_search,
        bm25_search,
        preprocessor.preprocess,
        df['text'].tolist(),
        df['category'].tolist()
    )
    
    queries_to_evaluate = list(judgments.keys())
    print(f"Evaluating {len(queries_to_evaluate)} queries...")
    
    results_df = evaluator.evaluate_all_queries(queries_to_evaluate, judgments, k=5)
    
    # ========================================================================
    # STEP 7: Print Report
    # ========================================================================
    print_evaluation_report(results_df, k=5)
    
    # ========================================================================
    # STEP 8: Save Results
    # ========================================================================
    print("\nSTEP 8: Saving Results")
    print("-" * 70)
    
    # Create results directory if it doesn't exist
    os.makedirs('results', exist_ok=True)
    
    # Save evaluation results
    results_file = 'results/evaluation_results.csv'
    save_evaluation_results(results_df, results_file)
    
    # Print detailed results
    print("\nDetailed Results Table:")
    print(results_df.to_string(index=False))
    
    # ========================================================================
    # SUMMARY
    # ========================================================================
    print("\n" + "=" * 70)
    print("EVALUATION COMPLETE")
    print("=" * 70)
    print(f"\n✓ Loaded and preprocessed {len(df)} documents")
    print(f"✓ Built TF-IDF and BM25 search engines")
    print(f"✓ Evaluated on {len(results_df)} queries")
    print(f"✓ Saved results to {results_file}")
    print("\nNext steps:")
    print("1. Review the evaluation results CSV file")
    print("2. Run the Streamlit app: streamlit run src/app.py")
    print("3. Try interactive search queries")
    print("\n" + "=" * 70 + "\n")


if __name__ == "__main__":
    main()
