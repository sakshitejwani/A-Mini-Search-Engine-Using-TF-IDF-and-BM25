"""
BM25 Search Module
==================

This module implements search using BM25 (Best Matching 25).

What is BM25?
-------------
BM25 is a probabilistic relevance framework used for ranking documents.
It's one of the most popular retrieval models in industry (used by major search engines).

BM25 vs TF-IDF:
- TF-IDF: Simpler, based on vector cosine similarity
- BM25: More sophisticated, includes document length normalization and parameter tuning

Key Features of BM25:
1. **Document Length Normalization**
   - Long documents naturally have higher TF values
   - BM25 normalizes for document length so that length doesn't bias results
   - A 1000-word document matching your query shouldn't rank higher than a 100-word
     document with the same term frequency, just because it's longer

2. **Parameter Tuning**
   - k1: Controls how much term frequency affects the score (usually 1.5)
     Higher k1 = more weight to term frequency
   - b: Controls document length normalization (usually 0.75)
     Higher b = more normalization for length
   
3. **Saturation Effect**
   - TF increases linearly with term frequency
   - BM25 has a "saturation" effect - after a certain point, more frequency
     doesn't help much
   - Example: A word appearing 10 vs 11 times matters less than 1 vs 2 times

BM25 Formula (simplified):
Score = IDF(term) * (TF * (k1 + 1)) / (TF + k1 * (1 - b + b * (doc_len / avg_doc_len)))

Where:
- IDF = log((N - n + 0.5) / (n + 0.5))
  N = total documents, n = documents containing the term
- TF = term frequency in document
- doc_len = length of this document
- avg_doc_len = average document length in corpus

When to use:
- BM25 generally performs better than TF-IDF, especially on:
  - Long documents
  - Mixed document lengths
  - Real-world search scenarios
"""

from rank_bm25 import BM25Okapi
import numpy as np


class BM25Search:
    """
    BM25 based search engine.
    
    Uses the rank_bm25 library which implements BM25Okapi algorithm.
    
    Attributes:
    -----------
    bm25_model : BM25Okapi
        The BM25 model fitted on the corpus
    documents : list of list
        List of preprocessed documents (token lists)
    """
    
    def __init__(self, preprocessed_docs):
        """
        Initialize BM25 search engine.
        
        Parameters:
        -----------
        preprocessed_docs : list of list
            List of preprocessed documents (token lists)
            Example: [['machine', 'learning'], ['deep', 'learning']]
        """
        self.documents = preprocessed_docs
        
        print("Fitting BM25 model...")
        
        # Create and fit BM25 model
        # BM25 works on token lists directly (unlike TF-IDF which needs text)
        self.bm25_model = BM25Okapi(preprocessed_docs)
        
        print(f"BM25 model fitted on {len(preprocessed_docs)} documents")
        print(f"Average document length: {np.mean([len(doc) for doc in preprocessed_docs]):.1f} tokens\n")
    
    def search(self, query_tokens, top_k=5):
        """
        Search for documents similar to the query using BM25.
        
        How it works:
        1. Calculate BM25 score for the query against each document
        2. BM25 scores account for:
           - How important each query term is (IDF)
           - How often terms appear in documents (TF)
           - Document length normalization
        3. Sort by score and return top-k
        
        Parameters:
        -----------
        query_tokens : list
            Preprocessed query tokens
            Example: ['machine', 'learning']
        top_k : int, default=5
            Number of top results to return
        
        Returns:
        --------
        list of dict
            Each dict contains:
            - 'rank': Position in results (1, 2, 3, ...)
            - 'score': BM25 score (higher is better, usually 0-50)
            - 'doc_tokens': Original preprocessed document tokens
            - 'doc_index': Index of document in corpus
        """
        
        # Get BM25 scores for the query
        # Returns an array of scores, one per document
        scores = self.bm25_model.get_scores(query_tokens)
        
        # Get top-k indices
        top_indices = np.argsort(scores)[::-1][:top_k]
        
        # Build results
        results = []
        for rank, doc_idx in enumerate(top_indices, 1):
            results.append({
                'rank': rank,
                'score': scores[doc_idx],
                'doc_tokens': self.documents[doc_idx],
                'doc_index': doc_idx
            })
        
        return results
    
    def get_corpus_stats(self):
        """
        Print statistics about the corpus for BM25.
        
        Shows:
        - Number of documents
        - Document length statistics
        - Vocabulary size
        """
        doc_lengths = [len(doc) for doc in self.documents]
        vocab_size = len(set(token for doc in self.documents for token in doc))
        
        print("=" * 60)
        print("BM25 CORPUS STATISTICS")
        print("=" * 60)
        print(f"Total documents: {len(self.documents)}")
        print(f"Average doc length: {np.mean(doc_lengths):.1f} tokens")
        print(f"Min doc length: {np.min(doc_lengths)} tokens")
        print(f"Max doc length: {np.max(doc_lengths)} tokens")
        print(f"Median doc length: {np.median(doc_lengths):.1f} tokens")
        print(f"Vocabulary size: {vocab_size} unique terms")
        print("=" * 60 + "\n")


def format_bm25_results(results, original_texts, original_categories, num_chars=200):
    """
    Format BM25 search results for display.
    
    Parameters:
    -----------
    results : list of dict
        Results from BM25Search.search()
    original_texts : list
        Original full document texts (before preprocessing)
    original_categories : list
        Document categories
    num_chars : int
        Number of characters to show in text snippet
    
    Returns:
    --------
    list of dict
        Formatted results with text snippets and categories
    """
    formatted = []
    for result in results:
        doc_idx = result['doc_index']
        text_snippet = original_texts[doc_idx][:num_chars]
        if len(original_texts[doc_idx]) > num_chars:
            text_snippet += "..."
        
        formatted.append({
            'Rank': result['rank'],
            'Score': f"{result['score']:.4f}",
            'Category': original_categories[doc_idx],
            'Text Snippet': text_snippet
        })
    
    return formatted


if __name__ == "__main__":
    # Example usage
    from preprocess import TextPreprocessor
    
    # Sample documents
    docs = [
        "machine learning is a subset of artificial intelligence",
        "deep learning uses neural networks for learning",
        "python is a popular programming language",
        "machine learning requires lots of data"
    ]
    
    # Preprocess
    preprocessor = TextPreprocessor(use_stemming=False)
    preprocessed = preprocessor.preprocess_batch(docs)
    
    # Create search engine
    search = BM25Search(preprocessed)
    search.get_corpus_stats()
    
    # Search
    query = "machine learning"
    query_tokens = preprocessor.preprocess(query)
    
    print(f"Query: '{query}'")
    print(f"Query tokens: {query_tokens}\n")
    
    results = search.search(query_tokens, top_k=3)
    
    print("BM25 Search Results:")
    print("-" * 60)
    for result in results:
        print(f"Rank {result['rank']}: Score = {result['score']:.4f}")
        print(f"  Document: {docs[result['doc_index']]}\n")
