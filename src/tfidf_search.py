"""
TF-IDF Search Module
====================

This module implements search using TF-IDF (Term Frequency-Inverse Document Frequency).

What is TF-IDF?
---------------
TF-IDF is a numerical statistic that reflects how important a word is to a document
in a collection of documents.

It has two components:
1. TF (Term Frequency): How often a word appears in a document
   - If a word appears 10 times in a 100-word document, TF = 10/100 = 0.1
   - Frequent words in a document are important for that document

2. IDF (Inverse Document Frequency): How rare a word is across all documents
   - If a word appears in 1 out of 1000 documents, IDF = log(1000/1) = high
   - Rare words that appear in few documents are very informative
   - Common words like "the" appear in many documents, so IDF is low

TF-IDF Score = TF * IDF
- High score: word is frequent in the document AND rare across documents (good!)
- Low score: word is common in many documents (less informative)

Example:
- Word "machine" appears 5 times in a 100-word document about ML
- "machine" appears in 50 out of 10000 documents
- TF = 5/100 = 0.05
- IDF = log(10000/50) = 5.3
- TF-IDF = 0.05 * 5.3 = 0.265 (significant word for this document)

How Search Works:
-----------------
1. Create a TF-IDF vector for each document
2. Create a TF-IDF vector for the query
3. Calculate cosine similarity between query and each document
4. Return top-k documents with highest similarity scores
"""

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity
import numpy as np


class TFIDFSearch:
    """
    TF-IDF based search engine.
    
    This class:
    1. Fits a TF-IDF vectorizer on the document corpus
    2. Transforms documents and queries into numerical vectors
    3. Computes similarity between query and documents
    4. Returns ranked results
    
    Attributes:
    -----------
    vectorizer : TfidfVectorizer
        scikit-learn object that converts text to TF-IDF vectors
    tfidf_matrix : sparse matrix
        TF-IDF vectors for all documents
    documents : list
        List of original preprocessed documents (token lists)
    """
    
    def __init__(self, preprocessed_docs, max_features=5000):
        """
        Initialize TF-IDF search engine.
        
        Parameters:
        -----------
        preprocessed_docs : list of list
            List of preprocessed documents (token lists)
            Example: [['machine', 'learning'], ['deep', 'learning']]
        max_features : int, default=5000
            Maximum number of features (words) to consider
            Limiting this saves memory and computation
        """
        self.documents = preprocessed_docs
        
        # Convert preprocessed tokens back to text format
        # TfidfVectorizer expects text strings, not token lists
        self.doc_texts = [' '.join(doc) for doc in preprocessed_docs]
        
        print("Fitting TF-IDF vectorizer...")
        
        # Create and fit the vectorizer
        # min_df=2: ignore words that appear in less than 2 documents
        # max_features: limit to top N frequent words
        self.vectorizer = TfidfVectorizer(
            max_features=max_features,
            min_df=2,
            lowercase=False  # Already lowercased during preprocessing
        )
        
        # Fit and transform documents to TF-IDF vectors
        self.tfidf_matrix = self.vectorizer.fit_transform(self.doc_texts)
        
        print(f"TF-IDF vectorizer fitted on {len(self.doc_texts)} documents")
        print(f"Vocabulary size: {len(self.vectorizer.get_feature_names_out())} terms\n")
    
    def search(self, query_tokens, top_k=5):
        """
        Search for documents similar to the query.
        
        How it works:
        1. Transform query tokens into TF-IDF vector
        2. Compute cosine similarity between query and all documents
        3. Sort documents by similarity score
        4. Return top-k results with scores
        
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
            - 'score': Similarity score (0 to 1, higher is better)
            - 'doc_tokens': Original preprocessed document tokens
            - 'doc_index': Index of document in corpus
        """
        
        # Convert query tokens to text
        query_text = ' '.join(query_tokens)
        
        # Transform query to TF-IDF vector
        query_vector = self.vectorizer.transform([query_text])
        
        # Compute cosine similarity between query and all documents
        # Cosine similarity ranges from 0 to 1
        # 1 = identical, 0 = completely different
        similarities = cosine_similarity(query_vector, self.tfidf_matrix)[0]
        
        # Get top-k indices
        top_indices = np.argsort(similarities)[::-1][:top_k]
        
        # Build results
        results = []
        for rank, doc_idx in enumerate(top_indices, 1):
            results.append({
                'rank': rank,
                'score': similarities[doc_idx],
                'doc_tokens': self.documents[doc_idx],
                'doc_index': doc_idx
            })
        
        return results
    
    def get_vocabulary_stats(self):
        """
        Print statistics about the TF-IDF vocabulary.
        
        Shows:
        - Total number of unique terms
        - Example terms
        - Vector sparsity (how many zeros vs non-zeros)
        """
        feature_names = self.vectorizer.get_feature_names_out()
        print("=" * 60)
        print("TF-IDF VOCABULARY STATISTICS")
        print("=" * 60)
        print(f"Total unique terms: {len(feature_names)}")
        print(f"Sample terms (first 20): {', '.join(feature_names[:20])}")
        print(f"Sparsity: {(1 - (self.tfidf_matrix.nnz / (self.tfidf_matrix.shape[0] * self.tfidf_matrix.shape[1]))) * 100:.1f}%")
        print("(High sparsity means most documents don't have most words - normal!)")
        print("=" * 60 + "\n")


def format_tfidf_results(results, original_texts, original_categories, num_chars=200):
    """
    Format TF-IDF search results for display.
    
    Parameters:
    -----------
    results : list of dict
        Results from TFIDFSearch.search()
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
    search = TFIDFSearch(preprocessed)
    search.get_vocabulary_stats()
    
    # Search
    query = "machine learning"
    query_tokens = preprocessor.preprocess(query)
    
    print(f"Query: '{query}'")
    print(f"Query tokens: {query_tokens}\n")
    
    results = search.search(query_tokens, top_k=3)
    
    print("TF-IDF Search Results:")
    print("-" * 60)
    for result in results:
        print(f"Rank {result['rank']}: Score = {result['score']:.4f}")
        print(f"  Document: {docs[result['doc_index']]}\n")
