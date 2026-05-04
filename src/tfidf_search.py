from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity
import numpy as np


class TFIDFSearch:
    
    def __init__(self, preprocessed_docs, max_features=5000):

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
