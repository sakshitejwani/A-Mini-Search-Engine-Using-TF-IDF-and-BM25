from rank_bm25 import BM25Okapi
import numpy as np


class BM25Search:

    def __init__(self, preprocessed_docs):

        self.documents = preprocessed_docs
        
        print("Fitting BM25 model...")
        
        # Create and fit BM25 model
        # BM25 works on token lists directly (unlike TF-IDF which needs text)
        self.bm25_model = BM25Okapi(preprocessed_docs)
        
        print(f"BM25 model fitted on {len(preprocessed_docs)} documents")
        print(f"Average document length: {np.mean([len(doc) for doc in preprocessed_docs]):.1f} tokens\n")
    
    def search(self, query_tokens, top_k=5):
        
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
