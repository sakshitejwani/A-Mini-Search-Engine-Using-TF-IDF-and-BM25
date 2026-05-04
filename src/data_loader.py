"""
Data Loader Module
==================

This module loads the 20 Newsgroups dataset from scikit-learn.
It extracts specific categories and prepares the data for further processing.

Key functions:
- load_newsgroups_data(): Downloads and loads the dataset
"""

from sklearn.datasets import fetch_20newsgroups
import pandas as pd


def load_newsgroups_data():
    """
    Load the 20 Newsgroups dataset with specific categories.
    
    This function:
    1. Fetches the dataset from scikit-learn
    2. Uses training subset only
    3. Removes headers, footers, and quotes to get clean text
    4. Selects 4 specific categories for manageable scope
    
    Returns:
    --------
    pd.DataFrame
        A DataFrame with columns:
        - 'document_id': Unique document identifier (integer)
        - 'text': Full document text (string)
        - 'category': Newsgroup category name (string)
    
    Example:
    --------
    >>> df = load_newsgroups_data()
    >>> print(df.head())
    >>> print(f"Loaded {len(df)} documents")
    """
    
    # Define which categories to load
    # These are beginner-friendly topics with clear language
    categories = [
        'sci.space',           # Space and astronomy discussions
        'comp.graphics',       # Computer graphics
        'rec.sport.baseball',  # Baseball sports
        'talk.politics.misc'   # Politics discussions
    ]
    
    print("Downloading 20 Newsgroups dataset...")
    print("(This may take a minute on first run)\n")
    
    # Fetch the dataset
    # subset='train' uses only training data (not test)
    # remove removes headers/footers/quotes to get cleaner text
    newsgroups = fetch_20newsgroups(
        subset='train',
        categories=categories,
        remove=('headers', 'footers', 'quotes'),
        download_if_missing=True
    )
    
    print(f"Successfully loaded {len(newsgroups.data)} documents\n")
    
    # Create a DataFrame for easier handling
    # Convert scikit-learn data structure to pandas DataFrame
    df = pd.DataFrame({
        'document_id': range(len(newsgroups.data)),
        'text': newsgroups.data,
        'category': [categories[idx] for idx in newsgroups.target]
    })
    
    # Print basic statistics
    print("Dataset Summary:")
    print(f"  Total documents: {len(df)}")
    print(f"  Categories: {', '.join(categories)}")
    print(f"\nDocuments per category:")
    print(df['category'].value_counts())
    print()
    
    return df


def get_sample_statistics(df):
    """
    Print basic statistics about the loaded dataset.
    
    Parameters:
    -----------
    df : pd.DataFrame
        DataFrame with 'text' and 'category' columns
    
    Returns:
    --------
    None (prints to console)
    """
    print("=" * 60)
    print("DATASET STATISTICS")
    print("=" * 60)
    print(f"Total Documents: {len(df)}")
    print(f"Number of Categories: {df['category'].nunique()}")
    print(f"\nCategory Distribution:")
    print(df['category'].value_counts())
    print(f"\nAverage Document Length: {df['text'].str.len().mean():.0f} characters")
    print(f"Min Document Length: {df['text'].str.len().min()} characters")
    print(f"Max Document Length: {df['text'].str.len().max()} characters")
    print("=" * 60 + "\n")


if __name__ == "__main__":
    # Example usage
    df = load_newsgroups_data()
    get_sample_statistics(df)
    
    # Show a sample document
    print("Sample Document:")
    print("-" * 60)
    print(f"ID: {df.iloc[0]['document_id']}")
    print(f"Category: {df.iloc[0]['category']}")
    print(f"Text (first 200 chars):")
    print(df.iloc[0]['text'][:200] + "...")
