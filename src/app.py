"""
Streamlit Web App for Mini Search Engine
=========================================

This module provides a web-based interface for the search engine.

To run:
    streamlit run app.py

Features:
- Load dataset automatically
- Choose between TF-IDF and BM25 search
- Enter custom queries
- Display results with scores and text snippets
- Compare both methods side-by-side
"""

import streamlit as st
import pandas as pd
import sys
import os

# Add src directory to path
sys.path.insert(0, os.path.join(os.path.dirname(__file__), 'src'))

from data_loader import load_newsgroups_data
from preprocess import TextPreprocessor
from tfidf_search import TFIDFSearch, format_tfidf_results
from bm25_search import BM25Search, format_bm25_results


# ============================================================================
# PAGE CONFIGURATION
# ============================================================================

st.set_page_config(
    page_title="Mini Search Engine",
    page_icon="🔍",
    layout="wide",
    initial_sidebar_state="expanded"
)

st.title("🔍 Mini Search Engine")
st.write("Search through the 20 Newsgroups dataset using TF-IDF or BM25")


# ============================================================================
# CACHING - Load data only once
# ============================================================================

@st.cache_resource
def load_and_prepare_data():
    """
    Load dataset and prepare search engines.
    
    This function is cached so it only runs once,
    even if you refresh the page.
    """
    # Load dataset
    df = load_newsgroups_data()
    
    # Preprocess documents
    preprocessor = TextPreprocessor(use_stemming=False)
    preprocessed_docs = preprocessor.preprocess_batch(df['text'].tolist())
    
    # Initialize search engines
    tfidf_search = TFIDFSearch(preprocessed_docs)
    bm25_search = BM25Search(preprocessed_docs)
    
    return df, preprocessor, tfidf_search, bm25_search


# ============================================================================
# SIDEBAR - Configuration
# ============================================================================

st.sidebar.title("⚙️ Configuration")

# Search method selection
search_method = st.sidebar.radio(
    "Select search method:",
    ["TF-IDF", "BM25", "Compare Both"]
)

# Number of results
top_k = st.sidebar.slider(
    "Number of results to show:",
    min_value=1,
    max_value=20,
    value=5,
    step=1
)

# Show advanced info
show_advanced = st.sidebar.checkbox("Show advanced information", value=False)


# ============================================================================
# MAIN CONTENT
# ============================================================================

# Load data
with st.spinner("Loading data and preparing search engines..."):
    df, preprocessor, tfidf_search, bm25_search = load_and_prepare_data()

# Display dataset info
with st.expander("📊 Dataset Information", expanded=False):
    col1, col2, col3 = st.columns(3)
    
    with col1:
        st.metric("Total Documents", len(df))
    
    with col2:
        st.metric("Number of Categories", df['category'].nunique())
    
    with col3:
        st.metric("Avg Doc Length", f"{df['text'].str.len().mean():.0f} chars")
    
    st.write("**Documents per category:**")
    st.bar_chart(df['category'].value_counts())


# ============================================================================
# SEARCH INPUT
# ============================================================================

st.markdown("---")
st.subheader("🔎 Enter Your Query")

query = st.text_input(
    "Query:",
    placeholder="e.g., 'space exploration', 'baseball statistics', 'graphics programming'"
)

# Example queries
st.write("**Example queries:**")
col1, col2, col3, col4 = st.columns(4)
with col1:
    if st.button("Space exploration"):
        query = "space exploration"
with col2:
    if st.button("Baseball games"):
        query = "baseball games"
with col3:
    if st.button("Graphics rendering"):
        query = "graphics rendering"
with col4:
    if st.button("Politics government"):
        query = "politics government"


# ============================================================================
# SEARCH AND DISPLAY RESULTS
# ============================================================================

if query:
    st.markdown("---")
    
    # Preprocess query
    query_tokens = preprocessor.preprocess(query)
    
    if not query_tokens:
        st.warning("Query contains only stopwords. Please enter a more specific query.")
    else:
        # Display processed query
        if show_advanced:
            st.info(f"**Processed query tokens:** {query_tokens}")
        
        # Perform search based on selected method
        if search_method == "TF-IDF":
            st.subheader("🎯 TF-IDF Results")
            
            with st.spinner("Searching with TF-IDF..."):
                results = tfidf_search.search(query_tokens, top_k=top_k)
            
            # Format and display results
            formatted_results = format_tfidf_results(
                results, 
                df['text'].tolist(), 
                df['category'].tolist(),
                num_chars=300
            )
            
            st.write(f"Found {len(results)} results:")
            
            for i, result in enumerate(formatted_results, 1):
                with st.container():
                    col1, col2 = st.columns([1, 4])
                    
                    with col1:
                        st.metric(f"#{result['Rank']}", f"{float(result['Score']):.4f}")
                    
                    with col2:
                        st.write(f"**Category:** {result['Category']}")
                        st.write(f"**Preview:** {result['Text Snippet']}")
                    
                    st.divider()
        
        elif search_method == "BM25":
            st.subheader("🎯 BM25 Results")
            
            with st.spinner("Searching with BM25..."):
                results = bm25_search.search(query_tokens, top_k=top_k)
            
            # Format and display results
            formatted_results = format_bm25_results(
                results, 
                df['text'].tolist(), 
                df['category'].tolist(),
                num_chars=300
            )
            
            st.write(f"Found {len(results)} results:")
            
            for i, result in enumerate(formatted_results, 1):
                with st.container():
                    col1, col2 = st.columns([1, 4])
                    
                    with col1:
                        st.metric(f"#{result['Rank']}", f"{float(result['Score']):.4f}")
                    
                    with col2:
                        st.write(f"**Category:** {result['Category']}")
                        st.write(f"**Preview:** {result['Text Snippet']}")
                    
                    st.divider()
        
        elif search_method == "Compare Both":
            st.subheader("⚖️ Comparison: TF-IDF vs BM25")
            
            # Get results from both methods
            with st.spinner("Searching..."):
                tfidf_results = tfidf_search.search(query_tokens, top_k=top_k)
                bm25_results = bm25_search.search(query_tokens, top_k=top_k)
            
            # Format results
            tfidf_formatted = format_tfidf_results(
                tfidf_results, 
                df['text'].tolist(), 
                df['category'].tolist(),
                num_chars=250
            )
            
            bm25_formatted = format_bm25_results(
                bm25_results, 
                df['text'].tolist(), 
                df['category'].tolist(),
                num_chars=250
            )
            
            # Display side by side
            col1, col2 = st.columns(2)
            
            with col1:
                st.write("**TF-IDF Results**")
                tfidf_df = pd.DataFrame(tfidf_formatted)
                st.dataframe(
                    tfidf_df[['Rank', 'Score', 'Category']],
                    use_container_width=True
                )
                st.write("**Text Snippets:**")
                for i, result in enumerate(tfidf_formatted, 1):
                    st.write(f"**{i}.** {result['Text Snippet']}")
            
            with col2:
                st.write("**BM25 Results**")
                bm25_df = pd.DataFrame(bm25_formatted)
                st.dataframe(
                    bm25_df[['Rank', 'Score', 'Category']],
                    use_container_width=True
                )
                st.write("**Text Snippets:**")
                for i, result in enumerate(bm25_formatted, 1):
                    st.write(f"**{i}.** {result['Text Snippet']}")
            
            # Comparison insights
            st.write("---")
            st.write("**Key Differences:**")
            st.write("""
            - **TF-IDF**: Simpler model, based on vector similarity
            - **BM25**: More sophisticated, includes document length normalization
            - **Top Results**: Compare the scores and ranking order to see differences
            """)


# ============================================================================
# FOOTER
# ============================================================================

st.markdown("---")
st.write("""
**About this app:**
- Built with Streamlit
- Uses 20 Newsgroups dataset (4 categories)
- Implements TF-IDF and BM25 retrieval models
- Educational project for Information Retrieval course
""")
