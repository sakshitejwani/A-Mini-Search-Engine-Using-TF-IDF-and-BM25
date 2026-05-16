# Mini Search Engine

A Python implementation of two fundamental document retrieval models: **TF-IDF** and **BM25**. The project compares both ranking algorithms on the 20 Newsgroups dataset and provides an interactive web interface for testing.

## Features

- ✅ **TF-IDF Search** - Vector-based document ranking
- ✅ **BM25 Search** - Probabilistic ranking model used by production search engines
- ✅ **Text Preprocessing** - Tokenization, stopword removal, and normalization
- ✅ **Evaluation Metrics** - Precision, Recall, and F1-Score calculations
- ✅ **Interactive Web UI** - Streamlit-based search interface
- ✅ **Performance Comparison** - Evaluation report with detailed metrics

## Quick Start

### 1. Install Dependencies
```bash
pip install -r requirements.txt
```

### 2. Run Evaluation
```bash
python main.py
```
Generates evaluation report and CSV results in `results/` directory.

### 3. Launch Interactive App
```bash
streamlit run src/app.py
```
Open browser to `http://localhost:8501`

## Project Structure

```
├── src/
│   ├── data_loader.py      # Load 20 Newsgroups dataset
│   ├── preprocess.py       # Text preprocessing pipeline
│   ├── tfidf_search.py     # TF-IDF implementation
│   ├── bm25_search.py      # BM25 implementation
│   ├── evaluate.py         # Evaluation metrics
│   └── app.py              # Streamlit web interface
├── data/                   # Dataset storage (auto-created)
├── results/                # Evaluation results (auto-created)
├── main.py                 # Main evaluation script
└── requirements.txt        # Python dependencies
```

## Dataset

Uses the **20 Newsgroups** dataset (~3,500-4,500 documents across 4 categories):
- `sci.space` - Space and astronomy discussions
- `comp.graphics` - Computer graphics discussions
- `rec.sport.baseball` - Sports discussions
- `talk.politics.misc` - Political discussions

## Technologies

- **Python 3.7+**
- **scikit-learn** - ML utilities and dataset
- **rank-bm25** - BM25 algorithm
- **NLTK** - Natural language processing
- **Streamlit** - Web interface
- **Pandas & NumPy** - Data processing

## Results

The project evaluates both algorithms on 12 sample queries and generates metrics including:
- **Precision@5** - Relevance of top 5 results
- **Recall@5** - Coverage of relevant documents
- **F1-Score** - Harmonic mean of precision and recall

Results are saved to `results/evaluation_results.csv`

## License

This project is open source and available under the MIT License.
  Difference: 0.0400 (BM25 better)

Average F1@5:
  TF-IDF: 0.5033
  BM25:   0.5580
  Winner: BM25

✓ Results saved to results/evaluation_results.csv
```

### Web App (Streamlit)

```
🔍 Mini Search Engine

Search method: [TF-IDF ○ BM25 ○ Compare Both ●]
Number of results: [████████] 5

📊 Dataset Information
- Total Documents: 3700
- Number of Categories: 4
- Avg Doc Length: 237 chars

🔎 Enter Your Query
Query: [space exploration missions          ]

🎯 TF-IDF Results
Found 5 results:

#1    0.4523    | Category: sci.space
       Text: NASA announced a new space exploration mission to...

#2    0.3821    | Category: sci.space
       Text: The space shuttle program has been a major...

...
```

---

## 🔧 Troubleshooting

### Issue: "ModuleNotFoundError: No module named 'sklearn'"

**Solution:** Install dependencies
```bash
pip install -r requirements.txt
```

### Issue: "nltk.LookupError: Resource 'punkt' not found"

**Solution:** NLTK will download it automatically on first run. If it doesn't:
```bash
python -c "import nltk; nltk.download('punkt'); nltk.download('stopwords')"
```

### Issue: "Can't connect to internet / Download fails"

The dataset downloads automatically on first run. If you're offline:
1. Run on a machine with internet first
2. Or manually download from: https://scikit-learn.org/stable/modules/generated/sklearn.datasets.fetch_20newsgroups.html

### Issue: "Streamlit: DeltaGenerator object has no attribute..."

**Solution:** Update Streamlit
```bash
pip install --upgrade streamlit
```

### Issue: "BM25 import error"

**Solution:** Install rank-bm25
```bash
pip install rank-bm25
```

### Issue: Script runs very slowly

- First run is slower (dataset download + NLTK setup)
- Subsequent runs are fast (~3-5 seconds)
- If still slow: Check disk space, RAM, or try closing other applications

---

## 📚 Learning Resources

### Understanding the Concepts

1. **TF-IDF:**
   - [Wikipedia](https://en.wikipedia.org/wiki/Tf%E2%80%93idf)
   - [Scikit-learn TfidfVectorizer](https://scikit-learn.org/stable/modules/generated/sklearn.feature_extraction.text.TfidfVectorizer.html)

2. **BM25:**
   - [Wikipedia](https://en.wikipedia.org/wiki/Okapi_BM25)
   - [Elasticsearch BM25 Explanation](https://www.elastic.co/guide/en/elasticsearch/guide/current/practical-scoring-function.html)

3. **Information Retrieval:**
   - "Introduction to Information Retrieval" by Manning, Raghavan, and Schütze
   - [IR Fundamentals](https://nlp.stanford.edu/IR-book/)



## ✨ Final Notes

**This project demonstrates:**
- Real information retrieval systems
- How search engines rank documents
- Advantages and disadvantages of different approaches


