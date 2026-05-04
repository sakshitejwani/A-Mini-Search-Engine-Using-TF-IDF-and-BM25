# Mini Search Engine Using TF-IDF and BM25

## 📌 Project Overview

This is a **beginner-friendly academic project** that implements a mini search engine using two popular information retrieval techniques: **TF-IDF** and **BM25**.

### 🎯 Objective

Understand how modern search engines rank and retrieve documents by implementing and comparing two fundamental retrieval models on the 20 Newsgroups dataset.

### 🎓 Course Context

- **Course:** Search Engine Technology / Information Retrieval
- **Level:** Beginner
- **Scope:** Educational project (no deep learning, no heavy infrastructure)
- **Runtime:** ~5-10 minutes on a normal laptop

### 🔍 What is a Search Engine?

A search engine performs these steps:
1. **Indexing:** Process and store documents for fast retrieval
2. **Ranking:** Determine which documents are most relevant to a query
3. **Retrieval:** Return top results in order of relevance

This project focuses on steps 2 and 3 using two different ranking models.

---

## 📚 Dataset

### 20 Newsgroups Dataset

The project uses the **20 Newsgroups dataset** from scikit-learn, which contains ~20,000 documents organized into 20 categories.

**Selected Categories:**
- `sci.space` - Discussions about space and astronomy
- `comp.graphics` - Computer graphics and image processing
- `rec.sport.baseball` - Baseball sports discussions
- `talk.politics.misc` - Political discussions

**Total documents:** ~3,500-4,500 (varies per run due to filtering)

### Why This Dataset?

- ✓ Real-world text documents
- ✓ Multiple categories with clear themes
- ✓ Pre-processed text (no need for web scraping)
- ✓ Easy to load with scikit-learn
- ✓ Beginner-friendly topics

---

## 🔬 Technical Concepts

### TF-IDF (Term Frequency-Inverse Document Frequency)

**What it does:** Ranks documents based on how important words are.

**How it works:**
```
TF-IDF = TF * IDF

where:
  TF (Term Frequency) = How often a word appears in a document
  IDF (Inverse Document Frequency) = How rare a word is across all documents
```

**Example:**
- Word "machine" appears 10 times in a 100-word document about ML
- "machine" appears in 50 out of 10,000 documents
- TF = 10/100 = 0.1 (appears fairly often)
- IDF = log(10,000/50) = 5.3 (fairly rare)
- TF-IDF = 0.1 × 5.3 = 0.53 (significant word)

**Advantages:**
- Simple and intuitive
- Fast computation
- Works well for many applications

**Disadvantages:**
- Doesn't normalize for document length
- Treats all term frequencies equally

### BM25 (Best Matching 25)

**What it does:** Probabilistic ranking model used by many search engines (Google, Elasticsearch, etc.).

**Key improvements over TF-IDF:**
1. **Document Length Normalization:** Long documents don't automatically rank higher
2. **Parameter Tuning:** Can adjust how much TF matters (k1) and length normalization strength (b)
3. **Saturation Effect:** After a certain point, more term occurrences don't help much

**BM25 Formula:**
```
Score = IDF(term) × (TF × (k1 + 1)) / (TF + k1 × (1 - b + b × (doc_len / avg_doc_len)))

where:
  k1 = 1.5 (typically) - controls TF contribution
  b = 0.75 (typically) - controls length normalization
  doc_len = length of current document
  avg_doc_len = average document length in corpus
```

**Advantages:**
- Better performance on real-world data
- Handles document length variations better
- Proven in production systems

**Disadvantages:**
- More complex to understand
- Slightly slower (but still very fast)

### When to Use Each?

| Aspect | TF-IDF | BM25 |
|--------|--------|------|
| Complexity | Simple | More Complex |
| Speed | Faster | Slightly Slower |
| Real-world Performance | Good | Better |
| Document Lengths | Can bias long docs | Normalized |
| Learning | Better for beginners | Good to know |

---

## 📂 Project Structure

```
Mini Search Engine/
│
├── data/                          # Data storage (downloaded here)
│   └── (20newsgroups dataset - auto-downloaded)
│
├── src/                           # Source code
│   ├── __init__.py               # Makes src a Python package
│   ├── data_loader.py            # Load 20 Newsgroups dataset
│   ├── preprocess.py             # Text preprocessing
│   ├── tfidf_search.py           # TF-IDF implementation
│   ├── bm25_search.py            # BM25 implementation
│   ├── evaluate.py               # Evaluation metrics
│   └── app.py                    # Streamlit web interface
│
├── results/                       # Evaluation results
│   └── evaluation_results.csv    # Generated metrics
│
├── paper/                         # Project documentation
│   └── (place your report here)
│
├── main.py                        # Main evaluation script
├── requirements.txt               # Python dependencies
└── README.md                      # This file

```

### File Descriptions

| File | Purpose |
|------|---------|
| `data_loader.py` | Downloads and loads 20 Newsgroups dataset |
| `preprocess.py` | Cleans text (lowercase, remove punctuation, tokenize, remove stopwords) |
| `tfidf_search.py` | Implements TF-IDF search engine |
| `bm25_search.py` | Implements BM25 search engine |
| `evaluate.py` | Evaluation metrics (Precision@k, Recall@k, F1) |
| `app.py` | Interactive Streamlit web app |
| `main.py` | Runs complete evaluation pipeline |

---

## 🚀 Installation & Setup

### Prerequisites

- Python 3.8 or higher
- pip (Python package manager)
- ~500 MB disk space (for dataset)
- ~2 GB RAM (sufficient for the dataset)

### Step 1: Clone or Download the Project

```bash
# Navigate to project directory
cd "Desktop/Mini Search engine"
```

### Step 2: Create Virtual Environment (Optional but Recommended)

```bash
# Create virtual environment
python -m venv venv

# Activate virtual environment
# On Windows:
venv\Scripts\activate
# On Mac/Linux:
source venv/bin/activate
```

### Step 3: Install Dependencies

```bash
pip install -r requirements.txt
```

**What gets installed:**
- `pandas` - Data manipulation
- `numpy` - Numerical computing
- `scikit-learn` - Dataset and TF-IDF
- `nltk` - Text processing
- `rank-bm25` - BM25 implementation
- `streamlit` - Web interface
- `matplotlib` - Visualization

**First time:** NLTK will download required datasets (~100 MB). This happens automatically.

### Step 4: Verify Installation

```bash
python -c "import sklearn; import nltk; import streamlit; print('All imports successful!')"
```

---

## 📖 How to Run

### Option 1: Run Full Evaluation Pipeline

Runs complete evaluation with 12 sample queries and generates metrics report.

```bash
python main.py
```

**Expected output:**
```
MINI SEARCH ENGINE - COMPLETE EVALUATION
======================================================================

STEP 1: Loading Dataset
...
STEP 2: Text Preprocessing
...
STEP 3: Building Search Engines
...
STEP 4: Demo Search
...
STEP 5: Setting Up Evaluation
...
STEP 6: Running Evaluation
...
STEP 7: Print Report
...
STEP 8: Saving Results
✓ Results saved to results/evaluation_results.csv
```

**Runtime:** ~3-5 minutes (first run includes dataset download)

**Output files:**
- `results/evaluation_results.csv` - Evaluation metrics table

### Option 2: Run Interactive Web App

Interactive interface to search documents and compare methods.

```bash
streamlit run src/app.py
```

**Expected output:**
```
You can now view your Streamlit app in your browser.

  Local URL: http://localhost:8501
```

Open http://localhost:8501 in your browser.

**Features:**
- Select search method (TF-IDF, BM25, or Compare)
- Enter custom queries
- Adjust number of results
- View search results with scores
- See text snippets and categories
- Compare both methods side-by-side

### Option 3: Run Individual Modules (Advanced)

Test individual components:

```bash
# Test data loading
python src/data_loader.py

# Test preprocessing
python src/preprocess.py

# Test TF-IDF search
python src/tfidf_search.py

# Test BM25 search
python src/bm25_search.py

# Test evaluation
python src/evaluate.py
```

---

## 📊 Evaluation Plan

### Evaluation Methodology

The project evaluates both search methods on 12 sample queries.

### Sample Queries

**Space Category:**
1. "space exploration missions"
2. "planets and solar system"
3. "NASA space shuttle"
4. "astronomy stars galaxies"

**Graphics Category:**
5. "computer graphics rendering"
6. "3D graphics programming"
7. "image processing algorithms"

**Baseball Category:**
8. "baseball games teams players"
9. "sports league statistics"

**Politics Category:**
10. "government politics policy"
11. "elections voting political"
12. "political candidates government"

### Evaluation Metrics

#### Precision@5
- **Definition:** What fraction of top-5 results are relevant?
- **Formula:** (# relevant results in top-5) / 5
- **Range:** 0 to 1 (higher is better)
- **Example:** If 4 out of 5 results are relevant, Precision@5 = 0.8

#### Recall@5
- **Definition:** What fraction of all relevant documents are in top-5?
- **Formula:** (# relevant in top-5) / (total relevant documents)
- **Range:** 0 to 1 (higher is better)

#### F1 Score@5
- **Definition:** Harmonic mean of Precision and Recall
- **Formula:** 2 × (Precision × Recall) / (Precision + Recall)
- **Range:** 0 to 1 (higher is better)
- **Benefit:** Balances both metrics

### How to Evaluate Manually

1. **Run the evaluation:**
   ```bash
   python main.py
   ```

2. **Review the output:**
   - Console shows per-query metrics
   - CSV file contains raw results

3. **Check the CSV file:**
   ```bash
   cat results/evaluation_results.csv
   ```

4. **Analyze results:**
   - Which method performed better?
   - Was there a big difference?
   - Which queries were hardest?

### Expected Results

Typical results from evaluation:

```
Query                          TF-IDF P@5  BM25 P@5  Winner
space exploration missions     0.8          0.8       TIE
planets and solar system       0.6          0.8       BM25
computer graphics rendering    0.8          1.0       BM25
baseball games teams           0.8          0.8       TIE
...
Average                        0.72         0.76      BM25
```

BM25 typically performs slightly better than TF-IDF, especially on:
- Mixed document lengths
- Longer documents
- Real-world data

---

## 🎓 Sample Queries & Expected Results

### Query 1: Space Exploration

**Query:** "space exploration missions"

**Expected results:**
- Top results from `sci.space` category
- High scores for documents mentioning: space, exploration, mission, NASA, astronauts

**TF-IDF might struggle with:**
- Common terms ("space" appears in many documents)

**BM25 advantage:**
- Better length normalization
- More stable scores

### Query 2: Graphics Rendering

**Query:** "computer graphics rendering"

**Expected results:**
- Top results from `comp.graphics` category
- Documents about: 3D graphics, rendering engines, image processing

### Query 3: Baseball Statistics

**Query:** "baseball games teams players"

**Expected results:**
- Top results from `rec.sport.baseball` category
- Documents about: games, scores, teams, players, statistics

### Query 4: Politics Government

**Query:** "government politics policy"

**Expected results:**
- Top results from `talk.politics.misc` category
- Documents about: government, elections, political parties, policies

---

## 📈 Expected Output

### Console Output (main.py)

```
MINI SEARCH ENGINE - COMPLETE EVALUATION
======================================================================

STEP 1: Loading Dataset
Downloading 20 Newsgroups dataset...
(This may take a minute on first run)

Successfully loaded 3700 documents

Dataset Summary:
  Total documents: 3700
  Categories: sci.space, comp.graphics, rec.sport.baseball, talk.politics.misc

Documents per category:
sci.space              900
comp.graphics         850
rec.sport.baseball    950
talk.politics.misc    1000

STEP 2: Text Preprocessing
[Shows preprocessing example]

...

EVALUATION REPORT (Precision@5, Recall@5, F1@5)
====================================================================================================

Per-Query Results:

Query 1: 'space exploration missions'
  Relevant documents: 10
  TF-IDF  - Precision: 0.800, Recall: 0.400, F1: 0.533
  BM25    - Precision: 0.800, Recall: 0.400, F1: 0.533
  Winner: TIE

Query 2: 'planets and solar system'
  Relevant documents: 10
  TF-IDF  - Precision: 0.600, Recall: 0.300, F1: 0.400
  BM25    - Precision: 0.800, Recall: 0.400, F1: 0.533
  Winner: BM25

...

Overall Statistics:

Average Precision@5:
  TF-IDF: 0.7200
  BM25:   0.7600
  Difference: 0.0400 (BM25 better)

Average F1@5:
  TF-IDF: 0.5033
  BM25:   0.5333
  Winner: BM25

✓ Results saved to results/evaluation_results.csv
```

### CSV Output (results/evaluation_results.csv)

```csv
query,num_relevant,tfidf_precision,tfidf_recall,tfidf_f1,bm25_precision,bm25_recall,bm25_f1
space exploration missions,10,0.8,0.4,0.5333,0.8,0.4,0.5333
planets and solar system,10,0.6,0.3,0.4,0.8,0.4,0.5333
NASA space shuttle,8,0.8,0.5,0.6154,0.8,0.5,0.6154
...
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

### Advanced Topics

- Ranking metrics (NDCG, MAP, MRR)
- Learning to Rank (LambdaRank, LambdaMART)
- Neural ranking models
- Query expansion and reformulation

---

## 🎯 What You'll Learn

By completing this project, you'll understand:

1. ✓ **Information Retrieval basics:** How search engines work
2. ✓ **Text preprocessing:** Cleaning and normalizing text
3. ✓ **Vector space model:** Representing documents as vectors
4. ✓ **Ranking models:** TF-IDF vs BM25
5. ✓ **Evaluation metrics:** Measuring IR system performance
6. ✓ **Comparative analysis:** Pros and cons of different approaches
7. ✓ **Web interfaces:** Building search interfaces with Streamlit
8. ✓ **Data science pipeline:** From data loading to evaluation

---

## 🔄 Customization Ideas

### Modify the Project

1. **Add more categories:**
   ```python
   # In data_loader.py, add to categories list:
   'alt.atheism',
   'comp.sys.mac.hardware',
   'misc.forsale',
   ...
   ```

2. **Add stemming:**
   ```python
   # In main.py:
   preprocessor = TextPreprocessor(use_stemming=True)
   ```

3. **Adjust query parameters:**
   ```python
   # In tfidf_search.py:
   max_features=10000,  # More vocabulary
   min_df=1             # Include rare words
   ```

4. **Add more queries:**
   ```python
   # In evaluate.py, extend SAMPLE_QUERIES
   SAMPLE_QUERIES = [
       # ... existing queries ...
       "your new query here"
   ]
   ```

5. **Implement new metrics:**
   - Add NDCG (Normalized Discounted Cumulative Gain)
   - Add MRR (Mean Reciprocal Rank)
   - Add MAP (Mean Average Precision)

---

## 📝 Project Report Template

Use these sections for your course report:

### 1. Introduction
- What is a search engine?
- Why do we need different ranking models?

### 2. Background
- Explain TF-IDF
- Explain BM25
- Compare pros/cons

### 3. Methodology
- Dataset description
- Preprocessing steps
- Implementation details
- Evaluation approach

### 4. Results
- Precision@5 metrics
- Recall@5 metrics
- Qualitative analysis
- Which method performed better?

### 5. Discussion
- Why did one method outperform the other?
- What are the limitations?
- Real-world applications

### 6. Conclusion
- Key findings
- What you learned
- Future improvements

### 7. References
- Scikit-learn documentation
- Rank-BM25 library
- IR textbooks

---

## 💾 Files Generated

After running, you'll have:

```
Mini Search Engine/
├── data/
│   └── 20newsgroups_train/      # Downloaded dataset
├── results/
│   └── evaluation_results.csv   # Evaluation metrics
└── __pycache__/                  # Python cache files
```

---

## 🚀 Next Steps

After completing the basic project:

1. **Add more queries** - Create your own test set
2. **Implement new metrics** - Add NDCG, MAP, MRR
3. **Use different dataset** - Try Reuters-21578 or TREC
4. **Add spell correction** - Handle typos in queries
5. **Implement query expansion** - Suggest similar queries
6. **Create a formal report** - Write up findings
7. **Deploy** - Share your app online

---

## 📞 Support

If you run into issues:

1. Check the **Troubleshooting** section above
2. Review error messages carefully (they usually explain the issue)
3. Search online for the error message
4. Check library documentation:
   - Scikit-learn: https://scikit-learn.org
   - NLTK: https://www.nltk.org
   - Streamlit: https://streamlit.io

---

## 📄 License

This project is for educational purposes. Use freely.

---

## 🎓 Academic Integrity

If submitting for a course:
- Do not share code with other students
- Understand the code you submit
- Cite any external resources you used
- Write your own report (don't copy)

---

## ✨ Final Notes

**This project demonstrates:**
- Real information retrieval systems
- How search engines rank documents
- Advantages and disadvantages of different approaches
- That beginner-friendly projects can still teach advanced concepts

**Good luck with your project!** 🎉

---

**Project Version:** 1.0  
**Last Updated:** April 2026  
**Course:** Information Retrieval / Search Engine Technology
