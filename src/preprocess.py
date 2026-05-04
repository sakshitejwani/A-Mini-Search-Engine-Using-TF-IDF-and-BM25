import re
import nltk
from nltk.corpus import stopwords
from nltk.tokenize import word_tokenize
from nltk.stem import PorterStemmer

# Download required NLTK datasets (run once)
try:
    nltk.data.find('tokenizers/punkt_tab')
except LookupError:
    nltk.download('punkt_tab')

try:
    nltk.data.find('corpora/stopwords')
except LookupError:
    nltk.download('stopwords')


class TextPreprocessor:
    
    def __init__(self, use_stemming=False):

        self.use_stemming = use_stemming
        self.stop_words = set(stopwords.words('english'))
        self.stemmer = PorterStemmer() if use_stemming else None
    
    def preprocess(self, text):

        # Step 1: Lowercase
        # "Hello WORLD" -> "hello world"
        text = text.lower()
        
        # Step 2: Remove special characters and punctuation
        # Keep only letters, numbers, and spaces
        text = re.sub(r'[^a-z0-9\s]', '', text)
        
        # Step 3: Remove extra whitespace
        text = re.sub(r'\s+', ' ', text).strip()
        
        # Step 4: Tokenize (split into words)
        # "hello world" -> ["hello", "world"]
        tokens = word_tokenize(text)
        
        # Step 5: Remove stopwords (common words that don't add meaning)
        # Stopwords: "the", "is", "a", "and", etc.
        # These words appear in almost every document and don't help with ranking
        tokens = [
            token for token in tokens 
            if token not in self.stop_words and len(token) > 1
        ]
        
        # Step 6: Optional stemming
        # Stemming reduces words to their root form
        # "running" -> "run", "runs" -> "run", "run" -> "run"
        # This makes matching more flexible
        if self.use_stemming:
            tokens = [self.stemmer.stem(token) for token in tokens]
        
        return tokens
    
    def preprocess_batch(self, texts):
 
        return [self.preprocess(text) for text in texts]


def get_preprocessing_example():

    print("=" * 70)
    print("TEXT PREPROCESSING EXAMPLE")
    print("=" * 70)
    
    raw_text = "Running fast through the QUICK brown fox! It's amazing & beautiful."
    
    print("\nOriginal text:")
    print(f"  '{raw_text}'")
    
    # Show step by step
    print("\nStep 1 - Lowercase:")
    step1 = raw_text.lower()
    print(f"  '{step1}'")
    
    print("\nStep 2 - Remove punctuation:")
    step2 = re.sub(r'[^a-z0-9\s]', '', step1)
    print(f"  '{step2}'")
    
    print("\nStep 3 - Tokenize (split into words):")
    step3 = word_tokenize(step2)
    print(f"  {step3}")
    
    print("\nStep 4 - Remove stopwords:")
    stop_words = set(stopwords.words('english'))
    step4 = [t for t in step3 if t not in stop_words and len(t) > 1]
    print(f"  {step4}")
    print(f"  (Removed: {[t for t in step3 if t in stop_words or len(t) <= 1]})")
    
    print("\nStep 5 - Apply Stemming:")
    stemmer = PorterStemmer()
    step5 = [stemmer.stem(t) for t in step4]
    print(f"  {step5}")
    
    print("\n" + "=" * 70 + "\n")


if __name__ == "__main__":
    # Show preprocessing example
    get_preprocessing_example()
    
    # Test the preprocessor
    preprocessor = TextPreprocessor(use_stemming=False)
    
    test_texts = [
        "The quick brown fox jumps over the lazy dog.",
        "Running is an amazing exercise for your health!",
        "Machine learning and deep learning are related fields."
    ]
    
    print("Testing TextPreprocessor:")
    print("-" * 70)
    for text in test_texts:
        tokens = preprocessor.preprocess(text)
        print(f"Input:  {text}")
        print(f"Output: {tokens}\n")
