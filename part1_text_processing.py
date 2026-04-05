"""

         PART 1: Text Processing & Normalization                  

"""

import re
import string
import nltk
from nltk.corpus import stopwords
from nltk.tokenize import word_tokenize
from nltk.stem import PorterStemmer, WordNetLemmatizer


nltk.download('punkt')
nltk.download('stopwords')
nltk.download('wordnet')

# --- STEP 1: RAW TEXT CLEANING ---
def clean_my_text(raw_text):
    
    text = raw_text.lower()
    
    text = text.translate(str.maketrans('', '', string.punctuation))
   
    text = re.sub(r'\d+', '', text)
    return text

# STEP 2: TOKENIZATION & STOPWORDS
def get_tokens(cleaned_text):
   
    tokens = word_tokenize(cleaned_text)
  
    stop_words = set(stopwords.words('english'))
    filtered = [w for w in tokens if w not in stop_words]
    return tokens, filtered

# STEP 3: STEMMING VS LEMMATIZATION 
def simplify_words(filtered_tokens):
    stemmer = PorterStemmer()
    lemmatizer = WordNetLemmatizer()
    
   
    stems = [stemmer.stem(w) for w in filtered_tokens]

    lemmas = [lemmatizer.lemmatize(w) for w in filtered_tokens]
    return stems, lemmas

# RUNNING THE CODE 
example_review = "The 2 batteries lasted 5 hours! It's amazing and highly recommended."

# Task 1 Output 
cleaned = clean_my_text(example_review)
print(f"1. CLEANED: {cleaned}")

# Task 2 Output 
all_tokens, no_stops = get_tokens(cleaned)
print(f"2. NO STOPWORDS: {no_stops}")

# Task 3 Output 
stems, lemmas = simplify_words(no_stops)
print(f"3. STEMMED: {stems}")
print(f"4. LEMMATIZED: {lemmas}")