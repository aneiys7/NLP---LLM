"""

        PART 2: Text Representation                              


"""

import pandas as pd
from sklearn.feature_extraction.text import CountVectorizer, TfidfVectorizer

# Sample cleaned data from Part 1
data = [
    "batteries lasted hours amazing highly recommended",
    "highly recommended battery life amazing",
    "hours lasted long time"
]

# TASK 4: N-GRAM MODELING 
# We use CountVectorizer to find Unigrams (1 word), Bigrams (2 words), and Trigrams (3 words)
def generate_ngrams(text_list, n):
    vec = CountVectorizer(ngram_range=(n, n)).fit(text_list)
    bag_of_words = vec.transform(text_list)
    sum_words = bag_of_words.sum(axis=0) 
    words_freq = [(word, sum_words[0, idx]) for word, idx in vec.vocabulary_.items()]
    return sorted(words_freq, key=lambda x: x[1], reverse=True)

print("Top Bigrams:", generate_ngrams(data, 2)[:3])

# TASK 5: VECTORIZATION TECHNIQUES 

# 1. Bag of Words (Count Vectorizer)
count_vec = CountVectorizer()
bow_matrix = count_vec.fit_transform(data)

# 2. TF-IDF (Term Frequency-Inverse Document Frequency)
tfidf_vec = TfidfVectorizer()
tfidf_matrix = tfidf_vec.fit_transform(data)

#  ANALYSIS & RECTIFYING ERRORS 
# To fix the 'spmatrix' error from your screenshot:
print(f"\nBoW Sparsity (Mean): {bow_matrix.toarray().mean():.4f}")
print(f"TF-IDF Sparsity (Mean): {tfidf_matrix.toarray().mean():.4f}")

# Displaying Vocabulary Size
print(f"\nVocabulary Size: {len(count_vec.vocabulary_)}")