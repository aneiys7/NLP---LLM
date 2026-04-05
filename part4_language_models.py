"""

         PART 4: Language Models                                  
  Task 8: N-gram Language Model    
  Task 9: Mini LLM Design       

"""

import nltk
from nltk.util import ngrams
from collections import Counter

# Sample training data
text = "the quick brown fox jumps over the lazy dog the quick brown cat"
tokens = text.split()

# TASK 8: BUILD A SIMPLE N-GRAM LANGUAGE MODEL 

def predict_next_word(data, current_word):
    # Create Bigrams (pairs of words)
    bi_grams = list(ngrams(data, 2))
    
    # Find all words that follow our 'current_word'
    possibilities = [gram[1] for gram in bi_grams if gram[0] == current_word]
    
    if not possibilities:
        return "No prediction found"
    
    # Estimate probabilities by counting frequency
    most_common = Counter(possibilities).most_common(1)
    return most_common[0][0]

# EXECUTION 
word_to_test = "quick"
prediction = predict_next_word(tokens, word_to_test)

print(f"Current word: '{word_to_test}'")
print(f"Predicted next word: '{prediction}'")