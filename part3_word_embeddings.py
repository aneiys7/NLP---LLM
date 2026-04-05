"""

         PART 3: Word Embeddings                                 


"""

import gensim.downloader as api

# 1. Load a small pre-trained model (this may take a minute the first time)
# 'glove-twitter-25' is a very small, beginner-friendly model
print("Loading model... please wait.")
model = api.load("glove-twitter-25")

# TASK 6: FIND SIMILAR WORDS 
word = "battery"
print(f"\nWords similar to '{word}':")
similar_words = model.most_similar(word, topn=3)
for word, score in similar_words:
    print(f" - {word}: {score:.4f}")

# TASK 7: WORD ANALOGIES 
# Logic: king - man + woman = ?
# In code: positive=['king', 'woman'], negative=['man']
print("\nAnalogy: king - man + woman = ?")
result = model.most_similar(positive=['king', 'woman'], negative=['man'], topn=1)
print(f"Result: {result[0][0]}")