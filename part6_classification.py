"""

       PART 6: Classification                                  
  Task 12: Discriminative (LR/SVM) vs Generative (Naive Bayes) 

"""

import pandas as pd
from sklearn.feature_extraction.text import CountVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.naive_bayes import MultinomialNB
from sklearn.metrics import accuracy_score



reviews = [
    "batteries lasted hours amazing highly recommended", 
    "highly recommended battery life amazing",          
    "the battery is amazing and great",                 
    "product failed quickly terrible battery",          
    "worst purchase ever battery died",                 
    "battery is bad and broke"                          
]
labels = [1, 1, 1, 0, 0, 0] 


vectorizer = CountVectorizer()
bow_matrix = vectorizer.fit_transform(reviews)

model = LogisticRegression()
model.fit(bow_matrix, labels)


test_review = ["battery is amazing"]
test_matrix = vectorizer.transform(test_review)
print(f"New Result: {'Positive' if model.predict(test_matrix)[0] == 1 else 'Negative'}")