# 🧠 NLP & LLM Project

A comprehensive NLP pipeline covering text processing, vectorization, embeddings, language models, generative AI, and classification.

## 📁 Project Structure

```
nlp_llm_project/
│
├── data/                          # Dataset storage
│   └── reviews.csv                # Auto-downloaded IMDB dataset
│
├── outputs/                       # Generated plots, results, models
│
├── part1_text_processing.py       # Tasks 1–3: Cleaning, Tokenization, Stemming
├── part2_text_representation.py   # Tasks 4–5: N-grams, BoW, TF-IDF
├── part3_word_embeddings.py       # Task 6: Word2Vec Embeddings
├── part4_language_models.py       # Tasks 8–9: N-gram LM + Mini LLM Design
├── part5_generative_ai.py         # Tasks 10–11: LLM Capabilities + Prompting
├── part6_classification.py        # Task 12: Discriminative vs Generative
├── run_all.py                     # 🚀 Run entire project end-to-end
├── requirements.txt
└── README.md
```

## ⚙️ Setup

```bash
# 1. Create virtual environment
python -m venv venv
source venv/bin/activate       # Linux/Mac
venv\Scripts\activate          # Windows

# 2. Install dependencies
pip install -r requirements.txt

# 3. Download NLTK data (auto-handled in scripts)
```

## 🚀 Run

```bash
# Run everything at once
python run_all.py

# Or run individual parts
python part1_text_processing.py
python part2_text_representation.py
python part3_word_embeddings.py
python part4_language_models.py
python part5_generative_ai.py
python part6_classification.py
```

## 📊 Parts Overview

| Part | Tasks | Description |
|------|-------|-------------|
| 1 | 1–3 | Text Cleaning, Tokenization, Stemming vs Lemmatization |
| 2 | 4–5 | N-grams, Bag of Words, TF-IDF |
| 3 | 6 | Word2Vec Embeddings & Analogies |
| 4 | 8–9 | N-gram Language Model + Mini LLM Design |
| 5 | 10–11 | LLM Capabilities + Prompt Engineering |
| 6 | 12 | Logistic Regression vs Naive Bayes vs LLM |

## 📌 Dataset
Uses the **IMDB Movie Reviews** dataset (downloaded automatically via `datasets` library — 50,000 reviews).

## 🔑 LLM API (Task 10–11)
For the LLM comparison tasks, the project uses the **Anthropic Claude API**.  
Set your key in the environment:
```bash
export ANTHROPIC_API_KEY="your-key-here"
```
Or the script will gracefully skip and show conceptual output.
