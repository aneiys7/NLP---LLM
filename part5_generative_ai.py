"""

       PART 5: Generative AI & LLMs                         
 Task 10: LLM Capabilities  (Ollama)         
 Task 11: Prompt Engineering                                 

  Uses Ollama (https://ollama.com) 
  Models: llama3, mistral, gemma                  


"""
import requests
import json

def ask_ollama(prompt):
    url = "http://localhost:11434/api/generate"
    data = {
        "model": "llama3",
        "prompt": prompt,
        "stream": False
    }
    
    
    response = requests.post(url, json=data, timeout=60)
    result = response.json()
    
    # Debug: If 'response' is missing, show us the whole message
    if 'response' not in result:
        print(f"ERROR from Ollama: {result}")
        return "Error occurred"
        
    return result['response']

# TASK 10: SUMMARIZATION
review = "The 2 batteries lasted 5 hours! It's amazing and highly recommended."
summary_prompt = f"Summarize this review in 5 words: {review}"
print(f"Summary: {ask_ollama(summary_prompt)}")

# TASK 11: PROMPT ENGINEERING (CLASSIFICATION) 
# Testing a "Zero-Shot" prompt as required by Part 5
class_prompt = f"Classify this review as Positive or Negative. Only give the label: '{review}'"
print(f"Sentiment: {ask_ollama(class_prompt)}")