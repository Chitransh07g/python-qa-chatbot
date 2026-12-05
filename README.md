# Personal Python Question-Answering Chatbot

A simple chatbot that answers Python programming questions in English, Hindi or Hinglish.

## How it works
1. The user chooses a language (English / Hindi / Hinglish).
2. The user types a question in natural language.
3. The question is cleaned (lowercase, punctuation and filler words removed).
4. It is converted to numbers using TF-IDF (character n-grams, so spelling mistakes are tolerated).
5. Cosine similarity finds the closest question in the knowledge base.
6. If the match is strong enough, the stored answer is shown in the chosen language. Otherwise the bot says it does not know.

## Technologies
- Python 3
- scikit-learn (TF-IDF, cosine similarity)

## Files
- `chatbot.py` - main program
- `knowledge_base.json` - Python questions and answers (3 languages)
- `requirements.txt` - required libraries

## How to run
```
python3 -m venv venv
source venv/bin/activate
pip install -r requirements.txt
python chatbot.py
```

## Example
```
You: differnce between list and touple
Bot: Lists are mutable (can be changed) and use [], tuples are immutable ...
```

## Future improvements
- Add more questions to the knowledge base
- Add a web interface
- Use sentence embeddings for better understanding