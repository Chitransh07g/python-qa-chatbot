import json
import re

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

THRESHOLDS = {"en": 0.5, "hinglish": 0.5, "hi": 0.6}

LANGS = {"1": "en", "2": "hi", "3": "hinglish"}

MSG = {
    "en": {
        "ready": "Python Chatbot ready! Ask your question (type 'exit' to quit).",
        "you": "You",
        "bot": "Bot",
        "unknown": "Sorry, I don't know the answer to that. Please ask another Python question.",
        "bye": "Bye!",
    },
    "hi": {
        "ready": "पायथन चैटबॉट तैयार है! अपना सवाल पूछें (बंद करने के लिए 'exit' लिखें)।",
        "you": "आप",
        "bot": "बॉट",
        "unknown": "माफ़ कीजिए, मुझे इसका उत्तर नहीं पता। कृपया पायथन का कोई और सवाल पूछें।",
        "bye": "अलविदा!",
    },
    "hinglish": {
        "ready": "Python Chatbot ready hai! Sawal poochho ('exit' likho band karne ke liye).",
        "you": "You",
        "bot": "Bot",
        "unknown": "Sorry, mujhe iska answer nahi pata. Python ka koi aur sawal poochho.",
        "bye": "Bye!",
    },
}


STOPWORDS = {
    "what", "is", "a", "an", "the", "in", "how", "do", "you", "does", "are", "to", "of",
    "kya", "hai", "h", "hota", "hoti", "hote", "hain", "kaise", "karte", "kare", "karu",
    "ka", "ki", "ke", "me", "mein", "se", "aur", "banate", "batao", "bataiye",
    "क्या", "है", "हैं", "कैसा", "कैसी", "बनाते", "बनता", "करता", "होता", "होती", "होते", "कैसे", "करें", "करते", "में", "का", "की", "के", "और", "से",
}


def clean(text):
    text = text.lower()
    text = re.sub(r"[^\w\s]", " ", text)
    words = [w for w in text.split() if w not in STOPWORDS]
    return " ".join(words) if words else text


def load_kb(path="knowledge_base.json"):
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def build_model(kb):
    texts = []
    owners = []
    for idx, item in enumerate(kb):
        for q in item["questions"]:
            texts.append(clean(q))
            owners.append(idx)
    vectorizer = TfidfVectorizer(analyzer="char_wb", ngram_range=(2, 4))
    matrix = vectorizer.fit_transform(texts)
    return vectorizer, matrix, owners


def get_answer(user_q, kb, vectorizer, matrix, owners, lang):
    user_vec = vectorizer.transform([clean(user_q)])
    scores = cosine_similarity(user_vec, matrix)[0]
    best = scores.argmax()
    if scores[best] < THRESHOLDS[lang]:
        return MSG[lang]["unknown"]
    return kb[owners[best]]["answer"][lang]


def choose_language():
    print("Choose your language / अपनी भाषा चुनें:")
    print("1. English")
    print("2. हिंदी (Hindi)")
    print("3. Hinglish")
    while True:
        choice = input("Enter 1, 2 or 3: ").strip()
        if choice in LANGS:
            return LANGS[choice]
        print("Invalid choice. Please enter 1, 2 or 3.")


def main():
    kb = load_kb()
    vectorizer, matrix, owners = build_model(kb)
    lang = choose_language()
    msg = MSG[lang]
    print("\n" + msg["ready"])
    while True:
        user_q = input("\n" + msg["you"] + ": ").strip()
        if user_q.lower() == "exit":
            print(msg["bot"] + ":", msg["bye"])
            break
        if not user_q:
            continue
        print(msg["bot"] + ":", get_answer(user_q, kb, vectorizer, matrix, owners, lang))


if __name__ == "__main__":
    main()