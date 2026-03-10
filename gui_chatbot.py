import nltk
from nltk.stem import WordNetLemmatizer
import pickle
import numpy as np
import json
import random

from tensorflow.keras.models import load_model

# ==================== Load everything ====================
lemmatizer = WordNetLemmatizer()

model = load_model('chatbot_model.h5')
intents = json.loads(open('intents.json', encoding='utf-8').read())
words = pickle.load(open('words.pkl', 'rb'))
classes = pickle.load(open('classes.pkl', 'rb'))

print("Model, intents, words and classes loaded successfully")

def clean_up_sentence(sentence):
    sentence_words = nltk.word_tokenize(sentence)
    sentence_words = [lemmatizer.lemmatize(word.lower()) for word in sentence_words]
    return sentence_words

def bag_of_words(sentence, show_details=False):
    sentence_words = clean_up_sentence(sentence)
    bag = [0] * len(words)
    for s in sentence_words:
        for i, w in enumerate(words):
            if w == s:
                bag[i] = 1
                if show_details:
                    print(f"found in bag: {w}")
    return np.array(bag)

def predict_class(sentence):
    bow = bag_of_words(sentence)
    res = model.predict(np.array([bow]), verbose=0)[0]
    
    ERROR_THRESHOLD = 0.25
    results = [[i, r] for i, r in enumerate(res) if r > ERROR_THRESHOLD]
    results.sort(key=lambda x: x[1], reverse=True)
    
    return_list = []
    for r in results:
        return_list.append({"intent": classes[r[0]], "probability": str(r[1])})
    
    return return_list

def get_response(intents_list, intents_json):
    if not intents_list:
        return "Sorry, I didn't understand. Can you say it differently?"
    
    tag = intents_list[0]['intent']
    list_of_intents = intents_json['intents']
    for i in list_of_intents:
        if i['tag'] == tag:
            return random.choice(i['responses'])
    return "I don't have an answer for that yet."

# ==================== GUI ====================
import tkinter as tk
from tkinter import END, NORMAL, DISABLED

def send():
    msg = EntryBox.get("1.0", 'end-1c').strip()
    EntryBox.delete("1.0", END)

    if not msg:
        return

    # User message (right-aligned bubble)
    ChatBox.config(state=NORMAL)
    ChatBox.insert(END, f"{msg}\n", "user")
    ChatBox.insert(END, "   \n", "time")  # spacing
    ChatBox.config(state=DISABLED)
    ChatBox.yview(END)

    # Bot response
    ints = predict_class(msg)
    res = get_response(ints, intents)

    ChatBox.config(state=NORMAL)
    ChatBox.insert(END, f"{res}\n", "bot")
    ChatBox.insert(END, "   \n", "time")
    ChatBox.config(state=DISABLED)
    ChatBox.yview(END)

def send_on_enter(event):
    send()
    return "break"  # prevents adding newline in input box

# ==================== Window setup ====================
root = tk.Tk()
root.title("Health Support Chatbot")
root.geometry("480x650")
root.configure(bg="#f0f2f5")
root.resizable(width=False, height=False)

# Chat display
ChatBox = tk.Text(root,
                  bd=0,
                  bg="#ffffff",
                  fg="#333333",
                  font=("Segoe UI", 11),
                  wrap="word",
                  padx=15,
                  pady=10,
                  height=25,
                  width=55)

ChatBox.config(state=DISABLED)

# Scrollbar
scrollbar = tk.Scrollbar(root, command=ChatBox.yview)
ChatBox['yscrollcommand'] = scrollbar.set

# Input frame
input_frame = tk.Frame(root, bg="#f0f2f5")
input_frame.pack(side="bottom", fill="x", padx=12, pady=12)

EntryBox = tk.Text(input_frame,
                   bd=1,
                   relief="solid",
                   bg="#ffffff",
                   fg="#000000",
                   font=("Segoe UI", 11),
                   height=3,
                   width=45,
                   padx=10,
                   pady=8,
                   wrap="word")

SendButton = tk.Button(input_frame,
                       text="Send",
                       font=("Segoe UI", 11, "bold"),
                       bg="#0084ff",
                       fg="white",
                       activebackground="#0066cc",
                       activeforeground="white",
                       bd=0,
                       padx=24,
                       pady=12,
                       command=send)

# Layout
ChatBox.pack(side="top", fill="both", expand=True, padx=10, pady=(10,0))
scrollbar.pack(side="right", fill="y")

input_frame.pack(side="bottom", fill="x")
EntryBox.pack(side="left", fill="x", expand=True, padx=(0,10))
SendButton.pack(side="right")

# Bind Enter key to send
EntryBox.bind("<Return>", send_on_enter)

# Chat bubble styling
ChatBox.tag_configure("user",
                      justify="right",
                      lmargin2=60,
                      rmargin=20,
                      foreground="#ffffff",
                      background="#0084ff",
                      spacing1=6,
                      spacing3=6,
                      lmargin1=120)

ChatBox.tag_configure("bot",
                      justify="left",
                      lmargin1=20,
                      rmargin=60,
                      foreground="#000000",
                      background="#e5e5ea",
                      spacing1=6,
                      spacing3=6)

ChatBox.tag_configure("time",
                      foreground="#aaaaaa",
                      font=("Segoe UI", 8))

# Welcome message
ChatBox.config(state=NORMAL)
ChatBox.insert(END, "Bot: Hi there! How can I help you today?\n\n", "bot")
ChatBox.config(state=DISABLED)
ChatBox.yview(END)

root.mainloop()