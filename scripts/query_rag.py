import os
import faiss
import pickle
import requests
import numpy as np
from sentence_transformers import SentenceTransformer
from dotenv import load_dotenv

# Получаем абсолютный путь к директории скрипта
script_dir = os.path.dirname(os.path.abspath(__file__))

# Загружаем переменные окружения
load_dotenv()
HF_API_KEY = os.getenv("HUGGINGFACE_API_KEY")

# Загружаем FAISS-индекс с использованием абсолютных путей
embeddings_path = os.path.join(script_dir, "..", "data", "embeddings.pkl")
with open(embeddings_path, "rb") as f:
    data, embeddings = pickle.load(f)

model = SentenceTransformer("sentence-transformers/all-MiniLM-L6-v2")

# Загружаем индекс с использованием абсолютного пути
index_path = os.path.join(script_dir, "..", "faiss_index", "faiss_index.bin")
index = faiss.read_index(index_path)

# ...остальной код без изменений...
def search(query, top_k=3):
    query_embedding = model.encode([query], convert_to_numpy=True)
    _, indices = index.search(np.array(query_embedding), top_k)
    
    results = [data[i]["text"] for i in indices[0]]
    return results

def query_huggingface(prompt):
    headers = {"Authorization": f"Bearer {HF_API_KEY}"}
    payload = {"inputs": prompt}
    
    response = requests.post(
        "https://api-inference.huggingface.co/models/mistralai/Mistral-7B-Instruct-v0.3",
        headers=headers,
        json=payload
    )
    return response.json()

# Запрос с RAG
query = "Расскажи про Canfly Kristina"
retrieved_docs = search(query)
context = " ".join(retrieved_docs)
final_prompt = f"Вопрос: {query}\nКонтекст: {context}\nОтвет:"

# Запрос в Hugging Face
response = query_huggingface(final_prompt)
print("🤖 Ответ:", response)