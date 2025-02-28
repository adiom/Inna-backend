import faiss
import pickle
import numpy as np
from sentence_transformers import SentenceTransformer
import os

# Получаем абсолютный путь к директории скрипта
script_dir = os.path.dirname(os.path.abspath(__file__))

# Загружаем эмбеддинги
embeddings_path = os.path.join(script_dir, "..", "data", "embeddings.pkl")
with open(embeddings_path, "rb") as f:
    data, embeddings = pickle.load(f)
    
model = SentenceTransformer("sentence-transformers/all-MiniLM-L6-v2")

# Используем абсолютный путь для загрузки индекса
index_path = os.path.join(script_dir, "..", "faiss_index", "faiss_index.bin")
index = faiss.read_index(index_path)

def search(query, top_k=3):
    query_embedding = model.encode([query], convert_to_numpy=True)
    _, indices = index.search(np.array(query_embedding), top_k)
    
    results = [data[i]["text"] for i in indices[0]]
    return results

# Пример запроса
query = "Как работает Canfly Kristina?"
results = search(query)
print("🔍 Найденные результаты:", results)