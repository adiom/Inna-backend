import pickle
import faiss
import numpy as np
import os

# Получаем абсолютный путь к директории скрипта
script_dir = os.path.dirname(os.path.abspath(__file__))

# Загружаем эмбеддинги
embeddings_path = os.path.join(script_dir, "..", "data", "embeddings.pkl")
with open(embeddings_path, "rb") as f:
    data, embeddings = pickle.load(f)

# Создаём FAISS-индекс
dimension = embeddings.shape[1]  # Размерность эмбеддинга
index = faiss.IndexFlatL2(dimension)  # L2 (евклидово расстояние)
index.add(np.array(embeddings))

# Создаем директорию для индекса если её нет
index_dir = os.path.join(script_dir, "..", "faiss_index")
os.makedirs(index_dir, exist_ok=True)

# Сохраняем индекс
index_path = os.path.join(index_dir, "faiss_index.bin")
faiss.write_index(index, index_path)

print("FAISS-индекс успешно создан и сохранён!")