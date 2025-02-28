import json
import torch
import pickle
import numpy as np
from sentence_transformers import SentenceTransformer

import os

# Получаем абсолютный путь к директории скрипта
script_dir = os.path.dirname(os.path.abspath(__file__))
# Строим путь к файлу данных
data_path = os.path.join(script_dir, "..", "data", "data.json")

# Загружаем данные
with open(data_path, "r", encoding="utf-8") as f:
    data = json.load(f)

# Используем модель для эмбеддингов
model = SentenceTransformer("sentence-transformers/all-MiniLM-L6-v2")

texts = [item["text"] for item in data]
embeddings = model.encode(texts, convert_to_numpy=True)

# Строим путь для сохранения эмбеддингов
embeddings_path = os.path.join(script_dir, "..", "data", "embeddings.pkl")

# Сохраняем эмбеддинги
with open(embeddings_path, "wb") as f:
    pickle.dump((data, embeddings), f)

print("Эмбеддинги успешно сохранены!")
