# scripts/02_embed.py
import os
import numpy as np
import pandas as pd
import torch
from sentence_transformers import SentenceTransformer

INPUT_PARQUET = "data/arxiv_subset.parquet"
OUTPUT_DIR = "embeddings"
OUTPUT_FILE = os.path.join(OUTPUT_DIR, "embeddings.npy")
MODEL_NAME = "allenai/specter2_base"
BATCH_SIZE = 64

def main():
    torch.set_num_threads(4)
    # 1. Завантажити датасет
    print(f"Завантаження датасету з {INPUT_PARQUET}...")
    df = pd.read_parquet(INPUT_PARQUET)
    
    # 2. Підготовка текстів для кодування: title + " [SEP] " + abstract
    print("Підготовка текстів для кодування...")
    texts = []
    for _, row in df.iterrows():
        title = str(row['title']).strip()
        abstract = str(row['abstract']).strip()
        text = f"{title} [SEP] {abstract}"
        texts.append(text)
    
    # 3. Згенерувати ембеддинги за допомогою моделі allenai/specter2_base
    print(f"Завантаження моделі {MODEL_NAME}...")
    model = SentenceTransformer(MODEL_NAME)
    model.max_seq_length = 256
    
    # 4. Закодувати всі тексти з батчевою обробкою, відображенням прогресу та нормалізацією
    print("Генерація ембеддингів (це може зайняти деякий час)...")
    embeddings = model.encode(
        texts,
        batch_size=BATCH_SIZE,
        show_progress_bar=True,
        normalize_embeddings=True
    )
    
    # 5. Вивести інформацію в консоль
    num_texts = len(embeddings)
    dim = embeddings.shape[1]
    first_norm = np.linalg.norm(embeddings[0])
    
    print("\n--- Результати кодування ---")
    print(f"Загальна кількість оброблених текстів: {num_texts}")
    print(f"Розмірність ембеддингів: {dim}")
    print(f"Норма першого ембеддингу: {first_norm:.6f}")
    
    # 6 & 7. Створити директорію і зберегти ембеддинги
    os.makedirs(OUTPUT_DIR, exist_ok=True)
    np.save(OUTPUT_FILE, embeddings)
    print(f"Ембеддинги успішно збережено у {OUTPUT_FILE}")

if __name__ == "__main__":
    main()
