# scripts/03_load_to_pinecone.py
import os
import numpy as np
import pandas as pd
from tqdm import tqdm
from dotenv import load_dotenv
from pinecone import Pinecone, ServerlessSpec

load_dotenv()

INPUT_PARQUET = "data/arxiv_subset.parquet"
INPUT_EMBEDDINGS = "embeddings/embeddings.npy"
INDEX_NAME = "arxiv-papers"
VECTOR_DIM = 768
BATCH_SIZE = 200   # Pinecone рекомендує батчі до 200 векторів

def main():
    # 1. Ініціалізація клієнта
    api_key = os.environ.get("PINECONE_API_KEY")
    if not api_key:
        raise ValueError("PINECONE_API_KEY не знайдено в оточенні!")
    
    pc = Pinecone(api_key=api_key)

    # Створюємо індекс (якщо не існує)
    print(f"Перевірка наявності індексу '{INDEX_NAME}'...")
    existing_indexes = [idx.name for idx in pc.list_indexes()]
    
    if INDEX_NAME not in existing_indexes:
        print(f"Створення нового індексу '{INDEX_NAME}'...")
        pc.create_index(
            name=INDEX_NAME,
            dimension=VECTOR_DIM,
            metric="dotproduct",  # оскільки ембеддинги нормалізовані
            spec=ServerlessSpec(
                cloud="aws",
                region="us-east-1"
            )
        )
        print("Індекс створено успішно.")
    else:
        print(f"Індекс '{INDEX_NAME}' вже існує.")

    # Підключення до індексу
    index = pc.Index(INDEX_NAME)

    # 2. Завантаження локальних даних
    print(f"Завантаження Parquet-файлу з {INPUT_PARQUET}...")
    df = pd.read_parquet(INPUT_PARQUET)
    
    print(f"Завантаження векторів з {INPUT_EMBEDDINGS}...")
    embeddings = np.load(INPUT_EMBEDDINGS)
    
    if len(df) != len(embeddings):
        raise ValueError(f"Невідповідність розмірів: рядків у Parquet {len(df)}, векторів {len(embeddings)}")

    # 3. Підготовка даних для завантаження
    print("Підготовка та завантаження векторів у Pinecone...")
    
    # Будемо завантажувати батчами
    total_records = len(df)
    
    for i in tqdm(range(0, total_records, BATCH_SIZE), desc="Завантаження в Pinecone"):
        batch_end = min(i + BATCH_SIZE, total_records)
        
        upsert_data = []
        for idx in range(i, batch_end):
            row = df.iloc[idx]
            vector = embeddings[idx].tolist()
            
            # Обрізання метаданих згідно з вимогами завдання
            abstract_trimmed = str(row['abstract'])[:500]
            authors_trimmed = str(row['authors'])[:200]
            
            metadata = {
                "arxiv_id": str(row['id']),
                "title": str(row['title']),
                "abstract": abstract_trimmed,
                "authors": authors_trimmed,
                "year": int(row['year']),
                "category": str(row['category'])
            }
            
            # Унікальний id вигляду "paper_<номер>"
            upsert_data.append({
                "id": f"paper_{idx}",
                "values": vector,
                "metadata": metadata
            })
            
        # 4. Завантаження батчу
        index.upsert(vectors=upsert_data)

    # 5. Отримання та вивід інформації про індекс
    print("\nОновлення інформації про індекс...")
    stats = index.describe_index_stats()
    print(f"Загальна кількість векторів в індексі: {stats['total_vector_count']}")

if __name__ == "__main__":
    main()
