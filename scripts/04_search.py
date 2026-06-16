# scripts/04_search.py
import os
import numpy as np
import pandas as pd
from dotenv import load_dotenv
from pinecone import Pinecone
from sentence_transformers import SentenceTransformer

load_dotenv()

INDEX_NAME = "arxiv-papers"
MODEL_NAME = "allenai/specter2_base"
TOP_K = 5

def print_results(results, title_text):
    print(f"\n================ {title_text} ================")
    for idx, match in enumerate(results):
        meta = match.get("metadata", {})
        score = match.get("score")
        print(f"{idx + 1}. ID: {match['id']} | Score: {score:.4f}")
        print(f"   Title: {meta.get('title')}")
        print(f"   Category: {meta.get('category')} | Year: {meta.get('year')}")
        print(f"   Authors: {meta.get('authors')}")
        print(f"   Abstract: {meta.get('abstract', '')[:150]}...")
        print("-" * 50)

def main():
    # 1. Підключитися до Pinecone та завантажити модель
    api_key = os.environ.get("PINECONE_API_KEY")
    pc = Pinecone(api_key=api_key)
    index = pc.Index(INDEX_NAME)
    
    print(f"Завантаження моделі {MODEL_NAME}...")
    model = SentenceTransformer(MODEL_NAME)
    
    # Завантажуємо parquet локально, щоб підтягувати повні тексти за потреби
    print("Завантаження локального датасету для порівняння...")
    df = pd.read_parquet("data/arxiv_subset.parquet")

    # 2. Функція кодування запиту в ембеддинг
    def encode_query(query_text: str):
        return model.encode(query_text, normalize_embeddings=True).tolist()

    # 3. Чистий семантичний пошук
    query_1 = "teaching machines to recognize objects in pictures"
    print(f"\nВиконання семантичного пошуку для запиту: '{query_1}'...")
    query_vector_1 = encode_query(query_1)
    
    res_1 = index.query(
        vector=query_vector_1,
        top_k=TOP_K,
        include_metadata=True
    )
    print_results(res_1["matches"], f"Чистий семантичний пошук: '{query_1}'")

    # 4. Пошук з фільтрацією
    # Приклад A: статті по reinforcement learning за останні 5 років (>= 2021) і категорія cs.LG
    query_rl = "reinforcement learning"
    query_vector_rl = encode_query(query_rl)
    
    # Оскільки набір даних міг містити інші роки, ми відфільтруємо year >= 2021 та category == "cs.LG"
    print(f"\nВиконання пошуку з фільтрацією (Приклад A: RL, >= 2021, cs.LG)...")
    res_filtered_a = index.query(
        vector=query_vector_rl,
        top_k=TOP_K,
        filter={
            "year": {"$gte": 2021},
            "category": "cs.LG"
        },
        include_metadata=True
    )
    print_results(res_filtered_a["matches"], "Фільтр A (RL, >= 2021, cs.LG)")

    # Приклад B: більш старі статті (до 2015 року), будь-яка категорія
    print(f"\nВиконання пошуку з фільтрацією (Приклад B: RL, < 2015, будь-яка категорія)...")
    res_filtered_b = index.query(
        vector=query_vector_rl,
        top_k=TOP_K,
        filter={
            "year": {"$lt": 2015}
        },
        include_metadata=True
    )
    print_results(res_filtered_b["matches"], "Фільтр B (RL, < 2015, будь-яка категорія)")

    # 5. Порівняння різних метрик схожості на локальних ембеддингах
    print("\nЗавантаження всіх локальних ембеддингів для порівняння метрик...")
    embeddings = np.load("embeddings/embeddings.npy")
    query_vec_local = np.array(query_vector_1)

    # Обчислення метрик
    # Cosine Similarity
    dot_products = np.dot(embeddings, query_vec_local)
    norms = np.linalg.norm(embeddings, axis=1) * np.linalg.norm(query_vec_local)
    cosine_sim = dot_products / norms

    # Dot Product
    dot_prod = np.dot(embeddings, query_vec_local)

    # L2 Distance (Euclidean)
    l2_dist = np.linalg.norm(embeddings - query_vec_local, axis=1)

    # Отримуємо топ-5 для кожної метрики
    # Для схожостей сортуємо за спаданням (найбільші перші)
    top_5_cosine_idx = np.argsort(cosine_sim)[::-1][:TOP_K]
    top_5_dot_idx = np.argsort(dot_prod)[::-1][:TOP_K]
    
    # Для L2 відстані сортуємо за зростанням (найменші перші)
    top_5_l2_idx = np.argsort(l2_dist)[:TOP_K]

    # Виводимо результати
    print("\n================ Порівняння локальних метрик схожості ================")
    
    print("\n--- Топ-5 за Cosine Similarity ---")
    for rank, idx in enumerate(top_5_cosine_idx):
        row = df.iloc[idx]
        print(f"{rank+1}. ID: paper_{idx} | Score: {cosine_sim[idx]:.6f} | Title: {row['title']}")
        
    print("\n--- Топ-5 за Dot Product ---")
    for rank, idx in enumerate(top_5_dot_idx):
        row = df.iloc[idx]
        print(f"{rank+1}. ID: paper_{idx} | Score: {dot_prod[idx]:.6f} | Title: {row['title']}")

    print("\n--- Топ-5 за L2 Distance (Euclidean) ---")
    for rank, idx in enumerate(top_5_l2_idx):
        row = df.iloc[idx]
        print(f"{rank+1}. ID: paper_{idx} | Score (L2 Distance): {l2_dist[idx]:.6f} | Title: {row['title']}")

if __name__ == "__main__":
    main()
