# scripts/06_hybrid_search.py
import os
import re
import math
import numpy as np
import pandas as pd
from dotenv import load_dotenv
from pinecone import Pinecone
from sentence_transformers import SentenceTransformer
from rank_bm25 import BM25Okapi

load_dotenv()

INDEX_NAME = "arxiv-papers"
MODEL_NAME = "allenai/specter2_base"
RRF_K = 60
TOP_K_RERANK = 50  # беремо топ-50 з кожного методу для переранжування через RRF
TOP_K_FINAL = 5

def tokenize(text):
    # Приводимо до нижнього регістру та виділяємо слова
    text = text.lower()
    return re.findall(r'\b\w+\b', text)

def rrf_merge(bm25_ids, vector_ids, k=RRF_K):
    scores = {}
    
    # BM25 ранги (1-indexed)
    for rank, doc_id in enumerate(bm25_ids, start=1):
        scores[doc_id] = scores.get(doc_id, 0.0) + 1.0 / (k + rank)
        
    # Векторні ранги (1-indexed)
    for rank, doc_id in enumerate(vector_ids, start=1):
        scores[doc_id] = scores.get(doc_id, 0.0) + 1.0 / (k + rank)
        
    # Сортування за скором RRF за спаданням
    sorted_scores = sorted(scores.items(), key=lambda x: x[1], reverse=True)
    return sorted_scores

def print_result_table(df, ids_with_scores, title_text, is_rrf=False):
    print(f"\n--- {title_text} ---")
    for idx, item in enumerate(ids_with_scores[:TOP_K_FINAL]):
        if isinstance(item, tuple):
            doc_id, score = item
        else:
            doc_id, score = item, None
            
        row_idx = int(doc_id.replace("paper_", ""))
        row = df.iloc[row_idx]
        
        score_str = f" | RRF Score: {score:.5f}" if is_rrf else (f" | Score: {score:.4f}" if score is not None else "")
        print(f"{idx+1}. ID: {row['id']} (local_{row_idx}){score_str}")
        print(f"   Title: {row['title']}")
        print(f"   Authors: {row['authors']}")
        print(f"   Category: {row['category']} | Year: {row['year']}")
        print(f"   Abstract: {row['abstract'][:150]}...")
        print("-" * 50)

def main():
    # 1. Завантаження датасету
    print("Завантаження датасету...")
    df = pd.read_parquet("data/arxiv_subset.parquet").reset_index(drop=True)
    
    # Побудова локального BM25-індексу
    print("Побудова локального BM25-індексу...")
    corpus_tokens = []
    for _, row in df.iterrows():
        # Об'єднуємо заголовок та анотацію
        text = f"{row['title']} {row['abstract']}"
        corpus_tokens.append(tokenize(text))
        
    bm25 = BM25Okapi(corpus_tokens)
    print("BM25-індекс побудовано успішно.")

    # 2. Підключення до Pinecone та завантаження моделі
    api_key = os.environ.get("PINECONE_API_KEY")
    pc = Pinecone(api_key=api_key)
    index = pc.Index(INDEX_NAME)
    
    print(f"Завантаження моделі {MODEL_NAME}...")
    model = SentenceTransformer(MODEL_NAME)

    # 3. Тестові запити
    test_queries = [
        "BERT fine-tuning",
        "Yann LeCun convolutional networks",
        "making computers understand human emotions from text"
    ]

    for q_idx, query in enumerate(test_queries):
        print(f"\n======================================================================")
        print(f"ЗАПИТ #{q_idx+1}: '{query}'")
        print(f"======================================================================")
        
        # --- A. ПОШУК BM25 ---
        query_tokens = tokenize(query)
        bm25_scores = bm25.get_scores(query_tokens)
        
        # Топ-50 для RRF
        bm25_top_idx = np.argsort(bm25_scores)[::-1][:TOP_K_RERANK]
        bm25_top_ids = [f"paper_{i}" for i in bm25_top_idx]
        bm25_top_scores = bm25_scores[bm25_top_idx]
        bm25_results_with_scores = [(bm25_top_ids[i], bm25_top_scores[i]) for i in range(len(bm25_top_ids))]
        
        print_result_table(df, bm25_results_with_scores, "Топ-5 BM25")

        # --- B. ВЕКТОРНИЙ ПОШУК (Pinecone) ---
        query_vector = model.encode(query, normalize_embeddings=True).tolist()
        vec_res = index.query(
            vector=query_vector,
            top_k=TOP_K_RERANK,
            include_metadata=False
        )
        
        vector_top_ids = [match['id'] for match in vec_res['matches']]
        vector_top_scores = [match['score'] for match in vec_res['matches']]
        vector_results_with_scores = [(vector_top_ids[i], vector_top_scores[i]) for i in range(len(vector_top_ids))]
        
        print_result_table(df, vector_results_with_scores, "Топ-5 Векторний Пошук (Pinecone)")

        # --- C. ГІБРИДНИЙ ПОШУК (BM25 + Векторний через RRF) ---
        rrf_scores = rrf_merge(bm25_top_ids, vector_top_ids, k=RRF_K)
        
        print_result_table(df, rrf_scores, "Топ-5 Гібридний Пошук з RRF", is_rrf=True)

if __name__ == "__main__":
    main()
