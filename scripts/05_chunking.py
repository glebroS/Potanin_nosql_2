# scripts/05_chunking.py
import os
import re
import numpy as np
import pandas as pd
from tqdm import tqdm
from dotenv import load_dotenv
from pinecone import Pinecone, ServerlessSpec
from sentence_transformers import SentenceTransformer

load_dotenv()

MODEL_NAME = "allenai/specter2_base"
VECTOR_DIM = 768
BATCH_SIZE = 100

INDEX_FIXED = "arxiv-chunks-fixed"
INDEX_SEMANTIC = "arxiv-chunks-semantic"

def fixed_size_chunking(text, chunk_size=30, overlap=10):
    words = text.split()
    chunks = []
    if not words:
        return chunks
    i = 0
    while i < len(words):
        chunk_words = words[i:i+chunk_size]
        chunks.append(" ".join(chunk_words))
        # Рухаємося вперед на (chunk_size - overlap)
        i += (chunk_size - overlap)
        if chunk_size <= overlap:
            break
    return chunks

def semantic_chunking(text, max_words=45):
    # Розбиваємо текст на речення
    sentences = re.split(r'(?<=[.!?])\s+', text)
    chunks = []
    current_chunk = []
    current_word_count = 0
    
    for sentence in sentences:
        sentence = sentence.strip()
        if not sentence:
            continue
        sentence_words = sentence.split()
        sentence_word_count = len(sentence_words)
        
        # Якщо додавання речення перевищує ліміт слів
        if current_word_count + sentence_word_count > max_words and current_chunk:
            chunks.append(" ".join(current_chunk))
            current_chunk = [sentence]
            current_word_count = sentence_word_count
        else:
            current_chunk.append(sentence)
            current_word_count += sentence_word_count
            
    if current_chunk:
        chunks.append(" ".join(current_chunk))
        
    return chunks

def create_index_if_not_exists(pc, name):
    existing = [idx.name for idx in pc.list_indexes()]
    if name not in existing:
        print(f"Створення індексу {name}...")
        pc.create_index(
            name=name,
            dimension=VECTOR_DIM,
            metric="dotproduct",
            spec=ServerlessSpec(
                cloud="aws",
                region="us-east-1"
            )
        )
        print(f"Індекс {name} створено.")
    else:
        print(f"Індекс {name} вже існує.")

def upload_chunks(index_client, chunks_data):
    total = len(chunks_data)
    for i in tqdm(range(0, total, BATCH_SIZE), desc="Завантаження чанків"):
        batch = chunks_data[i:i+BATCH_SIZE]
        index_client.upsert(vectors=batch)

def print_search_results(results, title_text):
    print(f"\n================ {title_text} ================")
    for idx, match in enumerate(results["matches"]):
        meta = match.get("metadata", {})
        score = match.get("score")
        print(f"{idx + 1}. Paper ID: {meta.get('arxiv_id')} | Score: {score:.4f}")
        print(f"   Paper Title: {meta.get('title')}")
        print(f"   Chunk #{meta.get('chunk_idx')} | Year: {meta.get('year')} | Category: {meta.get('category')}")
        print(f"   Text: {meta.get('text')}")
        print("-" * 50)

def main():
    # Ініціалізація
    api_key = os.environ.get("PINECONE_API_KEY")
    pc = Pinecone(api_key=api_key)
    
    print(f"Завантаження моделі {MODEL_NAME}...")
    model = SentenceTransformer(MODEL_NAME)
    
    # Створюємо індекси в Pinecone
    create_index_if_not_exists(pc, INDEX_FIXED)
    create_index_if_not_exists(pc, INDEX_SEMANTIC)
    
    index_fixed = pc.Index(INDEX_FIXED)
    index_semantic = pc.Index(INDEX_SEMANTIC)

    # 1. Завантаження локального датасету та вибір 30 статей із найдовшими анотаціями
    print("Завантаження датасету для чанкінгу...")
    df = pd.read_parquet("data/arxiv_subset.parquet")
    df["abstract_len"] = df["abstract"].apply(lambda x: len(str(x)))
    df_longest = df.sort_values(by="abstract_len", ascending=False).head(30).reset_index(drop=True)
    
    print(f"Вибрано 30 статей з найдовшими анотаціями (довжина від {df_longest['abstract_len'].min()} до {df_longest['abstract_len'].max()} символів).")

    # 2. Розбиття на чанки та генерація ембеддингів
    fixed_upsert_data = []
    semantic_upsert_data = []
    
    print("Генерація чанків та їх ембеддингів...")
    for idx, row in df_longest.iterrows():
        arxiv_id = str(row["id"])
        title = str(row["title"])
        abstract = str(row["abstract"])
        year = int(row["year"])
        category = str(row["category"])
        
        # Стратегія 1: Fixed-size
        fixed_chunks = fixed_size_chunking(abstract, chunk_size=30, overlap=10)
        for c_idx, chunk_text in enumerate(fixed_chunks):
            # Модель SPECTER2 очікує формат title + " [SEP] " + text для контексту
            combined_text = f"{title} [SEP] {chunk_text}"
            embedding = model.encode(combined_text, normalize_embeddings=True).tolist()
            
            fixed_upsert_data.append({
                "id": f"chunk_fixed_{idx}_{c_idx}",
                "values": embedding,
                "metadata": {
                    "arxiv_id": arxiv_id,
                    "title": title,
                    "text": chunk_text,
                    "chunk_idx": c_idx,
                    "year": year,
                    "category": category
                }
            })
            
        # Стратегія 2: Semantic
        semantic_chunks = semantic_chunking(abstract, max_words=45)
        for c_idx, chunk_text in enumerate(semantic_chunks):
            combined_text = f"{title} [SEP] {chunk_text}"
            embedding = model.encode(combined_text, normalize_embeddings=True).tolist()
            
            semantic_upsert_data.append({
                "id": f"chunk_semantic_{idx}_{c_idx}",
                "values": embedding,
                "metadata": {
                    "arxiv_id": arxiv_id,
                    "title": title,
                    "text": chunk_text,
                    "chunk_idx": c_idx,
                    "year": year,
                    "category": category
                }
            })
            
    print(f"Створено чанків: Fixed-size = {len(fixed_upsert_data)}, Semantic = {len(semantic_upsert_data)}")

    # 5. Завантаження чанків в Pinecone
    print("Завантаження чанків fixed-size в Pinecone...")
    upload_chunks(index_fixed, fixed_upsert_data)
    
    print("Завантаження чанків semantic в Pinecone...")
    upload_chunks(index_semantic, semantic_upsert_data)

    # 6. Пошук по чанках
    test_queries = [
        "statistical learning theory and classification bounds",
        "quantum systems and field theories"
    ]
    
    for query in test_queries:
        print(f"\n======================================")
        print(f"Пошук для запиту: '{query}'")
        print(f"======================================")
        
        # Кодування запиту
        query_vector = model.encode(query, normalize_embeddings=True).tolist()
        
        # Пошук у fixed-size індексі
        res_fixed = index_fixed.query(
            vector=query_vector,
            top_k=5,
            include_metadata=True
        )
        print_search_results(res_fixed, f"Fixed-size Chunking Пошук: '{query}'")
        
        # Пошук у semantic індексі
        res_semantic = index_semantic.query(
            vector=query_vector,
            top_k=5,
            include_metadata=True
        )
        print_search_results(res_semantic, f"Semantic Chunking Пошук: '{query}'")

if __name__ == "__main__":
    main()
