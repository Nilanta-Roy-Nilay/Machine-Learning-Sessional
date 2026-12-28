import os
import pandas as pd
import chromadb
from sentence_transformers import SentenceTransformer
from tqdm import tqdm

# Replace with "data/arxiv_data.csv" after downloading the full Kaggle dataset
DATA_PATH = "data/sample_arxiv_ml.csv"
CHROMA_DIR = "./chroma_db"
COLLECTION_NAME = "arxiv_ml_papers"
EMBED_MODEL_NAME = "all-MiniLM-L6-v2"


def chunk_text(text: str, chunk_size: int = 250, overlap: int = 40) -> list[str]:
    words = text.split()
    if len(words) <= chunk_size:
        return [text]
    chunks = []
    step = max(1, chunk_size - overlap)
    for i in range(0, len(words), step):
        chunk = " ".join(words[i : i + chunk_size])
        chunks.append(chunk)
        if i + chunk_size >= len(words):
            break
    return chunks


def main():
    if not os.path.exists(DATA_PATH):
        raise FileNotFoundError(f"Dataset not found at {DATA_PATH}")

    print(f"Loading dataset from {DATA_PATH}...")
    df = pd.read_csv(DATA_PATH)

    # Filter Machine Learning / NLP / AI papers and cap to 2,000 rows for fast local indexing
    ml_df = df[df["categories"].str.contains("cs.LG|cs.CL|cs.AI", na=False)].head(2000).copy()
    ml_df.dropna(subset=["title", "abstract"], inplace=True)
    print(f"Filtered {len(ml_df)} ML/NLP papers.")

    print(f"Loading embedding model ({EMBED_MODEL_NAME})...")
    embed_model = SentenceTransformer(EMBED_MODEL_NAME)

    client = chromadb.PersistentClient(path=CHROMA_DIR)
    # Reset collection on re-ingest so duplicate IDs do not conflict
    try:
        client.delete_collection(name=COLLECTION_NAME)
    except Exception:
        pass

    collection = client.get_or_create_collection(
        name=COLLECTION_NAME,
        metadata={"hnsw:space": "cosine"},
    )

    documents, metadatas, ids = [], [], []
    for idx, row in tqdm(ml_df.iterrows(), total=len(ml_df), desc="Chunking papers"):
        full_text = f"Title: {row['title']}\nAbstract: {row['abstract']}"
        chunks = chunk_text(full_text, chunk_size=250, overlap=40)
        for c_idx, chunk in enumerate(chunks):
            documents.append(chunk)
            metadatas.append(
                {
                    "paper_id": str(row.get("id", idx)),
                    "title": str(row["title"])[:200],
                    "category": str(row["categories"]),
                }
            )
            ids.append(f"doc_{idx}_chunk_{c_idx}")

    batch_size = 128
    for i in tqdm(range(0, len(documents), batch_size), desc="Indexing into ChromaDB"):
        batch_docs = documents[i : i + batch_size]
        batch_embeddings = embed_model.encode(batch_docs).tolist()
        collection.add(
            documents=batch_docs,
            embeddings=batch_embeddings,
            metadatas=metadatas[i : i + batch_size],
            ids=ids[i : i + batch_size],
        )

    print(f"Success! Indexed {len(documents)} chunks from {len(ml_df)} papers into '{CHROMA_DIR}'.")


if __name__ == "__main__":
    main()
