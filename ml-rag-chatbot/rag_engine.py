import os
import chromadb
from dotenv import load_dotenv
from sentence_transformers import SentenceTransformer
from groq import Groq

load_dotenv(override=True)

CHROMA_DIR = "./chroma_db"
COLLECTION_NAME = "arxiv_ml_papers"
EMBED_MODEL_NAME = "all-MiniLM-L6-v2"
LLM_MODEL_NAME = "openai/gpt-oss-20b"

embed_model = SentenceTransformer(EMBED_MODEL_NAME)
client = chromadb.PersistentClient(path=CHROMA_DIR)
collection = client.get_collection(name=COLLECTION_NAME)


def _get_llm_client() -> Groq:
    api_key = os.environ.get("GROQ_API_KEY")
    if not api_key:
        raise ValueError(
            "GROQ_API_KEY is not set. Create a .env file from .env.example and add your key."
        )
    return Groq(api_key=api_key)


def retrieve(query: str, top_k: int = 4, category_filter: str | None = None) -> dict:
    query_emb = embed_model.encode([query]).tolist()
    where_clause = {"category": {"$contains": category_filter}} if category_filter else None

    return collection.query(
        query_embeddings=query_emb,
        n_results=top_k,
        where=where_clause,
    )


def generate_answer(query: str, top_k: int = 4, category_filter: str | None = None) -> dict:
    retrieved = retrieve(query, top_k=top_k, category_filter=category_filter)
    docs = retrieved["documents"][0]
    metas = retrieved["metadatas"][0]
    distances = retrieved["distances"][0]

    # Guardrail against out-of-scope queries (cosine distance > 0.65 indicates weak match)
    if not docs or min(distances) > 0.65:
        return {
            "answer": "I could not find relevant information in the indexed ML papers to answer this question.",
            "sources": [],
            "distances": distances,
        }

    context_blocks = []
    for i, (doc, meta) in enumerate(zip(docs, metas), 1):
        context_blocks.append(f"[Source {i}: {meta['title']}]\n{doc}")
    context_str = "\n\n".join(context_blocks)

    system_prompt = (
        "You are an academic Machine Learning research assistant. "
        "Answer the user's question ONLY using the provided context sources. "
        "Cite sources inline like [Source 1]. If the answer is not in the context, "
        "say 'I do not have enough information in the provided papers.'"
    )

    llm_client = _get_llm_client()
    response = llm_client.chat.completions.create(
        model=LLM_MODEL_NAME,
        temperature=0.1,
        messages=[
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": f"Context:\n{context_str}\n\nQuestion: {query}"},
        ],
    )

    return {
        "answer": response.choices[0].message.content,
        "sources": metas,
        "distances": distances,
    }


if __name__ == "__main__":
    sample_q = "How does the Transformer architecture replace recurrence and convolutions?"
    print("Query:", sample_q)
    res = generate_answer(sample_q, top_k=3)
    print("\nAnswer:\n", res["answer"])
    print("\nSources:", [s["title"] for s in res["sources"]])
