# ArXiv ML Research RAG Chatbot

A clean, end-to-end **Retrieval-Augmented Generation (RAG)** project built for a Machine Learning course using ArXiv ML paper abstracts (from Kaggle) or the included sample dataset.

## Project Structure

```text
ml-rag-chatbot/
├── data/
│   └── sample_arxiv_ml.csv     # Ready-to-run sample ML papers (replace with full Kaggle CSV anytime)
├── ingest.py                   # Chunks abstracts, computes embeddings, and indexes into ChromaDB
├── rag_engine.py               # Dense vector retrieval + grounded Groq LLM response with citations
├── evaluate.py                 # Computes Recall@K and MRR on a test query set
├── app.py                      # Streamlit web chat interface with source citations
├── requirements.txt            # Python dependencies
├── .env.example                # Environment variable template
└── README.md
```

## Quick Start (VS Code)

1. **Open the folder in VS Code** and create a virtual environment:
   ```bash
   python -m venv venv
   # Windows:
   venv\Scripts\activate
   # macOS/Linux:
   source venv/bin/activate
   ```

2. **Install dependencies:**
   ```bash
   pip install -r requirements.txt
   ```

3. **Set your Groq API key:**
   - Copy `.env.example` to `.env` and add your free Groq API key from [console.groq.com](https://console.groq.com).

4. **Index the dataset into ChromaDB:**
   ```bash
   python ingest.py
   ```
   *(By default, `ingest.py` uses `data/sample_arxiv_ml.csv` so you can test immediately. To use the full Kaggle dataset, download the ArXiv dataset CSV into `data/arxiv_data.csv` and update `DATA_PATH` in `ingest.py`.)*

5. **Run Retrieval Evaluation (Recall@K & MRR):**
   ```bash
   python evaluate.py
   ```

6. **Launch the Chatbot UI:**
   ```bash
   streamlit run app.py
   ```
