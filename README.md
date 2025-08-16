# 🛍️ E‑commerce Product Recommendation RAG

A Retrieval‑Augmented Generation (RAG) demo for an e‑commerce setting that integrates **product descriptions, specs, and user reviews** to deliver **personalized recommendations** and **detailed comparisons**. Includes **sentiment analysis** on reviews and a simple **preference learning/reranking** layer.

## ✨ Features
- Multi‑source product data (descriptions, specs, reviews)
- Vector search over chunked product and review documents using **ChromaDB**
- **Personalized reranking** by category, brand, price range, and feature keywords
- **Review sentiment** scoring to boost positively‑perceived products
- **RAG generation** summary (OpenAI optional; falls back to a templated summary)
- **Product comparison** table expanding specs JSON into columns
- Basic **evaluation**: retrieval@3 hit‑rate and avg latency

## 🧱 Tech Stack
- Embeddings: `sentence-transformers/all-MiniLM-L6-v2`
- Vector DB: **ChromaDB**
- Frontend: **Streamlit**
- Sentiment: `distilbert-base-uncased-finetuned-sst-2-english` (HF Transformers)
- Optional LLM: OpenAI (`gpt-4o-mini` by default)

## 📦 Project Structure
```
ecommerce_rag_project/
├── app.py
├── rag_pipeline.py
├── utils/
│   └── eval_rag.py
├── data/
│   ├── products.csv
│   └── reviews.csv
├── requirements.txt
└── README.md
```

## 🚀 Quickstart (Local)
```bash
pip install -r requirements.txt
# optional for richer summaries
export OPENAI_API_KEY=YOUR_KEY

streamlit run app.py
```
Open the URL shown by Streamlit in your browser.

## 🧪 Evaluate
```bash
python -m utils.eval_rag
# -> prints retrieval@3_hit_rate and avg_latency_sec
```

## ☁️ Deploy to HuggingFace Spaces
1. Create a new **Streamlit** Space.
2. Upload all files from this repo.
3. In **Secrets**, add `OPENAI_API_KEY` (optional).
4. Set **Hardware** to a small CPU instance (or upgrade for faster embeddings).

## 🔧 Customization
- Add your own products to `data/products.csv` and reviews in `data/reviews.csv`.
- Tweak reranking in `ProductRAG.personalized_rerank()`.
- Change the embedding model via env var `EMBED_MODEL` if desired.

## 📈 Metrics & RAGAS
For full RAGAS, add it to `requirements.txt` and build a dataset of query‑context‑answer tuples.
This demo ships with a lightweight `eval_rag.py` to keep things simple within assignment scope.

## 📝 Notes
- The app runs **without** OpenAI; summaries fall back to a simple heuristic.
- For larger datasets, consider **chunking strategies** per data type and adding cross‑encoders for reranking.
- Real‑time updates can be simulated by appending to CSVs and calling “Rebuild Index” in the sidebar.

---

Made for the assignment: *E‑commerce Product Recommendation RAG*.
