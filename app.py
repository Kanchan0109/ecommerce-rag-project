import os
import json
import time
from typing import List, Dict, Any
import streamlit as st
import pandas as pd

from rag_pipeline import ProductRAG

# Optional LLM (OpenAI). App works without it.
LLM_PROVIDER = os.getenv("LLM_PROVIDER", "openai")
OPENAI_API_KEY = os.getenv("OPENAI_API_KEY", "")

def llm_generate(prompt: str) -> str:
    # Use OpenAI if key present; else return a rule-based summary.
    if LLM_PROVIDER == "openai" and OPENAI_API_KEY:
        try:
            from openai import OpenAI
            client = OpenAI(api_key=OPENAI_API_KEY)
            resp = client.chat.completions.create(
                model=os.getenv("OPENAI_MODEL","gpt-4o-mini"),
                messages=[{"role":"user","content":prompt}],
                temperature=0.4,
            )
            return resp.choices[0].message.content
        except Exception as e:
            return f"(LLM fallback) {simple_template_summary(prompt)}"
    return simple_template_summary(prompt)

def simple_template_summary(prompt: str) -> str:
    # Very basic fallback that extracts bullet points from context tokens.
    lines = [l.strip() for l in prompt.split("\n") if l.strip()][:20]
    bullets = "\n".join([f"- {l[:180]}" for l in lines if ":" in l or "•" in l or "-" in l])
    return "Here are the key points based on retrieved context:\n" + bullets

st.set_page_config(page_title="E‑commerce RAG Recommender", layout="wide")

st.title("🛍️ E‑commerce Product Recommendation RAG")
st.caption("RAG system combining descriptions, specs, and reviews with personalization & comparison.")

with st.sidebar:
    st.header("User Preferences")
    category = st.selectbox("Preferred Category", ["", "Audio", "Computers", "Wearables", "Cameras"])
    brand = st.selectbox("Preferred Brand", ["", "SonicWave", "TechNest", "HealthLoop", "Photonix"])
    price_min, price_max = st.slider("Price Range (₹)", 0, 100000, (1000, 70000), step=500)
    features_kw = st.text_input("Desired features (comma-separated)", "ANC, battery, lightweight")
    features = [f.strip() for f in features_kw.split(",") if f.strip()]
    st.markdown("---")
    st.subheader("App Settings")
    use_persist = st.checkbox("Use persistent Chroma store", value=True)
    if st.button("Rebuild Index"):
        try:
            import shutil
            if use_persist and os.path.exists("chroma_store"):
                shutil.rmtree("chroma_store")
            st.success("Index cleared. It will rebuild on next query.")
        except Exception as e:
            st.error(str(e))

rag = ProductRAG(data_dir="data", use_persistent=use_persist)
rag.build_or_load()

tab1, tab2, tab3 = st.tabs(["🔎 Search & Recommend", "⚖️ Compare Products", "📊 Inspect Data"])

with tab1:
    st.subheader("Personalized Recommendations")
    query = st.text_input("What are you looking for?", "noise cancelling headphones for office and travel")
    k = st.slider("Retrieve top-k", 3, 15, 8)
    if st.button("Get Recommendations"):
        with st.spinner("Retrieving and personalizing..."):
            retrieved = rag.retrieve(query, k=k)
            prefs = {
                "category": category or None,
                "brand": brand or None,
                "price_min": price_min,
                "price_max": price_max,
                "features": features,
            }
            reranked = rag.personalized_rerank(retrieved, prefs)[:5]
            st.success(f"Top {len(reranked)} recommendations")
            for item in reranked:
                meta = item["metadata"]
                with st.container(border=True):
                    st.markdown(f"**{meta['product_id']} · {meta['brand']} {item['text'].splitlines()[0].replace('Title: ','')}**")
                    st.caption(f"Category: {meta['category']} • Price: ₹{meta['price']} • Rating: {meta['rating']} • Score: {item.get('score',0):.3f}")
                    if st.checkbox(f"Show context for {meta['product_id']}", key=f"ctx_{meta['product_id']}"):
                        st.text(item["text"][:1200])
            # RAG generation summary
            context_blob = "\n\n".join([it["text"] for it in reranked])
            prompt = f"Using the following product context, write a concise recommendation for the user query: '{query}'. Focus on pros/cons and match to the user's preferences.\n\n{context_blob}"
            summary = llm_generate(prompt)
            st.markdown("### Recommendation Summary")
            st.write(summary)

with tab2:
    st.subheader("Compare Products")
    ids = st.multiselect("Pick 2–3 product IDs to compare", ["P001","P002","P003","P004","P005"], default=["P001","P002"])
    if st.button("Build Comparison") and len(ids) >= 2:
        df = rag.build_comparison(ids)
        st.dataframe(df, use_container_width=True)

with tab3:
    st.subheader("Data Preview")
    products = pd.read_csv("data/products.csv")
    reviews = pd.read_csv("data/reviews.csv")
    st.markdown("**Products**")
    st.dataframe(products, use_container_width=True, hide_index=True)
    st.markdown("**Reviews**")
    st.dataframe(reviews, use_container_width=True, hide_index=True)

st.markdown("---")
st.caption("Tip: Set OPENAI_API_KEY as a secret for richer summaries. The system still works without it.")
