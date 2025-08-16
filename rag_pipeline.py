import os
import json
import time
from typing import List, Dict, Any, Tuple
import pandas as pd
import numpy as np

from sentence_transformers import SentenceTransformer
import chromadb
from chromadb.utils import embedding_functions

from transformers import pipeline

DEFAULT_EMBED_MODEL = os.getenv("EMBED_MODEL", "sentence-transformers/all-MiniLM-L6-v2")

class ProductRAG:
    def __init__(self, data_dir: str = "data", persist_dir: str = "chroma_store", use_persistent: bool = True):
        self.data_dir = data_dir
        self.persist_dir = persist_dir
        self.use_persistent = use_persistent
        self.client = chromadb.PersistentClient(path=persist_dir) if use_persistent else chromadb.Client()
        self.model_name = DEFAULT_EMBED_MODEL
        self.embedder = SentenceTransformer(self.model_name)
        self.collection = self._get_or_create_collection("products")
        self.sentiment = pipeline("sentiment-analysis", model=os.getenv("SENTIMENT_MODEL", "distilbert-base-uncased-finetuned-sst-2-english"))
        self._loaded = False

    # -----------------------
    # Data Loading & Indexing
    # -----------------------
    def load_data(self) -> Tuple[pd.DataFrame, pd.DataFrame]:
        products = pd.read_csv(os.path.join(self.data_dir, "products.csv"))
        reviews = pd.read_csv(os.path.join(self.data_dir, "reviews.csv"))
        return products, reviews

    def _to_docs(self, products: pd.DataFrame, reviews: pd.DataFrame) -> List[Dict[str, Any]]:
        docs = []
        for _, row in products.iterrows():
            # Combine description + specs + features
            spec_str = ""
            try:
                spec_obj = json.loads(row.get("specs", "{}"))
                if isinstance(spec_obj, dict):
                    spec_str = "; ".join([f"{k}: {v}" for k, v in spec_obj.items()])
                else:
                    spec_str = str(spec_obj)
            except Exception:
                spec_str = str(row.get("specs", ""))
            base_text = f"Title: {row['title']}\nBrand: {row['brand']}\nCategory: {row['category']}\nPrice: ₹{row['price']}\nRating: {row['rating']}\nSpecs: {spec_str}\nFeatures: {row.get('features','')}\nDescription: {row['description']}"
            docs.append({
                "id": f"{row['product_id']}_main",
                "text": base_text,
                "metadata": {
                    "product_id": row['product_id'],
                    "type": "product",
                    "brand": row['brand'],
                    "category": row['category'],
                    "price": float(row['price']),
                    "rating": float(row['rating'])
                }
            })
        # add review docs
        for _, r in reviews.iterrows():
            rid = f"{r['product_id']}_rev_{_}"
            rtext = f"Review for {r['product_id']}: {r['review_text']} (stars: {r.get('stars', '')})"
            docs.append({
                "id": rid,
                "text": rtext,
                "metadata": {
                    "product_id": r['product_id'],
                    "type": "review",
                    "stars": float(r.get("stars", 0))
                }
            })
        return docs

    def _get_or_create_collection(self, name: str):
        try:
            return self.client.get_collection(name=name)
        except Exception:
            return self.client.create_collection(name=name)

    def build_or_load(self) -> None:
        if self.collection.count() > 0:
            self._loaded = True
            return
        products, reviews = self.load_data()
        docs = self._to_docs(products, reviews)
        embeddings = self.embedder.encode([d["text"] for d in docs], show_progress_bar=True).tolist()
        self.collection.add(
            ids=[d["id"] for d in docs],
            embeddings=embeddings,
            documents=[d["text"] for d in docs],
            metadatas=[d["metadata"] for d in docs],
        )
        self._loaded = True

    # -----------------------
    # Retrieval & Scoring
    # -----------------------
    def retrieve(self, query: str, k: int = 8) -> List[Dict[str, Any]]:
        q_emb = self.embedder.encode([query]).tolist()[0]
        res = self.collection.query(query_embeddings=[q_emb], n_results=k)
        results = []
        for i in range(len(res["ids"][0])):
            results.append({
                "id": res["ids"][0][i],
                "text": res["documents"][0][i],
                "metadata": res["metadatas"][0][i],
                "distance": res["distances"][0][i] if "distances" in res else None
            })
        return results

    def _sentiment_score_for_product(self, product_id: str) -> float:
        # Aggregate sentiment from review documents
        res = self.collection.get(where={"product_id": product_id, "type": "review"})
        if not res or len(res.get("documents", [])) == 0:
            return 0.0
        docs = res["documents"]
        total = 0.0
        cnt = 0
        for t in docs:
            out = self.sentiment(t)[0]
            label = out["label"].lower()
            score = out["score"]
            if "pos" in label:
                total += score
            elif "neg" in label:
                total -= score
            else:
                total += 0.0
            cnt += 1
        return total / max(cnt, 1)

    def personalized_rerank(self, retrieved: List[Dict[str, Any]], user_prefs: Dict[str, Any]) -> List[Dict[str, Any]]:
        # Base score from similarity (inverse distance if available)
        def base_score(item):
            if item["metadata"].get("type") == "review":
                return 0.0
            d = item.get("distance")
            return 1.0 / (1.0 + d) if d is not None else 0.5

        # Preference bonus
        def pref_bonus(item):
            meta = item["metadata"]
            bonus = 0.0
            if meta.get("type") != "product":
                return -1.0  # deprioritize reviews in final list
            if user_prefs.get("category") and meta.get("category") == user_prefs["category"]:
                bonus += 0.3
            if user_prefs.get("brand") and meta.get("brand") == user_prefs["brand"]:
                bonus += 0.2
            # price range
            pmin, pmax = user_prefs.get("price_min", 0), user_prefs.get("price_max", float("inf"))
            price = meta.get("price", 0)
            if pmin <= price <= pmax:
                bonus += 0.3
            # desired features keywords
            features = user_prefs.get("features", [])
            text = item["text"].lower()
            for kw in features:
                if kw.lower() in text:
                    bonus += 0.05
            # sentiment
            s = self._sentiment_score_for_product(meta.get("product_id"))
            bonus += 0.2 * s
            # rating
            rating = meta.get("rating", 0)
            bonus += (rating - 3.5) * 0.05  # small nudge for higher ratings
            return bonus

        scored = []
        for it in retrieved:
            if it["metadata"].get("type") != "product":
                continue
            score = base_score(it) + pref_bonus(it)
            it["score"] = score
            scored.append(it)
        scored.sort(key=lambda x: x["score"], reverse=True)
        return scored

    # -----------------------
    # Comparison builder
    # -----------------------
    def build_comparison(self, product_ids: List[str]) -> pd.DataFrame:
        products, _ = self.load_data()
        df = products[products["product_id"].isin(product_ids)].copy()
        # Expand specs JSON into columns
        spec_cols = set()
        for i, row in df.iterrows():
            try:
                spec = json.loads(row["specs"])
                for k in spec.keys():
                    spec_cols.add(k)
            except Exception:
                pass
        for c in spec_cols:
            df[c] = df["specs"].apply(lambda s: json.loads(s).get(c, "") if isinstance(s, str) else "")
        return df[["product_id","title","brand","category","price","rating","features"] + sorted(list(spec_cols))]
