"""
Simple evaluation utilities for the RAG pipeline.
Measures retrieval latency and a toy accuracy metric via keyword hits.
"""
import time
from typing import List, Dict
from rag_pipeline import ProductRAG

TESTS = [
    {"query": "best noise cancelling headphones for office", "expect_ids": ["P002"]},
    {"query": "true wireless earbuds for running and gym", "expect_ids": ["P001"]},
    {"query": "light laptop for coding with long battery", "expect_ids": ["P003"]},
    {"query": "smartwatch with GPS and SpO2", "expect_ids": ["P004"]},
    {"query": "mirrorless camera for 4K video and stabilization", "expect_ids": ["P005"]},
]

def run_eval():
    rag = ProductRAG()
    rag.build_or_load()
    latencies = []
    hits = 0
    total = len(TESTS)
    for t in TESTS:
        t0 = time.time()
        res = rag.retrieve(t["query"], k=6)
        t1 = time.time()
        latencies.append(t1-t0)
        ids = [r["metadata"]["product_id"] for r in res if r["metadata"].get("type")=="product"]
        hit = any(eid in ids[:3] for eid in t["expect_ids"])
        hits += 1 if hit else 0
    acc = hits/total
    avg_lat = sum(latencies)/len(latencies)
    return {"retrieval@3_hit_rate": acc, "avg_latency_sec": avg_lat}

if __name__ == "__main__":
    print(run_eval())
