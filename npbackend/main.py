import os
import re
import datetime
import asyncio
from datetime import timedelta
from contextlib import asynccontextmanager

import numpy as np
from fastapi import FastAPI, BackgroundTasks, Query, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from sklearn.cluster import AgglomerativeClustering
from bson import ObjectId
from apscheduler.schedulers.background import BackgroundScheduler

from indic_transliteration import sanscript
from indic_transliteration.sanscript import transliterate

from database import get_db
from ai_engine import NepaliAIEngine
from ingestor import NepaliIngestor

scheduler = BackgroundScheduler()

# --- UTILITY: PHONETIC VARIANTS ---
def generate_phonetic_variants(word: str):
    word = word.lower().strip()
    if not word: return []
    vowel_map = {'a': ['a', 'aa'], 'i': ['i', 'ee', 'y'], 'u': ['u', 'oo'], 'e': ['e', 'ai']}
    variants = {word}
    for char, replacements in vowel_map.items():
        new_variants = set()
        for variant in variants:
            if char in variant:
                for rep in replacements:
                    new_variants.add(variant.replace(char, rep))
        variants.update(new_variants)
    final_set = set()
    for v in variants:
        final_set.add(transliterate(v, sanscript.ITRANS, sanscript.DEVANAGARI))
        final_set.add(v)
    if 'a' in word and 'aa' not in word:
        final_set.add(transliterate(word.replace('a', 'aa'), sanscript.ITRANS, sanscript.DEVANAGARI))
    return list(final_set)

# --- CLUSTERING LOGIC ---
def perform_clustering_logic():
    try:
        db = get_db()
        ai = NepaliAIEngine()
        print("--- 🧩 Starting Clustering Process ---")
        
        # 1. Fetch recent articles that haven't been clustered yet
        recent_time = datetime.datetime.utcnow() - timedelta(days=2)
        articles = list(db.articles.find({"cluster_id": None, "created_at": {"$gte": recent_time}}))
        
        if not articles:
            print("--- ⏭️ No new articles found to cluster. ---")
            return 0

        # 2. Initialize grouped dictionary (CRITICAL FIX)
        grouped = {}

        # 3. Handle Clustering
        if len(articles) < 2:
            # If there's only 1 article, it becomes its own group
            grouped[0] = articles
        else:
            # Multi-article clustering logic
            vectors = np.array([a['embedding'] for a in articles])
            model = AgglomerativeClustering(n_clusters=None, distance_threshold=0.25, metric='cosine', linkage='average')
            labels = model.fit_predict(vectors)
            
            for idx, label in enumerate(labels):
                grouped.setdefault(label, []).append(articles[idx])
        
        clusters_created = 0 
        for group in grouped.values():
            # Generate summary (now with the safety fallback from your AI Engine)
            group_texts = [a.get('content', a.get('title', '')) for a in group]
            summary = ai.summarize_cluster(group_texts)

            cluster_doc = {
                "summary": summary,
                "title": group[0]['title'],
                "category": group[0].get('category', 'general'), 
                "article_count": len(group),
                "image_url": next((a['image_url'] for a in group if a.get('image_url')), None),
                "articles": [{"id": str(a['_id']), "title": a['title'], "url": a.get('url', '#'), "source": a.get('source', 'Online News')} for a in group],
                "created_at": datetime.datetime.utcnow()
            }
            
            res = db.clusters.insert_one(cluster_doc)
            db.articles.update_many(
                {"_id": {"$in": [a['_id'] for a in group]}}, 
                {"$set": {"cluster_id": str(res.inserted_id)}}
            )
            clusters_created += 1

        print(f"--- ✅ Formed {clusters_created} clusters. ---")
        return clusters_created

    except Exception as e:
        print(f"❌ Clustering Error: {e}")
        return 0
# --- HYBRID SEARCH LOGIC ---
async def on_demand_fetch(q: str):
    db = get_db()
    ingestor = NepaliIngestor(db)
    ingestor.fetch_and_process(query=q)
    perform_clustering_logic()

@asynccontextmanager
async def lifespan(app: FastAPI):
    def scheduled_job():
        db = get_db()
        ingestor = NepaliIngestor(db)
        ingestor.fetch_trending_nepal_news()
        perform_clustering_logic()
    scheduler.add_job(scheduled_job, 'interval', minutes=60)
    scheduler.start()
    yield
    scheduler.shutdown()

app = FastAPI(title="Lumina Hybrid Portal", lifespan=lifespan)
app.add_middleware(CORSMiddleware, allow_origins=["*"], allow_methods=["*"], allow_headers=["*"])

@app.get("/search")
async def hybrid_search(background_tasks: BackgroundTasks, q: str = Query(..., min_length=2)):
    db = get_db()
    ai = NepaliAIEngine()
    
    # 1. Phonetic Keyword Match
    variants = generate_phonetic_variants(q)
    pattern = "|".join([re.escape(v) for v in variants])
    keyword_query = {"$or": [
        {"title": {"$regex": pattern, "$options": "i"}},
        {"summary": {"$regex": pattern, "$options": "i"}}
    ]}
    keyword_results = list(db.clusters.find(keyword_query).limit(10))

    # 2. AI Vector Search
    query_vector = ai.get_embedding(q)
    vector_pipeline = [
        {"$vectorSearch": {
            "index": "vector_index", "path": "embedding",
            "queryVector": query_vector, "numCandidates": 50, "limit": 10
        }},
        {"$addFields": {"score": {"$meta": "vectorSearchScore"}}},
        {"$match": {"score": {"$gte": 0.65}}}
    ]
    # Vector search runs on articles, then we find their parent clusters
    article_results = list(db.articles.aggregate(vector_pipeline))
    cluster_ids = [a.get("cluster_id") for a in article_results if a.get("cluster_id")]
    vector_clusters = list(db.clusters.find({"_id": {"$in": [ObjectId(cid) for cid in set(cluster_ids)]}}))

    # 3. Fusion & Deduplication
    combined = {str(c["_id"]): c for c in (keyword_results + vector_clusters)}
    final_results = list(combined.values())
    for r in final_results: r["_id"] = str(r["_id"])

    # 4. Trigger Live Fetch if empty
    if len(final_results) < 2:
        background_tasks.add_task(on_demand_fetch, q)
        if not final_results:
            return {"status": "ingesting", "message": "समाचार खोज्दैछौं...", "results": []}

    return {"status": "success", "results": final_results, "count": len(final_results)}

@app.get("/feed")
def get_nepali_feed(category: str = None):
    db = get_db()
    # Normalize category query to match ingestor map
    query = {"category": category} if category else {}
    clusters = list(db.clusters.find(query).sort("created_at", -1).limit(24))
    
    for c in clusters:
        c["_id"] = str(c["_id"])
        
        # FINAL FALLBACK: If summary is a placeholder or too short, 
        # pull from the first associated article
        if not c.get("summary") or len(c.get("summary", "")) < 50:
            if c.get("articles"):
                # Fetch the actual article content if cluster summary failed
                first_article = db.articles.find_one({"_id": ObjectId(c["articles"][0]["id"])})
                if first_article:
                    c["summary"] = first_article.get("content", first_article["title"])[:300] + "..."
                    
    return clusters

@app.post("/admin/refresh-trending")
def refresh(bt: BackgroundTasks):
    def run():
        ingestor = NepaliIngestor(get_db()); ingestor.fetch_trending_nepal_news(); perform_clustering_logic()
    bt.add_task(run)
    return {"message": "Started"}

@app.delete("/admin/reset-database")
async def reset(confirm: bool = Query(False)):
    if not confirm: return {"error": "Confirm required"}
    db = get_db(); db.articles.delete_many({}); db.clusters.delete_many({})
    return {"status": "Wiped"}