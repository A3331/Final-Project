import os
import datetime
import requests
import re
from ai_engine import NepaliAIEngine

class NepaliIngestor:
    def __init__(self, db):
        self.db = db
        self.ai = NepaliAIEngine()
        # Ensure your environment variable is set
        self.api_key = os.getenv("NEWSDATA_API_KEY") 
        
        # This map ensures that API categories match your Frontend 'slugToNepali'
        self.category_map = {
            "top": "general",
            "politics": "politics",
            "world": "world",
            "sports": "sports",
            "technology": "technology",
            "business": "business",
            "entertainment": "entertainment",
            "health": "health",
            "science": "science"
        }

    def clean_nepali_text(self, text):
        """
        Cleans text while preserving Nepali Unicode, English alphabets, and numbers.
        Removes special symbols that cause AI hallucinations.
        """
        if not text: 
            return ""
        
        # Keeps Nepali characters (\u0900-\u097F), English, and Numbers
        text = re.sub(r'[^\u0900-\u097F a-zA-Z0-9\s।]', '', text)
        
        # Clean up extra spaces
        cleaned_text = re.sub(r'\s+', ' ', text).strip()
        
        return cleaned_text

    def fetch_and_process(self, query=None, country="np", category=None):
        """
        Fetches news from NewsData.io, cleans it, generates embeddings, and saves to MongoDB.
        """
        if not self.api_key: 
            print("❌ API Key Missing. Set NEWSDATA_API_KEY in your environment.")
            return

        # Prepare parameters for the API
        params = {
            "apikey": self.api_key,
            "country": country,
            "language": "ne"  # Specifically fetch Nepali language news
        }
        
        if query: 
            params["q"] = query
        if category and category != "top": 
            params["category"] = category

        try:
            response = requests.get("https://newsdata.io/api/1/latest", params=params)
            data = response.json()
            
            if data.get("status") != "success":
                print(f"❌ API Error: {data.get('results', {}).get('message', 'Unknown Error')}")
                return

            results = data.get("results", [])
            articles_to_insert = []

            for art in results:
                link = art.get("link")
                
                # Skip if article already exists in the database
                if self.db.articles.find_one({"url": link}): 
                    continue
                
                # Clean title and content
                title = self.clean_nepali_text(art.get("title", ""))
                raw_desc = art.get("description") or art.get("content") or title
                content = self.clean_nepali_text(raw_desc)
                
                # Basic quality filter: ignore very short snippets
                if len(content) < 50: 
                    continue

                # Map the category for frontend consistency
                api_cat = category or (art.get("category")[0] if art.get("category") else "top")
                target_cat = self.category_map.get(api_cat, "general")
                
                # Generate Vector Embedding for Semantic Search
                embedding = self.ai.get_embedding(f"{title} {content[:200]}")
                
                articles_to_insert.append({
                    "title": title, 
                    "content": content, 
                    "url": link,
                    "image_url": art.get("image_url"), 
                    "source": art.get("source_id") or "Online News",
                    "category": target_cat,
                    "embedding": embedding, 
                    "created_at": datetime.datetime.utcnow(),
                    "cluster_id": None # Will be filled by perform_clustering_logic()
                })

            if articles_to_insert:
                self.db.articles.insert_many(articles_to_insert)
                print(f"✅ Ingested {len(articles_to_insert)} articles for category: {target_cat}")
            else:
                print(f"ℹ️ No new articles found for {category or 'top'}")

        except Exception as e:
            print(f"❌ Ingestor Error: {e}")

    def fetch_trending_nepal_news(self):
        """
        Main loop to fetch news across all primary categories.
        """
        main_categories = ["top", "politics", "world", "sports", "technology", "business"]
        for cat in main_categories:
            print(f"--- 📡 Fetching {cat} news ---")
            self.fetch_and_process(category=cat)