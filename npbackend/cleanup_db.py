import os
from pymongo import MongoClient
from dotenv import load_dotenv

load_dotenv()
client = MongoClient(os.getenv("MONGODB_URI"))
db = client.nepali_portal_db # Change this if your DB name is different

# This deletes everything so the ingestor can start fresh with your NEW cleaning logic
result = db.articles.delete_many({})
print(f"🗑️ Deleted {result.deleted_count} old articles. Your DB is now clean!")