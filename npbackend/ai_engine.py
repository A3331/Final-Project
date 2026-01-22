import torch
import threading
import re
from sentence_transformers import SentenceTransformer
from transformers import T5Tokenizer, MT5ForConditionalGeneration, AutoTokenizer, AutoModelForSeq2SeqLM

class NepaliAIEngine:
    _instance = None
    _lock = threading.Lock()

    def __new__(cls):
        if cls._instance is None:
            with cls._lock:
                if cls._instance is None:
                    cls._instance = super(NepaliAIEngine, cls).__new__(cls)
                    cls._instance._initialize_engine()
        return cls._instance

    def _initialize_engine(self):
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        self.embedder = SentenceTransformer('sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2')
        model_id = "sapen-00/nepali_news_summ"
        try:
            self.summ_tokenizer = T5Tokenizer.from_pretrained(model_id)
            self.summ_model = MT5ForConditionalGeneration.from_pretrained(model_id).to(self.device)
        except:
            self.summ_tokenizer = AutoTokenizer.from_pretrained("facebook/mbart-large-50")
            self.summ_model = AutoModelForSeq2SeqLM.from_pretrained("facebook/mbart-large-50").to(self.device)

    def get_embedding(self, text):
        return self.embedder.encode(text).tolist()

    def summarize_cluster(self, texts):
        if not texts: 
            return ""
        
        # 1. Create a "Fallback" from the first article in case the AI fails
        fallback_text = texts[0][:300].strip() + "..."
        
        # Combine the first two articles for context
        combined = " ".join([t[:500] for t in texts[:2]])
        
        try:
            inputs = self.summ_tokenizer("summarize: " + combined, return_tensors="pt", max_length=512, truncation=True).to(self.device)
            
            # 2. Optimized generation parameters to stop "repetition" and "hallucination"
            outputs = self.summ_model.generate(
                inputs["input_ids"], 
                max_length=200, 
                min_length=60,
                repetition_penalty=4.5, 
                no_repeat_ngram_size=3,  
                num_beams=4, 
                do_sample=False,        
                early_stopping=True
            )
            
            summary = self.summ_tokenizer.decode(outputs[0], skip_special_tokens=True)
            
            # 3. Clean English words and the "summarize" prefix
            summary = re.sub(r'[a-zA-Z]', '', summary).replace(':', '').strip()
            
            # 4. GIBBERISH FILTER: Identify strange symbols like ▁, ▻, □
            if any(char in summary for char in "▁▻◅□■{}[]/\\|_"):
                print("⚠️ Hallucination detected (symbols). Falling back to original text.")
                return fallback_text
                
            # 5. Length Check
            if len(summary) < 50:
                return fallback_text
                
            return summary

        except Exception as e:
            print(f"⚠️ Summarization Error: {e}")
            return fallback_text