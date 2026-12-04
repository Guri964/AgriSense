import os
import time
import json
import logging
from typing import Dict, Any
import chromadb
from chromadb.utils import embedding_functions

from services.groq_client import GroqClient
from utils.json_parser import extract_json_from_text

logger = logging.getLogger(__name__)

class KnowledgeRAGAgent:
    """
    Agent 3 — Knowledge Retrieval & Advisory RAG Agent
    Retrieves domain knowledge from ChromaDB and synthesizes it via Groq LLaMA.
    """
    def __init__(self):
        self.groq_client = GroqClient(model="openai/gpt-oss-20b", temperature=0.1) # Low temp for factual RAG
        
        # Initialize ChromaDB connection
        kb_dir = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "knowledge_base")
        self.chroma_db_dir = os.path.join(kb_dir, "chroma_db")
        
        try:
            self.db_client = chromadb.PersistentClient(path=self.chroma_db_dir)
            self.emb_fn = embedding_functions.SentenceTransformerEmbeddingFunction(model_name="all-MiniLM-L6-v2")
            self.collection = self.db_client.get_collection(
                name="icar_guidelines",
                embedding_function=self.emb_fn
            )
            self.db_available = True
        except ValueError:
            logger.error("ChromaDB collection 'icar_guidelines' not found. Did you run load_docs.py?")
            self.db_available = False
        except Exception as e:
            logger.error(f"Failed to connect to ChromaDB: {str(e)}")
            self.db_available = False

    def _retrieve_context(self, crop_type: str, disease_class: str) -> list:
        """Performs semantic search in ChromaDB."""
        if not self.db_available:
            return ["No local database available. Using general agricultural knowledge."]
            
        # Refine query for semantic search
        query_str = f"treatment protocols, management, and control for {disease_class} in {crop_type}"
        
        try:
            results = self.collection.query(
                query_texts=[query_str],
                n_results=3  # Retrieve top 3 chunks per spec
            )
            return results["documents"][0] if results["documents"] else []
        except Exception as e:
            logger.error(f"ChromaDB retrieval error: {str(e)}")
            return []

    def process(self, crop_type: str, disease_class: str) -> Dict[str, Any]:
        """
        Executes the RAG pipeline: Retrieves context -> Prompts Groq -> Returns Structured Advisory.
        """
        start_time = time.time()
        
        # Sanitize inputs
        crop_type = crop_type if crop_type else "Unknown Crop"
        disease_class = disease_class if disease_class else "Unknown Disease"
        
        # 1. Retrieval
        retrieved_chunks = self._retrieve_context(crop_type, disease_class)
        context_string = "\n\n---\n\n".join(retrieved_chunks)
        
        # 2. Synthesis via Groq
        system_prompt = "You are an expert agricultural AI. Provide a structured treatment advisory based ONLY on the provided knowledge context. Respond in valid JSON."
        
        user_prompt = f"""
        Disease Detected: {disease_class}
        Crop Type: {crop_type}
        
        Knowledge Base Context (ICAR/FAO Guidelines):
        {context_string}
        
        Based on this context, give a farmer-friendly treatment plan for {disease_class} on {crop_type}.
        Provide exactly a 5-point advisory containing both organic and chemical treatment options.
        
        Respond ONLY with this JSON schema:
        {{
            "disease": "{disease_class}",
            "crop": "{crop_type}",
            "advisory_points": [
                "point 1 (organic/preventative)",
                "point 2 (organic/preventative)",
                "point 3 (chemical)",
                "point 4 (chemical)",
                "point 5 (general management)"
            ],
            "hallucination_warning": false
        }}
        """
        
        try:
            raw_response = self.groq_client.generate_json(system_prompt, user_prompt)
            clean_json_str = extract_json_from_text(raw_response)
            advisory_data = json.loads(clean_json_str)
            
            advisory_data["retrieved_chunks_count"] = len(retrieved_chunks)
            advisory_data["latency_ms"] = int((time.time() - start_time) * 1000)
            
            return advisory_data
            
        except Exception as e:
            logger.error(f"RAG Synthesis failed: {str(e)}")
            return {
                "disease": disease_class,
                "crop": crop_type,
                "advisory_points": [
                    f"Consult a local expert for treating {disease_class}.",
                    "Ensure proper field drainage.",
                    "Remove and destroy infected plant parts.",
                    "Apply standard broad-spectrum fungicide if condition worsens.",
                    "Monitor crops daily for spread."
                ],
                "retrieved_chunks_count": len(retrieved_chunks),
                "error": str(e),
                "latency_ms": int((time.time() - start_time) * 1000)
            }