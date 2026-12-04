import os
import glob
import logging
from typing import List, Dict
import PyPDF2
import chromadb
from chromadb.utils import embedding_functions

# Configure logging
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)

# Constants
KB_DIR = os.path.dirname(os.path.abspath(__file__))
SOURCE_DOCS_DIR = os.path.join(KB_DIR, "source_docs")
CHROMA_DB_DIR = os.path.join(KB_DIR, "chroma_db")
COLLECTION_NAME = "icar_guidelines"
CHUNK_SIZE_WORDS = 380 # Approx 512 tokens
CHUNK_OVERLAP_WORDS = 50

def extract_text_from_pdf(pdf_path: str) -> str:
    """Extracts text from a given PDF file."""
    text = ""
    try:
        with open(pdf_path, "rb") as file:
            reader = PyPDF2.PdfReader(file)
            for page in reader.pages:
                page_text = page.extract_text()
                if page_text:
                    text += page_text + "\n"
    except Exception as e:
        logger.error(f"Failed to read {pdf_path}: {str(e)}")
    return text

def chunk_text(text: str, source_name: str) -> List[Dict[str, str]]:
    """Splits text into overlapping chunks of approx 512 tokens."""
    words = text.split()
    chunks = []
    
    if not words:
        return chunks

    for i in range(0, len(words), CHUNK_SIZE_WORDS - CHUNK_OVERLAP_WORDS):
        chunk_words = words[i: i + CHUNK_SIZE_WORDS]
        chunk_text = " ".join(chunk_words)
        
        chunks.append({
            "text": chunk_text,
            "metadata": {"source": source_name, "chunk_index": len(chunks)}
        })
        
        if i + CHUNK_SIZE_WORDS >= len(words):
            break
            
    return chunks

def build_vector_db():
    """Reads all PDFs, chunks them, and stores them in ChromaDB."""
    os.makedirs(SOURCE_DOCS_DIR, exist_ok=True)
    os.makedirs(CHROMA_DB_DIR, exist_ok=True)
    
    pdf_files = glob.glob(os.path.join(SOURCE_DOCS_DIR, "*.pdf"))
    
    if not pdf_files:
        logger.warning(f"No PDF files found in {SOURCE_DOCS_DIR}. Please add ICAR/FAO manuals.")
        return

    logger.info(f"Initializing ChromaDB at {CHROMA_DB_DIR}...")
    client = chromadb.PersistentClient(path=CHROMA_DB_DIR)
    
    # Initialize the specific all-MiniLM-L6-v2 embedding function
    emb_fn = embedding_functions.SentenceTransformerEmbeddingFunction(model_name="all-MiniLM-L6-v2")
    
    # Get or create collection
    collection = client.get_or_create_collection(
        name=COLLECTION_NAME,
        embedding_function=emb_fn,
        metadata={"description": "Agricultural Treatment & Pest Guidelines"}
    )
    
    logger.info("Processing PDFs and generating embeddings...")
    
    all_documents = []
    all_metadatas = []
    all_ids = []
    
    global_id_counter = 0
    
    for pdf_path in pdf_files:
        filename = os.path.basename(pdf_path)
        logger.info(f"Parsing: {filename}")
        
        raw_text = extract_text_from_pdf(pdf_path)
        chunks = chunk_text(raw_text, filename)
        
        for chunk in chunks:
            all_documents.append(chunk["text"])
            all_metadatas.append(chunk["metadata"])
            all_ids.append(f"doc_{global_id_counter}")
            global_id_counter += 1
            
    if all_documents:
        # Batch insert to avoid overloading memory
        batch_size = 100
        for i in range(0, len(all_documents), batch_size):
            collection.upsert(
                documents=all_documents[i:i+batch_size],
                metadatas=all_metadatas[i:i+batch_size],
                ids=all_ids[i:i+batch_size]
            )
            logger.info(f"Upserted batch {i//batch_size + 1}")
            
        logger.info(f" Successfully embedded and stored {len(all_documents)} chunks in ChromaDB.")
    else:
        logger.warning("No text extracted from PDFs.")

if __name__ == "__main__":
    build_vector_db()