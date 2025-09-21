"""
Embedding module for document processing and vector generation.
Handles text extraction, chunking, and embedding generation using SentenceTransformers.
"""

import os
import re
import logging
from typing import List, Dict, Tuple, Optional
from pathlib import Path
import numpy as np
from sentence_transformers import SentenceTransformer
from tqdm import tqdm
import nltk
from nltk.tokenize import sent_tokenize
import hashlib

# NOTE: Do not attempt to download NLTK data online to keep offline operation.
# We will try to use installed tokenizers if available; otherwise we fall back
# to a simple regex-based sentence splitter.

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


class DocumentProcessor:
    """Handles document loading, preprocessing, and chunking."""
    
    def __init__(self, chunk_size: int = 512, chunk_overlap: int = 50):
        self.chunk_size = chunk_size
        self.chunk_overlap = chunk_overlap
        
    def _sentence_split(self, text: str) -> List[str]:
        """Split text into sentences with an offline-safe fallback."""
        try:
            # Try NLTK if punkt resources are available
            return sent_tokenize(text)
        except LookupError:
            # Fallback: simple regex-based split on sentence terminators
            sentences = re.split(r'(?<=[.!?])\s+', text)
            # Clean and filter
            sentences = [s.strip() for s in sentences if s and len(s.strip()) > 0]
            return sentences
        
    def load_document(self, file_path: str) -> str:
        """Load text content from various file formats."""
        file_path = Path(file_path)
        
        try:
            if file_path.suffix.lower() == '.txt':
                with open(file_path, 'r', encoding='utf-8') as f:
                    return f.read()
            elif file_path.suffix.lower() == '.md':
                with open(file_path, 'r', encoding='utf-8') as f:
                    return f.read()
            else:
                logger.warning(f"Unsupported file format: {file_path.suffix}")
                return ""
        except Exception as e:
            logger.error(f"Error loading document {file_path}: {e}")
            return ""
    
    def preprocess_text(self, text: str) -> str:
        """Clean and preprocess text content."""
        # Remove extra whitespace
        text = re.sub(r'\s+', ' ', text)
        # Remove special characters but keep punctuation
        text = re.sub(r'[^\w\s\.\,\!\?\;\:\-\(\)]', '', text)
        return text.strip()
    
    def chunk_text(self, text: str) -> List[Dict[str, any]]:
        """Split text into overlapping chunks."""
        sentences = self._sentence_split(text)
        chunks = []
        current_chunk = ""
        current_length = 0
        
        for sentence in sentences:
            sentence_length = len(sentence.split())
            
            if current_length + sentence_length <= self.chunk_size:
                current_chunk += " " + sentence if current_chunk else sentence
                current_length += sentence_length
            else:
                if current_chunk:
                    chunks.append({
                        'text': current_chunk.strip(),
                        'length': current_length,
                        'id': hashlib.md5(current_chunk.encode()).hexdigest()[:8]
                    })
                
                # Start new chunk with overlap
                overlap_text = self._get_overlap_text(current_chunk, self.chunk_overlap)
                current_chunk = overlap_text + " " + sentence if overlap_text else sentence
                current_length = len(current_chunk.split())
        
        # Add the last chunk
        if current_chunk:
            chunks.append({
                'text': current_chunk.strip(),
                'length': current_length,
                'id': hashlib.md5(current_chunk.encode()).hexdigest()[:8]
            })
        
        return chunks
    
    def _get_overlap_text(self, text: str, overlap_words: int) -> str:
        """Get the last N words from text for overlap."""
        words = text.split()
        if len(words) <= overlap_words:
            return text
        return " ".join(words[-overlap_words:])
    
    def process_document(self, file_path: str) -> List[Dict[str, any]]:
        """Complete document processing pipeline."""
        logger.info(f"Processing document: {file_path}")
        
        # Load document
        text = self.load_document(file_path)
        if not text:
            return []
        
        # Preprocess
        text = self.preprocess_text(text)
        
        # Chunk
        chunks = self.chunk_text(text)
        
        # Add metadata
        for chunk in chunks:
            chunk['source'] = str(file_path)
            chunk['source_name'] = Path(file_path).name
        
        logger.info(f"Created {len(chunks)} chunks from {file_path}")
        return chunks


class EmbeddingGenerator:
    """Generates embeddings using SentenceTransformers."""
    
    def __init__(self, model_name: str = "all-MiniLM-L6-v2"):
        self.model_name = model_name
        self.model = None
        self._load_model()
    
    def _load_model(self):
        """Load the SentenceTransformer model."""
        try:
            logger.info(f"Loading embedding model: {self.model_name}")
            self.model = SentenceTransformer(self.model_name)
            logger.info("Model loaded successfully")
        except Exception as e:
            logger.error(f"Error loading model: {e}")
            raise
    
    def generate_embeddings(self, texts: List[str], batch_size: int = 32) -> np.ndarray:
        """Generate embeddings for a list of texts."""
        if not self.model:
            raise ValueError("Model not loaded")
        
        logger.info(f"Generating embeddings for {len(texts)} texts")
        
        embeddings = []
        for i in tqdm(range(0, len(texts), batch_size), desc="Generating embeddings"):
            batch = texts[i:i + batch_size]
            batch_embeddings = self.model.encode(batch, convert_to_numpy=True)
            embeddings.append(batch_embeddings)
        
        return np.vstack(embeddings)
    
    def generate_query_embedding(self, query: str) -> np.ndarray:
        """Generate embedding for a single query."""
        if not self.model:
            raise ValueError("Model not loaded")
        
        return self.model.encode([query], convert_to_numpy=True)[0]
    
    def get_embedding_dimension(self) -> int:
        """Get the dimension of embeddings produced by the model."""
        if not self.model:
            raise ValueError("Model not loaded")
        
        # Generate a dummy embedding to get dimension
        dummy_embedding = self.model.encode(["test"], convert_to_numpy=True)
        return dummy_embedding.shape[1]


class DocumentEmbedder:
    """Main class that combines document processing and embedding generation."""
    
    def __init__(self, model_name: str = "all-MiniLM-L6-v2", 
                 chunk_size: int = 512, chunk_overlap: int = 50):
        self.processor = DocumentProcessor(chunk_size, chunk_overlap)
        self.embedder = EmbeddingGenerator(model_name)
        
    def process_documents(self, data_dir: str) -> Tuple[List[Dict[str, any]], np.ndarray]:
        """Process all documents in a directory and generate embeddings."""
        data_path = Path(data_dir)
        if not data_path.exists():
            raise ValueError(f"Data directory does not exist: {data_dir}")
        
        # Find all supported files
        supported_extensions = ['.txt', '.md']
        files = []
        for ext in supported_extensions:
            files.extend(data_path.glob(f"**/*{ext}"))
        
        if not files:
            logger.warning(f"No supported files found in {data_dir}")
            return [], np.array([])
        
        logger.info(f"Found {len(files)} files to process")
        
        # Process all documents
        all_chunks = []
        for file_path in files:
            chunks = self.processor.process_document(str(file_path))
            all_chunks.extend(chunks)
        
        if not all_chunks:
            logger.warning("No chunks generated from documents")
            return [], np.array([])
        
        # Generate embeddings
        texts = [chunk['text'] for chunk in all_chunks]
        embeddings = self.embedder.generate_embeddings(texts)
        
        # Add embedding info to chunks
        for i, chunk in enumerate(all_chunks):
            chunk['embedding_index'] = i
        
        logger.info(f"Generated embeddings for {len(all_chunks)} chunks")
        return all_chunks, embeddings
    
    def generate_query_embedding(self, query: str) -> np.ndarray:
        """Generate embedding for a query."""
        return self.embedder.generate_query_embedding(query)
    
    def get_embedding_dimension(self) -> int:
        """Get embedding dimension."""
        return self.embedder.get_embedding_dimension()
