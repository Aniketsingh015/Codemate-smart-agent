"""
Storage module for efficient vector storage and retrieval using FAISS.
Handles indexing, searching, and persistence of document embeddings.
"""

import os
import json
import pickle
import logging
from typing import List, Dict, Tuple, Optional
from pathlib import Path
import numpy as np
import faiss
from datetime import datetime

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


class FAISSVectorStore:
    """FAISS-based vector storage for efficient similarity search."""
    
    def __init__(self, embedding_dim: int, index_type: str = "flat"):
        self.embedding_dim = embedding_dim
        self.index_type = index_type
        self.index = None
        self.chunks_metadata = []
        self.is_trained = False
        
        self._create_index()
    
    def _create_index(self):
        """Create FAISS index based on specified type."""
        if self.index_type == "flat":
            # L2 distance (Euclidean)
            self.index = faiss.IndexFlatL2(self.embedding_dim)
        elif self.index_type == "ivf":
            # IVF (Inverted File) index for larger datasets
            quantizer = faiss.IndexFlatL2(self.embedding_dim)
            self.index = faiss.IndexIVFFlat(quantizer, self.embedding_dim, 100)
        elif self.index_type == "hnsw":
            # HNSW (Hierarchical Navigable Small World) for fast approximate search
            self.index = faiss.IndexHNSWFlat(self.embedding_dim, 32)
        else:
            raise ValueError(f"Unsupported index type: {self.index_type}")
        
        logger.info(f"Created {self.index_type} index with dimension {self.embedding_dim}")
    
    def add_embeddings(self, embeddings: np.ndarray, chunks_metadata: List[Dict]):
        """Add embeddings and their metadata to the index."""
        if embeddings.shape[0] != len(chunks_metadata):
            raise ValueError("Number of embeddings must match number of metadata entries")
        
        if embeddings.shape[1] != self.embedding_dim:
            raise ValueError(f"Embedding dimension {embeddings.shape[1]} doesn't match index dimension {self.embedding_dim}")
        
        # Ensure embeddings are float32
        embeddings = embeddings.astype(np.float32)
        
        # Train index if necessary (for IVF)
        if self.index_type == "ivf" and not self.is_trained:
            logger.info("Training IVF index...")
            self.index.train(embeddings)
            self.is_trained = True
        
        # Add embeddings to index
        start_id = len(self.chunks_metadata)
        self.index.add(embeddings)
        
        # Store metadata with IDs
        for i, metadata in enumerate(chunks_metadata):
            metadata['faiss_id'] = start_id + i
            metadata['added_at'] = datetime.now().isoformat()
        
        self.chunks_metadata.extend(chunks_metadata)
        
        logger.info(f"Added {len(embeddings)} embeddings to index. Total: {self.index.ntotal}")
    
    def search(self, query_embedding: np.ndarray, k: int = 10, 
               score_threshold: Optional[float] = None) -> List[Dict]:
        """Search for similar embeddings."""
        if self.index.ntotal == 0:
            logger.warning("Index is empty")
            return []
        
        # Ensure query embedding is the right shape and type
        if query_embedding.ndim == 1:
            query_embedding = query_embedding.reshape(1, -1)
        query_embedding = query_embedding.astype(np.float32)
        
        # Perform search
        distances, indices = self.index.search(query_embedding, min(k, self.index.ntotal))
        
        # Process results
        results = []
        for i, (distance, idx) in enumerate(zip(distances[0], indices[0])):
            if idx == -1:  # FAISS returns -1 for invalid results
                continue
            
            # Apply score threshold if specified
            if score_threshold is not None and distance > score_threshold:
                continue
            
            # Get metadata
            metadata = self.chunks_metadata[idx].copy()
            metadata['similarity_score'] = float(1.0 / (1.0 + distance))  # Convert distance to similarity
            metadata['distance'] = float(distance)
            metadata['rank'] = i + 1
            
            results.append(metadata)
        
        logger.info(f"Found {len(results)} similar chunks")
        return results
    
    def get_stats(self) -> Dict:
        """Get statistics about the index."""
        return {
            'total_vectors': self.index.ntotal,
            'embedding_dimension': self.embedding_dim,
            'index_type': self.index_type,
            'is_trained': self.is_trained,
            'total_chunks': len(self.chunks_metadata)
        }
    
    def save(self, save_dir: str, index_name: str = "faiss_index"):
        """Save the index and metadata to disk."""
        save_path = Path(save_dir)
        save_path.mkdir(parents=True, exist_ok=True)
        
        # Save FAISS index
        index_file = save_path / f"{index_name}.index"
        faiss.write_index(self.index, str(index_file))
        
        # Save metadata
        metadata_file = save_path / f"{index_name}_metadata.json"
        with open(metadata_file, 'w', encoding='utf-8') as f:
            json.dump({
                'chunks_metadata': self.chunks_metadata,
                'embedding_dim': self.embedding_dim,
                'index_type': self.index_type,
                'is_trained': self.is_trained,
                'saved_at': datetime.now().isoformat()
            }, f, indent=2, ensure_ascii=False)
        
        logger.info(f"Saved index and metadata to {save_path}")
    
    def load(self, save_dir: str, index_name: str = "faiss_index"):
        """Load the index and metadata from disk."""
        save_path = Path(save_dir)
        
        # Load FAISS index
        index_file = save_path / f"{index_name}.index"
        if not index_file.exists():
            raise FileNotFoundError(f"Index file not found: {index_file}")
        
        self.index = faiss.read_index(str(index_file))
        
        # Load metadata
        metadata_file = save_path / f"{index_name}_metadata.json"
        if not metadata_file.exists():
            raise FileNotFoundError(f"Metadata file not found: {metadata_file}")
        
        with open(metadata_file, 'r', encoding='utf-8') as f:
            data = json.load(f)
        
        self.chunks_metadata = data['chunks_metadata']
        self.embedding_dim = data['embedding_dim']
        self.index_type = data['index_type']
        self.is_trained = data['is_trained']
        
        logger.info(f"Loaded index with {self.index.ntotal} vectors from {save_path}")
    
    def clear(self):
        """Clear the index and metadata."""
        self._create_index()
        self.chunks_metadata = []
        self.is_trained = False
        logger.info("Cleared index and metadata")


class DocumentStore:
    """High-level document storage interface."""
    
    def __init__(self, embeddings_dir: str, embedding_dim: int, index_type: str = "flat"):
        self.embeddings_dir = Path(embeddings_dir)
        self.embeddings_dir.mkdir(parents=True, exist_ok=True)
        
        self.vector_store = FAISSVectorStore(embedding_dim, index_type)
        self.index_file_path = self.embeddings_dir / "document_index"
        
        # Try to load existing index
        self._load_existing_index()
    
    def _load_existing_index(self):
        """Load existing index if available."""
        try:
            if (self.embeddings_dir / "document_index.index").exists():
                self.vector_store.load(str(self.embeddings_dir), "document_index")
                logger.info("Loaded existing document index")
        except Exception as e:
            logger.warning(f"Could not load existing index: {e}")
            logger.info("Starting with empty index")
    
    def add_documents(self, chunks_metadata: List[Dict], embeddings: np.ndarray):
        """Add documents to the store."""
        self.vector_store.add_embeddings(embeddings, chunks_metadata)
        self._save_index()
    
    def search_documents(self, query_embedding: np.ndarray, k: int = 10, 
                        score_threshold: Optional[float] = None) -> List[Dict]:
        """Search for relevant documents."""
        return self.vector_store.search(query_embedding, k, score_threshold)
    
    def get_document_by_id(self, doc_id: str) -> Optional[Dict]:
        """Get a specific document by its ID."""
        for chunk in self.vector_store.chunks_metadata:
            if chunk.get('id') == doc_id:
                return chunk
        return None
    
    def get_documents_by_source(self, source_name: str) -> List[Dict]:
        """Get all documents from a specific source."""
        return [chunk for chunk in self.vector_store.chunks_metadata 
                if chunk.get('source_name') == source_name]
    
    def list_sources(self) -> List[str]:
        """List all unique source names in the store."""
        sources = set()
        for chunk in self.vector_store.chunks_metadata:
            if 'source_name' in chunk:
                sources.add(chunk['source_name'])
        return sorted(list(sources))
    
    def get_stats(self) -> Dict:
        """Get storage statistics."""
        stats = self.vector_store.get_stats()
        stats['sources_count'] = len(self.list_sources())
        return stats
    
    def _save_index(self):
        """Save the current index."""
        self.vector_store.save(str(self.embeddings_dir), "document_index")
    
    def clear_all(self):
        """Clear all stored documents."""
        self.vector_store.clear()
        self._save_index()
        logger.info("Cleared all documents from store")
    
    def rebuild_index(self, chunks_metadata: List[Dict], embeddings: np.ndarray):
        """Rebuild the entire index with new data."""
        self.clear_all()
        self.add_documents(chunks_metadata, embeddings)
