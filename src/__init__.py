"""
Research Agent - Offline AI Research Assistant

A Python-based research agent that works completely offline and can search,
analyze, and synthesize information using local embeddings without relying on external APIs.
"""

__version__ = "1.0.0"
__author__ = "Research Agent Team"

from .agent import ResearchAgent
from .embeddings import DocumentEmbedder, DocumentProcessor, EmbeddingGenerator
from .storage import DocumentStore, FAISSVectorStore
from .reasoning import ReasoningEngine, QueryDecomposer, QueryAnalyzer
from .summarization import InformationSynthesizer, ReportGenerator, TextSummarizer
from .export import ExportManager, MarkdownExporter, PDFExporter

__all__ = [
    'ResearchAgent',
    'DocumentEmbedder',
    'DocumentProcessor', 
    'EmbeddingGenerator',
    'DocumentStore',
    'FAISSVectorStore',
    'ReasoningEngine',
    'QueryDecomposer',
    'QueryAnalyzer',
    'InformationSynthesizer',
    'ReportGenerator',
    'TextSummarizer',
    'ExportManager',
    'MarkdownExporter',
    'PDFExporter'
]
