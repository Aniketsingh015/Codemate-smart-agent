"""
Main research agent orchestrator that coordinates all components.
Handles the complete research workflow from query to final report.
"""

import os
import logging
from typing import Dict, List, Optional, Tuple
from pathlib import Path
import time

from .embeddings import DocumentEmbedder
from .storage import DocumentStore
from .reasoning import ReasoningEngine, ReasoningStep
from .summarization import InformationSynthesizer, ReportGenerator
from .export import ExportManager

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


class ResearchAgent:
    """Main research agent that orchestrates the complete research workflow."""
    
    def __init__(self, data_dir: str, embeddings_dir: str, reports_dir: str,
                 model_name: str = "all-MiniLM-L6-v2", 
                 chunk_size: int = 512, chunk_overlap: int = 50):
        """
        Initialize the research agent.
        
        Args:
            data_dir: Directory containing input documents
            embeddings_dir: Directory for storing FAISS indexes
            reports_dir: Directory for saving reports
            model_name: SentenceTransformer model name
            chunk_size: Size of text chunks for processing
            chunk_overlap: Overlap between chunks
        """
        self.data_dir = Path(data_dir)
        self.embeddings_dir = Path(embeddings_dir)
        self.reports_dir = Path(reports_dir)
        
        # Create directories if they don't exist
        self.data_dir.mkdir(parents=True, exist_ok=True)
        self.embeddings_dir.mkdir(parents=True, exist_ok=True)
        self.reports_dir.mkdir(parents=True, exist_ok=True)
        
        # Initialize components
        logger.info("Initializing Research Agent components...")
        
        self.document_embedder = DocumentEmbedder(model_name, chunk_size, chunk_overlap)
        embedding_dim = self.document_embedder.get_embedding_dimension()
        
        self.document_store = DocumentStore(str(self.embeddings_dir), embedding_dim)
        self.reasoning_engine = ReasoningEngine()
        self.synthesizer = InformationSynthesizer()
        self.report_generator = ReportGenerator()
        self.export_manager = ExportManager(str(self.reports_dir))
        
        logger.info("Research Agent initialized successfully")
    
    def index_documents(self, force_reindex: bool = False) -> Dict:
        """
        Index all documents in the data directory.
        
        Args:
            force_reindex: Whether to force reindexing even if index exists
            
        Returns:
            Dictionary with indexing statistics
        """
        logger.info("Starting document indexing...")
        start_time = time.time()
        
        # Check if we need to reindex
        stats = self.document_store.get_stats()
        if stats['total_vectors'] > 0 and not force_reindex:
            logger.info(f"Index already exists with {stats['total_vectors']} vectors. Use force_reindex=True to rebuild.")
            return stats
        
        # Process documents
        try:
            chunks_metadata, embeddings = self.document_embedder.process_documents(str(self.data_dir))
            
            if len(chunks_metadata) == 0:
                logger.warning("No documents found or processed")
                return {'error': 'No documents found', 'total_vectors': 0}
            
            # Store in vector database
            if force_reindex:
                self.document_store.rebuild_index(chunks_metadata, embeddings)
            else:
                self.document_store.add_documents(chunks_metadata, embeddings)
            
            # Get final statistics
            final_stats = self.document_store.get_stats()
            final_stats['indexing_time'] = time.time() - start_time
            final_stats['documents_processed'] = len(set(chunk['source_name'] for chunk in chunks_metadata))
            
            logger.info(f"Indexing completed in {final_stats['indexing_time']:.2f} seconds")
            logger.info(f"Processed {final_stats['documents_processed']} documents into {final_stats['total_vectors']} chunks")
            
            return final_stats
            
        except Exception as e:
            logger.error(f"Error during indexing: {e}")
            return {'error': str(e), 'total_vectors': 0}
    
    def research(self, query: str, max_results: int = 10, 
                use_reasoning: bool = True, export_formats: List[str] = None) -> Dict:
        """
        Conduct research on a given query.
        
        Args:
            query: Research query
            max_results: Maximum number of search results per step
            use_reasoning: Whether to use multi-step reasoning
            export_formats: List of export formats ('markdown', 'pdf')
            
        Returns:
            Dictionary containing research results and metadata
        """
        logger.info(f"Starting research for query: '{query}'")
        start_time = time.time()
        
        # Check if index exists
        stats = self.document_store.get_stats()
        if stats['total_vectors'] == 0:
            logger.error("No documents indexed. Please run index_documents() first.")
            return {
                'error': 'No documents indexed',
                'query': query,
                'results': None
            }
        
        try:
            if use_reasoning:
                return self._research_with_reasoning(query, max_results, export_formats, start_time)
            else:
                return self._research_simple(query, max_results, export_formats, start_time)
                
        except Exception as e:
            logger.error(f"Error during research: {e}")
            return {
                'error': str(e),
                'query': query,
                'results': None
            }
    
    def _research_simple(self, query: str, max_results: int, 
                        export_formats: List[str], start_time: float) -> Dict:
        """Conduct simple single-step research."""
        logger.info("Conducting simple research (single-step)")
        
        # Generate query embedding
        query_embedding = self.document_embedder.generate_query_embedding(query)
        
        # Search for relevant documents
        search_results = self.document_store.search_documents(
            query_embedding, k=max_results
        )
        
        if not search_results:
            logger.warning("No relevant documents found")
            return {
                'query': query,
                'results': None,
                'message': 'No relevant documents found'
            }
        
        # Synthesize results
        synthesis = self.synthesizer.synthesize_search_results(query, search_results)
        
        # Generate report
        report = self.report_generator.generate_research_report(query, synthesis)
        
        # Export results
        exported_files = {}
        if export_formats:
            base_filename = self._generate_filename(query)
            exported_files = self.export_manager.export_research_report(
                report, base_filename, export_formats
            )
        
        research_time = time.time() - start_time
        
        return {
            'query': query,
            'approach': 'simple',
            'results': {
                'synthesis': synthesis,
                'report': report,
                'search_results': search_results
            },
            'exported_files': exported_files,
            'metadata': {
                'research_time': research_time,
                'total_chunks_found': len(search_results),
                'confidence': synthesis.get('confidence', 0.0)
            }
        }
    
    def _research_with_reasoning(self, query: str, max_results: int, 
                               export_formats: List[str], start_time: float) -> Dict:
        """Conduct research with multi-step reasoning."""
        logger.info("Conducting research with multi-step reasoning")
        
        # Plan reasoning steps
        reasoning_steps = self.reasoning_engine.plan_reasoning(query)
        logger.info(f"Created reasoning plan with {len(reasoning_steps)} steps")
        
        all_search_results = []
        step_results = {}
        
        # Execute reasoning steps
        while not self.reasoning_engine.is_reasoning_complete():
            next_steps = self.reasoning_engine.get_next_steps()
            
            if not next_steps:
                logger.warning("No more executable steps but reasoning not complete")
                break
            
            for step in next_steps:
                logger.info(f"Executing step: {step.step_id}")
                
                # Generate query embedding for sub-query
                sub_query_text = step.sub_query.text
                query_embedding = self.document_embedder.generate_query_embedding(sub_query_text)
                
                # Search for relevant documents
                step_search_results = self.document_store.search_documents(
                    query_embedding, k=min(max_results, step.sub_query.expected_sources * 2)
                )
                
                # Calculate confidence based on search results
                confidence = self._calculate_step_confidence(step_search_results)
                
                # Mark step as completed
                self.reasoning_engine.mark_step_completed(
                    step.step_id, step_search_results, confidence
                )
                
                # Store results
                step_results[step.step_id] = {
                    'sub_query': sub_query_text,
                    'results': step_search_results,
                    'confidence': confidence
                }
                
                all_search_results.extend(step_search_results)
                
                logger.info(f"Step {step.step_id} completed with {len(step_search_results)} results")
        
        # Remove duplicate results (same chunk from different steps)
        unique_results = self._deduplicate_results(all_search_results)
        
        # Get reasoning summary
        reasoning_summary = self.reasoning_engine.get_reasoning_summary()
        
        # Synthesize all results
        synthesis = self.synthesizer.synthesize_search_results(
            query, unique_results, reasoning_summary.get('steps', [])
        )
        
        # Generate comprehensive report
        report = self.report_generator.generate_research_report(
            query, synthesis, reasoning_summary
        )
        
        # Export results
        exported_files = {}
        if export_formats:
            base_filename = self._generate_filename(query)
            exported_files = self.export_manager.export_research_report(
                report, base_filename, export_formats
            )
        
        research_time = time.time() - start_time
        
        return {
            'query': query,
            'approach': 'multi-step reasoning',
            'results': {
                'synthesis': synthesis,
                'report': report,
                'search_results': unique_results,
                'step_results': step_results,
                'reasoning_summary': reasoning_summary
            },
            'exported_files': exported_files,
            'metadata': {
                'research_time': research_time,
                'total_steps': len(reasoning_steps),
                'total_chunks_found': len(unique_results),
                'confidence': synthesis.get('confidence', 0.0)
            }
        }
    
    def _calculate_step_confidence(self, search_results: List[Dict]) -> float:
        """Calculate confidence for a reasoning step based on search results."""
        if not search_results:
            return 0.0
        
        # Average similarity score
        avg_similarity = sum(result.get('similarity_score', 0.0) for result in search_results) / len(search_results)
        
        # Number of results factor
        results_factor = min(len(search_results) / 5.0, 1.0)  # Normalize to 5 results
        
        return (avg_similarity * 0.7 + results_factor * 0.3)
    
    def _deduplicate_results(self, search_results: List[Dict]) -> List[Dict]:
        """Remove duplicate search results based on chunk ID."""
        seen_ids = set()
        unique_results = []
        
        for result in search_results:
            chunk_id = result.get('id')
            if chunk_id and chunk_id not in seen_ids:
                seen_ids.add(chunk_id)
                unique_results.append(result)
            elif not chunk_id:  # Fallback for results without ID
                unique_results.append(result)
        
        return unique_results
    
    def _generate_filename(self, query: str) -> str:
        """Generate a safe filename from query."""
        # Remove special characters and limit length
        safe_query = "".join(c for c in query if c.isalnum() or c in (' ', '-', '_')).rstrip()
        safe_query = safe_query.replace(' ', '_')[:50]  # Limit to 50 characters
        return f"research_{safe_query}"
    
    def get_system_status(self) -> Dict:
        """Get current system status and statistics."""
        storage_stats = self.document_store.get_stats()
        
        # Get document sources
        sources = self.document_store.list_sources()
        
        # Get exported reports
        exported_reports = self.export_manager.list_exported_reports()
        
        return {
            'storage': storage_stats,
            'sources': {
                'count': len(sources),
                'names': sources
            },
            'exported_reports': {
                'count': len(exported_reports),
                'recent': exported_reports[:5]  # Most recent 5
            },
            'directories': {
                'data': str(self.data_dir),
                'embeddings': str(self.embeddings_dir),
                'reports': str(self.reports_dir)
            }
        }
    
    def interactive_query_refinement(self, query: str, initial_results: Dict) -> Dict:
        """
        Provide suggestions for query refinement based on initial results.
        
        Args:
            query: Original query
            initial_results: Results from initial research
            
        Returns:
            Dictionary with refinement suggestions
        """
        synthesis = initial_results.get('results', {}).get('synthesis', {})
        confidence = synthesis.get('confidence', 0.0)
        
        suggestions = {
            'original_query': query,
            'confidence': confidence,
            'suggestions': []
        }
        
        # Low confidence suggestions
        if confidence < 0.5:
            suggestions['suggestions'].extend([
                "Try making your query more specific",
                "Add more context or background information",
                "Break down complex questions into simpler parts",
                "Check if relevant documents are in the knowledge base"
            ])
        
        # Analyze available sources for suggestions
        source_analysis = synthesis.get('source_analysis', {})
        sources = source_analysis.get('sources', [])
        
        if sources:
            # Suggest exploring specific sources
            top_source = sources[0] if sources else None
            if top_source:
                suggestions['suggestions'].append(
                    f"Focus on information from '{top_source.get('name', 'top source')}' which seems most relevant"
                )
            
            # Suggest related topics
            all_topics = []
            for source in sources[:3]:  # Top 3 sources
                all_topics.extend(source.get('key_topics', []))
            
            if all_topics:
                unique_topics = list(set(all_topics))[:5]
                suggestions['suggestions'].append(
                    f"Consider exploring related topics: {', '.join(unique_topics)}"
                )
        
        # Query type specific suggestions
        if 'compare' in query.lower() or 'versus' in query.lower():
            suggestions['suggestions'].append(
                "For comparisons, try asking about each item separately first"
            )
        elif 'how' in query.lower() and 'to' in query.lower():
            suggestions['suggestions'].append(
                "For how-to questions, try asking about the process step-by-step"
            )
        elif 'why' in query.lower():
            suggestions['suggestions'].append(
                "For causal questions, try asking about background context first"
            )
        
        return suggestions
    
    def explain_reasoning(self, research_results: Dict) -> Dict:
        """
        Explain the reasoning process used in research.
        
        Args:
            research_results: Results from research method
            
        Returns:
            Dictionary with reasoning explanation
        """
        if research_results.get('approach') != 'multi-step reasoning':
            return {
                'approach': 'simple',
                'explanation': 'Used direct semantic search without multi-step reasoning',
                'steps': []
            }
        
        reasoning_summary = research_results.get('results', {}).get('reasoning_summary', {})
        step_results = research_results.get('results', {}).get('step_results', {})
        
        explanation = {
            'approach': 'multi-step reasoning',
            'total_steps': reasoning_summary.get('total_steps', 0),
            'explanation': 'Broke down the complex query into simpler sub-queries and synthesized results',
            'steps': []
        }
        
        for step_info in reasoning_summary.get('steps', []):
            step_id = step_info.get('step_id')
            step_data = step_results.get(step_id, {})
            
            explanation['steps'].append({
                'step_id': step_id,
                'description': step_info.get('description', ''),
                'query_type': step_info.get('query_type', ''),
                'sub_query': step_data.get('sub_query', ''),
                'results_found': len(step_data.get('results', [])),
                'confidence': step_info.get('confidence', 0.0),
                'completed': step_info.get('completed', False)
            })
        
        return explanation
    
    def clear_index(self):
        """Clear the document index."""
        logger.info("Clearing document index...")
        self.document_store.clear_all()
        logger.info("Document index cleared")
    
    def add_documents_from_directory(self, directory_path: str) -> Dict:
        """
        Add documents from a specific directory to the existing index.
        
        Args:
            directory_path: Path to directory containing documents
            
        Returns:
            Dictionary with processing statistics
        """
        logger.info(f"Adding documents from: {directory_path}")
        
        # Process new documents
        chunks_metadata, embeddings = self.document_embedder.process_documents(directory_path)
        
        if len(chunks_metadata) == 0:
            return {'error': 'No documents found', 'added_chunks': 0}
        
        # Add to existing index
        self.document_store.add_documents(chunks_metadata, embeddings)
        
        stats = {
            'added_chunks': len(chunks_metadata),
            'added_documents': len(set(chunk['source_name'] for chunk in chunks_metadata)),
            'total_chunks': self.document_store.get_stats()['total_vectors']
        }
        
        logger.info(f"Added {stats['added_documents']} documents ({stats['added_chunks']} chunks)")
        
        return stats
