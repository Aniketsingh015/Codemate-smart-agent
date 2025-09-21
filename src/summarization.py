"""
Summarization module for synthesizing information from multiple sources.
Handles text summarization, information synthesis, and report generation.
"""

import re
import logging
from typing import List, Dict, Tuple, Optional, Set
from dataclasses import dataclass
from collections import Counter, defaultdict
import numpy as np
from datetime import datetime

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


@dataclass
class SourceInfo:
    """Information about a source document."""
    name: str
    chunk_count: int
    relevance_score: float
    key_topics: List[str]


@dataclass
class SummarySection:
    """A section in the summary."""
    title: str
    content: str
    sources: List[str]
    confidence: float
    key_points: List[str]


class TextSummarizer:
    """Handles text summarization using extractive methods."""
    
    def __init__(self):
        self.stop_words = {
            'the', 'a', 'an', 'and', 'or', 'but', 'in', 'on', 'at', 'to', 'for',
            'of', 'with', 'by', 'is', 'are', 'was', 'were', 'be', 'been', 'being',
            'have', 'has', 'had', 'do', 'does', 'did', 'will', 'would', 'could',
            'should', 'may', 'might', 'can', 'this', 'that', 'these', 'those'
        }
    
    def extract_key_sentences(self, text: str, num_sentences: int = 3) -> List[str]:
        """Extract key sentences from text using simple scoring."""
        sentences = self._split_sentences(text)
        if len(sentences) <= num_sentences:
            return sentences
        
        # Score sentences based on word frequency and position
        word_freq = self._calculate_word_frequencies(text)
        sentence_scores = []
        
        for i, sentence in enumerate(sentences):
            score = self._score_sentence(sentence, word_freq, i, len(sentences))
            sentence_scores.append((sentence, score))
        
        # Sort by score and return top sentences
        sentence_scores.sort(key=lambda x: x[1], reverse=True)
        return [sent for sent, _ in sentence_scores[:num_sentences]]
    
    def _split_sentences(self, text: str) -> List[str]:
        """Split text into sentences."""
        # Simple sentence splitting
        sentences = re.split(r'[.!?]+', text)
        sentences = [s.strip() for s in sentences if s.strip()]
        return sentences
    
    def _calculate_word_frequencies(self, text: str) -> Dict[str, float]:
        """Calculate word frequencies in text."""
        words = re.findall(r'\b[a-zA-Z][a-zA-Z0-9]*\b', text.lower())
        words = [w for w in words if w not in self.stop_words and len(w) > 2]
        
        word_count = Counter(words)
        max_freq = max(word_count.values()) if word_count else 1
        
        # Normalize frequencies
        return {word: count / max_freq for word, count in word_count.items()}
    
    def _score_sentence(self, sentence: str, word_freq: Dict[str, float], 
                       position: int, total_sentences: int) -> float:
        """Score a sentence based on various factors."""
        words = re.findall(r'\b[a-zA-Z][a-zA-Z0-9]*\b', sentence.lower())
        words = [w for w in words if w not in self.stop_words and len(w) > 2]
        
        if not words:
            return 0.0
        
        # Word frequency score
        freq_score = sum(word_freq.get(word, 0) for word in words) / len(words)
        
        # Position score (first and last sentences are often important)
        if position == 0 or position == total_sentences - 1:
            position_score = 0.3
        elif position < total_sentences * 0.3:  # First third
            position_score = 0.2
        else:
            position_score = 0.1
        
        # Length score (prefer medium-length sentences)
        length_score = min(len(words) / 20.0, 1.0) * 0.1
        
        return freq_score + position_score + length_score
    
    def summarize_chunks(self, chunks: List[Dict], max_sentences: int = 5) -> str:
        """Summarize multiple text chunks."""
        if not chunks:
            return ""
        
        # Combine all text
        combined_text = " ".join(chunk.get('text', '') for chunk in chunks)
        
        # Extract key sentences
        key_sentences = self.extract_key_sentences(combined_text, max_sentences)
        
        return " ".join(key_sentences)


class InformationSynthesizer:
    """Synthesizes information from multiple sources."""
    
    def __init__(self):
        self.summarizer = TextSummarizer()
    
    def synthesize_search_results(self, query: str, search_results: List[Dict], 
                                 reasoning_steps: List[Dict] = None) -> Dict:
        """Synthesize search results into a comprehensive response."""
        if not search_results:
            return self._create_empty_synthesis(query)
        
        logger.info(f"Synthesizing {len(search_results)} search results for query: {query}")
        
        # Analyze sources
        source_analysis = self._analyze_sources(search_results)
        
        # Group results by relevance and topic
        grouped_results = self._group_results_by_topic(search_results)
        
        # Create summary sections
        sections = self._create_summary_sections(grouped_results, query)
        
        # Generate overall summary
        overall_summary = self._generate_overall_summary(sections, query)
        
        # Extract key findings
        key_findings = self._extract_key_findings(search_results, sections)
        
        # Calculate confidence
        confidence = self._calculate_confidence(search_results, sections)
        
        synthesis = {
            'query': query,
            'overall_summary': overall_summary,
            'sections': [self._section_to_dict(section) for section in sections],
            'key_findings': key_findings,
            'source_analysis': source_analysis,
            'confidence': confidence,
            'total_sources': len(set(result.get('source_name', '') for result in search_results)),
            'total_chunks': len(search_results),
            'reasoning_steps': reasoning_steps or [],
            'generated_at': datetime.now().isoformat()
        }
        
        return synthesis
    
    def _analyze_sources(self, search_results: List[Dict]) -> Dict:
        """Analyze the sources in search results."""
        source_stats = defaultdict(lambda: {'chunks': 0, 'total_score': 0.0, 'topics': set()})
        
        for result in search_results:
            source_name = result.get('source_name', 'Unknown')
            source_stats[source_name]['chunks'] += 1
            source_stats[source_name]['total_score'] += result.get('similarity_score', 0.0)
            
            # Extract topics from text (simple keyword extraction)
            text = result.get('text', '')
            topics = self._extract_topics_from_text(text)
            source_stats[source_name]['topics'].update(topics)
        
        # Convert to SourceInfo objects
        sources = []
        for source_name, stats in source_stats.items():
            avg_score = stats['total_score'] / stats['chunks'] if stats['chunks'] > 0 else 0.0
            sources.append(SourceInfo(
                name=source_name,
                chunk_count=stats['chunks'],
                relevance_score=avg_score,
                key_topics=list(stats['topics'])[:5]  # Top 5 topics
            ))
        
        # Sort by relevance
        sources.sort(key=lambda x: x.relevance_score, reverse=True)
        
        return {
            'sources': [
                {
                    'name': src.name,
                    'chunk_count': src.chunk_count,
                    'relevance_score': src.relevance_score,
                    'key_topics': src.key_topics
                }
                for src in sources
            ],
            'total_sources': len(sources),
            'most_relevant_source': sources[0].name if sources else None
        }
    
    def _group_results_by_topic(self, search_results: List[Dict]) -> Dict[str, List[Dict]]:
        """Group search results by topic/theme."""
        # Simple grouping by similarity score ranges
        groups = {
            'highly_relevant': [],
            'moderately_relevant': [],
            'supporting_information': []
        }
        
        for result in search_results:
            score = result.get('similarity_score', 0.0)
            if score >= 0.8:
                groups['highly_relevant'].append(result)
            elif score >= 0.6:
                groups['moderately_relevant'].append(result)
            else:
                groups['supporting_information'].append(result)
        
        return groups
    
    def _create_summary_sections(self, grouped_results: Dict[str, List[Dict]], 
                               query: str) -> List[SummarySection]:
        """Create summary sections from grouped results."""
        sections = []
        
        for group_name, results in grouped_results.items():
            if not results:
                continue
            
            # Create section title
            if group_name == 'highly_relevant':
                title = "Key Information"
            elif group_name == 'moderately_relevant':
                title = "Additional Details"
            else:
                title = "Supporting Information"
            
            # Summarize content
            content = self.summarizer.summarize_chunks(results, max_sentences=3)
            
            # Extract sources
            sources = list(set(result.get('source_name', 'Unknown') for result in results))
            
            # Calculate confidence
            avg_score = np.mean([result.get('similarity_score', 0.0) for result in results])
            
            # Extract key points
            key_points = self._extract_key_points_from_results(results)
            
            sections.append(SummarySection(
                title=title,
                content=content,
                sources=sources,
                confidence=avg_score,
                key_points=key_points
            ))
        
        return sections
    
    def _generate_overall_summary(self, sections: List[SummarySection], query: str) -> str:
        """Generate an overall summary from sections."""
        if not sections:
            return f"No relevant information found for the query: {query}"
        
        # Combine content from all sections
        all_content = " ".join(section.content for section in sections if section.content)
        
        # Create a concise summary
        if len(all_content) > 500:
            key_sentences = self.summarizer.extract_key_sentences(all_content, num_sentences=3)
            return " ".join(key_sentences)
        else:
            return all_content
    
    def _extract_key_findings(self, search_results: List[Dict], 
                            sections: List[SummarySection]) -> List[str]:
        """Extract key findings from the analysis."""
        findings = []
        
        # Most relevant sources
        top_sources = sorted(search_results, key=lambda x: x.get('similarity_score', 0.0), reverse=True)[:3]
        if top_sources:
            findings.append(f"Most relevant information found in: {', '.join(set(r.get('source_name', 'Unknown') for r in top_sources))}")
        
        # Key topics
        all_topics = []
        for section in sections:
            all_topics.extend(section.key_points)
        
        if all_topics:
            topic_counts = Counter(all_topics)
            top_topics = [topic for topic, _ in topic_counts.most_common(3)]
            findings.append(f"Key topics identified: {', '.join(top_topics)}")
        
        # Confidence assessment
        avg_confidence = np.mean([section.confidence for section in sections]) if sections else 0.0
        if avg_confidence >= 0.8:
            findings.append("High confidence in the information quality")
        elif avg_confidence >= 0.6:
            findings.append("Moderate confidence in the information quality")
        else:
            findings.append("Limited confidence - consider refining the query")
        
        return findings
    
    def _calculate_confidence(self, search_results: List[Dict], 
                            sections: List[SummarySection]) -> float:
        """Calculate overall confidence in the synthesis."""
        if not search_results:
            return 0.0
        
        # Factors affecting confidence:
        # 1. Average similarity scores
        avg_similarity = np.mean([result.get('similarity_score', 0.0) for result in search_results])
        
        # 2. Number of sources
        num_sources = len(set(result.get('source_name', '') for result in search_results))
        source_factor = min(num_sources / 3.0, 1.0)  # Normalize to max of 3 sources
        
        # 3. Content quality (length and coherence)
        total_content_length = sum(len(section.content) for section in sections)
        content_factor = min(total_content_length / 1000.0, 1.0)  # Normalize to 1000 chars
        
        # Weighted combination
        confidence = (avg_similarity * 0.5 + source_factor * 0.3 + content_factor * 0.2)
        
        return min(confidence, 1.0)
    
    def _extract_topics_from_text(self, text: str) -> Set[str]:
        """Extract topics/keywords from text."""
        # Simple keyword extraction
        words = re.findall(r'\b[A-Z][a-z]+\b|\b[a-z]{4,}\b', text)
        # Filter common words
        topics = {word.lower() for word in words 
                 if word.lower() not in self.summarizer.stop_words and len(word) > 3}
        return topics
    
    def _extract_key_points_from_results(self, results: List[Dict]) -> List[str]:
        """Extract key points from search results."""
        key_points = []
        
        for result in results:
            text = result.get('text', '')
            # Extract sentences that might be key points (simple heuristic)
            sentences = re.split(r'[.!?]+', text)
            for sentence in sentences:
                sentence = sentence.strip()
                if (len(sentence) > 20 and len(sentence) < 200 and 
                    any(word in sentence.lower() for word in ['important', 'key', 'main', 'primary', 'significant'])):
                    key_points.append(sentence)
        
        # Remove duplicates and limit
        unique_points = list(set(key_points))[:5]
        return unique_points
    
    def _section_to_dict(self, section: SummarySection) -> Dict:
        """Convert SummarySection to dictionary."""
        return {
            'title': section.title,
            'content': section.content,
            'sources': section.sources,
            'confidence': section.confidence,
            'key_points': section.key_points
        }
    
    def _create_empty_synthesis(self, query: str) -> Dict:
        """Create an empty synthesis when no results are found."""
        return {
            'query': query,
            'overall_summary': f"No relevant information found for the query: {query}",
            'sections': [],
            'key_findings': ["No information found", "Consider refining the query or adding more documents"],
            'source_analysis': {'sources': [], 'total_sources': 0, 'most_relevant_source': None},
            'confidence': 0.0,
            'total_sources': 0,
            'total_chunks': 0,
            'reasoning_steps': [],
            'generated_at': datetime.now().isoformat()
        }


class ReportGenerator:
    """Generates structured reports from synthesis results."""
    
    def __init__(self):
        self.synthesizer = InformationSynthesizer()
    
    def generate_research_report(self, query: str, synthesis_results: Dict, 
                               reasoning_summary: Dict = None) -> Dict:
        """Generate a comprehensive research report."""
        report = {
            'title': f"Research Report: {query}",
            'executive_summary': synthesis_results.get('overall_summary', ''),
            'query': query,
            'methodology': self._generate_methodology_section(reasoning_summary),
            'findings': self._generate_findings_section(synthesis_results),
            'detailed_analysis': self._generate_detailed_analysis(synthesis_results),
            'sources': self._generate_sources_section(synthesis_results),
            'confidence_assessment': self._generate_confidence_section(synthesis_results),
            'recommendations': self._generate_recommendations(synthesis_results),
            'metadata': {
                'generated_at': datetime.now().isoformat(),
                'total_sources': synthesis_results.get('total_sources', 0),
                'total_chunks_analyzed': synthesis_results.get('total_chunks', 0),
                'overall_confidence': synthesis_results.get('confidence', 0.0)
            }
        }
        
        return report
    
    def _generate_methodology_section(self, reasoning_summary: Dict = None) -> Dict:
        """Generate methodology section."""
        if not reasoning_summary:
            return {
                'approach': 'Single-step semantic search and synthesis',
                'steps': ['Document indexing', 'Semantic search', 'Information synthesis']
            }
        
        return {
            'approach': 'Multi-step reasoning and synthesis',
            'total_steps': reasoning_summary.get('total_steps', 0),
            'completed_steps': reasoning_summary.get('completed_steps', 0),
            'reasoning_steps': [
                {
                    'step': step.get('step_id', ''),
                    'description': step.get('description', ''),
                    'type': step.get('query_type', ''),
                    'confidence': step.get('confidence', 0.0)
                }
                for step in reasoning_summary.get('steps', [])
            ]
        }
    
    def _generate_findings_section(self, synthesis_results: Dict) -> Dict:
        """Generate findings section."""
        return {
            'key_findings': synthesis_results.get('key_findings', []),
            'summary_sections': synthesis_results.get('sections', [])
        }
    
    def _generate_detailed_analysis(self, synthesis_results: Dict) -> Dict:
        """Generate detailed analysis section."""
        sections = synthesis_results.get('sections', [])
        
        analysis = {
            'section_count': len(sections),
            'sections': []
        }
        
        for section in sections:
            analysis['sections'].append({
                'title': section.get('title', ''),
                'content': section.get('content', ''),
                'key_points': section.get('key_points', []),
                'confidence': section.get('confidence', 0.0),
                'source_count': len(section.get('sources', []))
            })
        
        return analysis
    
    def _generate_sources_section(self, synthesis_results: Dict) -> Dict:
        """Generate sources section."""
        source_analysis = synthesis_results.get('source_analysis', {})
        
        return {
            'total_sources': source_analysis.get('total_sources', 0),
            'most_relevant_source': source_analysis.get('most_relevant_source'),
            'source_details': source_analysis.get('sources', [])
        }
    
    def _generate_confidence_section(self, synthesis_results: Dict) -> Dict:
        """Generate confidence assessment section."""
        confidence = synthesis_results.get('confidence', 0.0)
        
        if confidence >= 0.8:
            assessment = "High"
            explanation = "Strong evidence from multiple relevant sources"
        elif confidence >= 0.6:
            assessment = "Moderate"
            explanation = "Good evidence but may benefit from additional sources"
        elif confidence >= 0.4:
            assessment = "Low"
            explanation = "Limited evidence found, consider refining query"
        else:
            assessment = "Very Low"
            explanation = "Insufficient evidence found"
        
        return {
            'overall_confidence': confidence,
            'assessment': assessment,
            'explanation': explanation,
            'factors': [
                f"Source relevance: {confidence:.2f}",
                f"Total sources: {synthesis_results.get('total_sources', 0)}",
                f"Information coverage: {'Comprehensive' if confidence > 0.7 else 'Partial'}"
            ]
        }
    
    def _generate_recommendations(self, synthesis_results: Dict) -> List[str]:
        """Generate recommendations based on the analysis."""
        recommendations = []
        
        confidence = synthesis_results.get('confidence', 0.0)
        total_sources = synthesis_results.get('total_sources', 0)
        
        if confidence < 0.6:
            recommendations.append("Consider refining the query to be more specific")
            recommendations.append("Add more relevant documents to the knowledge base")
        
        if total_sources < 3:
            recommendations.append("Seek additional sources to validate findings")
        
        if confidence >= 0.8:
            recommendations.append("Information quality is high - findings can be considered reliable")
        
        if not recommendations:
            recommendations.append("Results appear comprehensive for the given query")
        
        return recommendations
