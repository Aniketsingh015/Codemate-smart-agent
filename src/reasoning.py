"""
Reasoning module for query decomposition and multi-step reasoning.
Handles breaking down complex queries into smaller, manageable tasks.
"""

import re
import logging
from typing import List, Dict, Tuple, Optional, Set
from dataclasses import dataclass
from enum import Enum
import json

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


class QueryType(Enum):
    """Types of queries the system can handle."""
    FACTUAL = "factual"           # Simple fact-finding
    COMPARATIVE = "comparative"   # Comparing multiple entities
    ANALYTICAL = "analytical"     # Analysis and interpretation
    SYNTHESIS = "synthesis"       # Combining multiple sources
    PROCEDURAL = "procedural"     # How-to questions
    CAUSAL = "causal"            # Cause and effect


@dataclass
class SubQuery:
    """Represents a sub-query in the decomposition."""
    id: str
    text: str
    query_type: QueryType
    priority: int
    dependencies: List[str]
    keywords: List[str]
    expected_sources: int = 3


@dataclass
class ReasoningStep:
    """Represents a step in the reasoning process."""
    step_id: str
    description: str
    sub_query: SubQuery
    results: List[Dict] = None
    confidence: float = 0.0
    completed: bool = False


class QueryAnalyzer:
    """Analyzes and classifies queries."""
    
    def __init__(self):
        self.factual_patterns = [
            r'\bwhat is\b', r'\bwho is\b', r'\bwhen did\b', r'\bwhere is\b',
            r'\bhow many\b', r'\bdefine\b', r'\bexplain\b'
        ]
        
        self.comparative_patterns = [
            r'\bcompare\b', r'\bversus\b', r'\bvs\b', r'\bdifference\b',
            r'\bsimilar\b', r'\bbetter\b', r'\bworse\b', r'\bcontrast\b'
        ]
        
        self.analytical_patterns = [
            r'\banalyze\b', r'\bevaluate\b', r'\bassess\b', r'\bexamine\b',
            r'\bwhy\b', r'\bhow does\b', r'\bimpact\b', r'\beffect\b'
        ]
        
        self.synthesis_patterns = [
            r'\bsummarize\b', r'\boverview\b', r'\bcombine\b', r'\bintegrate\b',
            r'\brelationship\b', r'\bconnection\b'
        ]
        
        self.procedural_patterns = [
            r'\bhow to\b', r'\bsteps\b', r'\bprocess\b', r'\bmethod\b',
            r'\bprocedure\b', r'\bguide\b', r'\btutorial\b'
        ]
        
        self.causal_patterns = [
            r'\bcause\b', r'\breason\b', r'\bwhy\b', r'\bresult\b',
            r'\blead to\b', r'\bdue to\b', r'\bbecause\b'
        ]
    
    def classify_query(self, query: str) -> QueryType:
        """Classify the type of query."""
        query_lower = query.lower()
        
        # Count matches for each type
        scores = {
            QueryType.FACTUAL: sum(1 for pattern in self.factual_patterns 
                                 if re.search(pattern, query_lower)),
            QueryType.COMPARATIVE: sum(1 for pattern in self.comparative_patterns 
                                     if re.search(pattern, query_lower)),
            QueryType.ANALYTICAL: sum(1 for pattern in self.analytical_patterns 
                                    if re.search(pattern, query_lower)),
            QueryType.SYNTHESIS: sum(1 for pattern in self.synthesis_patterns 
                                   if re.search(pattern, query_lower)),
            QueryType.PROCEDURAL: sum(1 for pattern in self.procedural_patterns 
                                    if re.search(pattern, query_lower)),
            QueryType.CAUSAL: sum(1 for pattern in self.causal_patterns 
                                if re.search(pattern, query_lower))
        }
        
        # Return the type with highest score, default to analytical
        max_score = max(scores.values())
        if max_score == 0:
            return QueryType.ANALYTICAL
        
        return max(scores, key=scores.get)
    
    def extract_keywords(self, query: str) -> List[str]:
        """Extract important keywords from the query."""
        # Remove common stop words and extract meaningful terms
        stop_words = {
            'the', 'a', 'an', 'and', 'or', 'but', 'in', 'on', 'at', 'to', 'for',
            'of', 'with', 'by', 'is', 'are', 'was', 'were', 'be', 'been', 'being',
            'have', 'has', 'had', 'do', 'does', 'did', 'will', 'would', 'could',
            'should', 'may', 'might', 'can', 'what', 'how', 'when', 'where', 'why',
            'who', 'which', 'that', 'this', 'these', 'those'
        }
        
        # Extract words (alphanumeric sequences)
        words = re.findall(r'\b[a-zA-Z][a-zA-Z0-9]*\b', query.lower())
        
        # Filter out stop words and short words
        keywords = [word for word in words 
                   if word not in stop_words and len(word) > 2]
        
        # Remove duplicates while preserving order
        seen = set()
        unique_keywords = []
        for keyword in keywords:
            if keyword not in seen:
                seen.add(keyword)
                unique_keywords.append(keyword)
        
        return unique_keywords


class QueryDecomposer:
    """Decomposes complex queries into simpler sub-queries."""
    
    def __init__(self):
        self.analyzer = QueryAnalyzer()
    
    def decompose_query(self, query: str) -> List[SubQuery]:
        """Decompose a complex query into sub-queries."""
        query_type = self.analyzer.classify_query(query)
        keywords = self.analyzer.extract_keywords(query)
        
        logger.info(f"Decomposing query: '{query}' (Type: {query_type.value})")
        
        if query_type == QueryType.COMPARATIVE:
            return self._decompose_comparative(query, keywords)
        elif query_type == QueryType.SYNTHESIS:
            return self._decompose_synthesis(query, keywords)
        elif query_type == QueryType.ANALYTICAL:
            return self._decompose_analytical(query, keywords)
        elif query_type == QueryType.PROCEDURAL:
            return self._decompose_procedural(query, keywords)
        elif query_type == QueryType.CAUSAL:
            return self._decompose_causal(query, keywords)
        else:  # FACTUAL
            return self._decompose_factual(query, keywords)
    
    def _decompose_comparative(self, query: str, keywords: List[str]) -> List[SubQuery]:
        """Decompose comparative queries."""
        sub_queries = []
        
        # Try to identify entities being compared
        entities = self._extract_entities(query, keywords)
        
        if len(entities) >= 2:
            # Create sub-queries for each entity
            for i, entity in enumerate(entities):
                sub_queries.append(SubQuery(
                    id=f"comp_{i+1}",
                    text=f"What are the key characteristics and properties of {entity}?",
                    query_type=QueryType.FACTUAL,
                    priority=1,
                    dependencies=[],
                    keywords=[entity] + [kw for kw in keywords if kw != entity.lower()]
                ))
            
            # Create synthesis sub-query
            sub_queries.append(SubQuery(
                id="comp_synthesis",
                text=f"Compare and contrast {' and '.join(entities)}",
                query_type=QueryType.SYNTHESIS,
                priority=2,
                dependencies=[sq.id for sq in sub_queries],
                keywords=keywords
            ))
        else:
            # Fallback to general approach
            sub_queries.append(SubQuery(
                id="comp_general",
                text=query,
                query_type=QueryType.COMPARATIVE,
                priority=1,
                dependencies=[],
                keywords=keywords
            ))
        
        return sub_queries
    
    def _decompose_synthesis(self, query: str, keywords: List[str]) -> List[SubQuery]:
        """Decompose synthesis queries."""
        sub_queries = []
        
        # Create sub-queries for different aspects
        main_topics = self._identify_main_topics(keywords)
        
        for i, topic in enumerate(main_topics):
            sub_queries.append(SubQuery(
                id=f"synth_{i+1}",
                text=f"Find information about {topic} related to {' '.join(keywords[:3])}",
                query_type=QueryType.FACTUAL,
                priority=1,
                dependencies=[],
                keywords=[topic] + keywords
            ))
        
        # Create final synthesis
        sub_queries.append(SubQuery(
            id="synth_final",
            text=f"Synthesize information about {' and '.join(main_topics)}",
            query_type=QueryType.SYNTHESIS,
            priority=2,
            dependencies=[sq.id for sq in sub_queries],
            keywords=keywords
        ))
        
        return sub_queries
    
    def _decompose_analytical(self, query: str, keywords: List[str]) -> List[SubQuery]:
        """Decompose analytical queries."""
        sub_queries = []
        
        # Background information
        sub_queries.append(SubQuery(
            id="anal_background",
            text=f"What is the background and context of {' '.join(keywords[:2])}?",
            query_type=QueryType.FACTUAL,
            priority=1,
            dependencies=[],
            keywords=keywords
        ))
        
        # Detailed analysis
        sub_queries.append(SubQuery(
            id="anal_details",
            text=f"What are the key factors and details about {' '.join(keywords[:2])}?",
            query_type=QueryType.FACTUAL,
            priority=1,
            dependencies=[],
            keywords=keywords
        ))
        
        # Analysis synthesis
        sub_queries.append(SubQuery(
            id="anal_synthesis",
            text=query,
            query_type=QueryType.ANALYTICAL,
            priority=2,
            dependencies=["anal_background", "anal_details"],
            keywords=keywords
        ))
        
        return sub_queries
    
    def _decompose_procedural(self, query: str, keywords: List[str]) -> List[SubQuery]:
        """Decompose procedural queries."""
        return [SubQuery(
            id="proc_main",
            text=query,
            query_type=QueryType.PROCEDURAL,
            priority=1,
            dependencies=[],
            keywords=keywords,
            expected_sources=5  # Procedures often need more sources
        )]
    
    def _decompose_causal(self, query: str, keywords: List[str]) -> List[SubQuery]:
        """Decompose causal queries."""
        sub_queries = []
        
        # Background
        sub_queries.append(SubQuery(
            id="causal_background",
            text=f"What is the background of {' '.join(keywords[:2])}?",
            query_type=QueryType.FACTUAL,
            priority=1,
            dependencies=[],
            keywords=keywords
        ))
        
        # Causal analysis
        sub_queries.append(SubQuery(
            id="causal_analysis",
            text=query,
            query_type=QueryType.CAUSAL,
            priority=2,
            dependencies=["causal_background"],
            keywords=keywords
        ))
        
        return sub_queries
    
    def _decompose_factual(self, query: str, keywords: List[str]) -> List[SubQuery]:
        """Decompose factual queries."""
        return [SubQuery(
            id="fact_main",
            text=query,
            query_type=QueryType.FACTUAL,
            priority=1,
            dependencies=[],
            keywords=keywords
        )]
    
    def _extract_entities(self, query: str, keywords: List[str]) -> List[str]:
        """Extract entities that might be compared."""
        # Simple heuristic: look for capitalized words or quoted terms
        entities = []
        
        # Find quoted terms
        quoted = re.findall(r'"([^"]*)"', query)
        entities.extend(quoted)
        
        # Find capitalized words (potential proper nouns)
        capitalized = re.findall(r'\b[A-Z][a-z]+\b', query)
        entities.extend(capitalized)
        
        # If no entities found, use first few keywords
        if not entities and len(keywords) >= 2:
            entities = keywords[:2]
        
        return list(set(entities))  # Remove duplicates
    
    def _identify_main_topics(self, keywords: List[str]) -> List[str]:
        """Identify main topics from keywords."""
        # Simple approach: return first few keywords as topics
        return keywords[:min(3, len(keywords))]


class ReasoningEngine:
    """Main reasoning engine that orchestrates the query decomposition and execution."""
    
    def __init__(self):
        self.decomposer = QueryDecomposer()
        self.reasoning_steps = []
    
    def plan_reasoning(self, query: str) -> List[ReasoningStep]:
        """Create a reasoning plan for the given query."""
        sub_queries = self.decomposer.decompose_query(query)
        
        reasoning_steps = []
        for sub_query in sub_queries:
            step = ReasoningStep(
                step_id=sub_query.id,
                description=f"Execute sub-query: {sub_query.text}",
                sub_query=sub_query
            )
            reasoning_steps.append(step)
        
        self.reasoning_steps = reasoning_steps
        logger.info(f"Created reasoning plan with {len(reasoning_steps)} steps")
        
        return reasoning_steps
    
    def get_next_steps(self) -> List[ReasoningStep]:
        """Get the next steps that can be executed (dependencies satisfied)."""
        next_steps = []
        
        for step in self.reasoning_steps:
            if step.completed:
                continue
            
            # Check if all dependencies are satisfied
            dependencies_satisfied = all(
                any(s.step_id == dep_id and s.completed for s in self.reasoning_steps)
                for dep_id in step.sub_query.dependencies
            ) if step.sub_query.dependencies else True
            
            if dependencies_satisfied:
                next_steps.append(step)
        
        return next_steps
    
    def mark_step_completed(self, step_id: str, results: List[Dict], confidence: float = 0.0):
        """Mark a reasoning step as completed with results."""
        for step in self.reasoning_steps:
            if step.step_id == step_id:
                step.results = results
                step.confidence = confidence
                step.completed = True
                logger.info(f"Completed reasoning step: {step_id}")
                break
    
    def get_step_results(self, step_id: str) -> Optional[List[Dict]]:
        """Get results from a completed step."""
        for step in self.reasoning_steps:
            if step.step_id == step_id and step.completed:
                return step.results
        return None
    
    def is_reasoning_complete(self) -> bool:
        """Check if all reasoning steps are completed."""
        return all(step.completed for step in self.reasoning_steps)
    
    def get_reasoning_summary(self) -> Dict:
        """Get a summary of the reasoning process."""
        completed_steps = sum(1 for step in self.reasoning_steps if step.completed)
        total_steps = len(self.reasoning_steps)
        
        return {
            'total_steps': total_steps,
            'completed_steps': completed_steps,
            'progress': completed_steps / total_steps if total_steps > 0 else 0,
            'steps': [
                {
                    'step_id': step.step_id,
                    'description': step.description,
                    'query_type': step.sub_query.query_type.value,
                    'completed': step.completed,
                    'confidence': step.confidence,
                    'results_count': len(step.results) if step.results else 0
                }
                for step in self.reasoning_steps
            ]
        }
