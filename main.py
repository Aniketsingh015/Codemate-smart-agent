#!/usr/bin/env python3
"""
Research Agent - Main Entry Point

A Python-based research agent that works completely offline and can search,
analyze, and synthesize information using local embeddings without relying on external APIs.

Usage:
    python main.py
"""

import os
import sys
import argparse
import logging
from pathlib import Path
from typing import Dict, List

# Add src directory to path
sys.path.insert(0, os.path.join(os.path.dirname(__file__), 'src'))

from src.agent import ResearchAgent

# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)


class ResearchAgentCLI:
    """Command-line interface for the Research Agent."""
    
    def __init__(self):
        self.agent = None
        self.data_dir = "data"
        self.embeddings_dir = "embeddings"
        self.reports_dir = "reports"
    
    def initialize_agent(self, model_name: str = "all-MiniLM-L6-v2", 
                        chunk_size: int = 512, chunk_overlap: int = 50):
        """Initialize the research agent."""
        print("🤖 Initializing Research Agent...")
        print(f"📁 Data directory: {self.data_dir}")
        print(f"🧠 Embeddings directory: {self.embeddings_dir}")
        print(f"📄 Reports directory: {self.reports_dir}")
        print(f"🔤 Model: {model_name}")
        print()
        
        try:
            self.agent = ResearchAgent(
                data_dir=self.data_dir,
                embeddings_dir=self.embeddings_dir,
                reports_dir=self.reports_dir,
                model_name=model_name,
                chunk_size=chunk_size,
                chunk_overlap=chunk_overlap
            )
            print("✅ Research Agent initialized successfully!")
            return True
        except Exception as e:
            print(f"❌ Error initializing agent: {e}")
            return False
    
    def check_data_directory(self) -> bool:
        """Check if data directory exists and has documents."""
        data_path = Path(self.data_dir)
        
        if not data_path.exists():
            print(f"❌ Data directory '{self.data_dir}' does not exist.")
            print(f"📝 Please create it and add your documents (.txt, .md files)")
            return False
        
        # Check for supported files
        supported_files = list(data_path.glob("*.txt")) + list(data_path.glob("*.md"))
        
        if not supported_files:
            print(f"❌ No supported documents found in '{self.data_dir}'")
            print("📝 Please add .txt or .md files to the data directory")
            return False
        
        print(f"✅ Found {len(supported_files)} documents in data directory:")
        for file in supported_files[:5]:  # Show first 5
            print(f"   📄 {file.name}")
        if len(supported_files) > 5:
            print(f"   ... and {len(supported_files) - 5} more")
        print()
        
        return True
    
    def index_documents(self, force_reindex: bool = False):
        """Index documents in the data directory."""
        print("📚 Indexing documents...")
        
        stats = self.agent.index_documents(force_reindex=force_reindex)
        
        if 'error' in stats:
            print(f"❌ Indexing failed: {stats['error']}")
            return False
        
        print(f"✅ Indexing completed!")
        print(f"   📊 Documents processed: {stats.get('documents_processed', 0)}")
        print(f"   🧩 Total chunks: {stats.get('total_vectors', 0)}")
        print(f"   ⏱️  Time taken: {stats.get('indexing_time', 0):.2f} seconds")
        print()
        
        return True
    
    def conduct_research(self, query: str, use_reasoning: bool = True, 
                        export_formats: List[str] = None):
        """Conduct research on a query."""
        print(f"🔍 Researching: '{query}'")
        print(f"🧠 Multi-step reasoning: {'Enabled' if use_reasoning else 'Disabled'}")
        print()
        
        if export_formats is None:
            export_formats = ['markdown', 'pdf']
        
        results = self.agent.research(
            query=query,
            use_reasoning=use_reasoning,
            export_formats=export_formats
        )
        
        if 'error' in results:
            print(f"❌ Research failed: {results['error']}")
            return
        
        # Display results
        self._display_research_results(results)
    
    def _display_research_results(self, results: Dict):
        """Display research results in a formatted way."""
        print("📋 Research Results")
        print("=" * 50)
        
        # Basic info
        metadata = results.get('metadata', {})
        print(f"⏱️  Research time: {metadata.get('research_time', 0):.2f} seconds")
        print(f"🧩 Chunks analyzed: {metadata.get('total_chunks_found', 0)}")
        print(f"🎯 Confidence: {metadata.get('confidence', 0.0):.2f}")
        print(f"🔧 Approach: {results.get('approach', 'unknown')}")
        print()
        
        # Summary
        synthesis = results.get('results', {}).get('synthesis', {})
        summary = synthesis.get('overall_summary', '')
        if summary:
            print("📝 Summary:")
            print("-" * 20)
            print(self._wrap_text(summary, 80))
            print()
        
        # Key findings
        key_findings = synthesis.get('key_findings', [])
        if key_findings:
            print("🔑 Key Findings:")
            print("-" * 20)
            for i, finding in enumerate(key_findings, 1):
                print(f"{i}. {finding}")
            print()
        
        # Sources
        source_analysis = synthesis.get('source_analysis', {})
        if source_analysis:
            print(f"📚 Sources ({source_analysis.get('total_sources', 0)} total):")
            print("-" * 20)
            sources = source_analysis.get('sources', [])[:3]  # Top 3
            for source in sources:
                name = source.get('name', 'Unknown')
                relevance = source.get('relevance_score', 0.0)
                chunks = source.get('chunk_count', 0)
                print(f"   📄 {name} (Relevance: {relevance:.2f}, Chunks: {chunks})")
            print()
        
        # Reasoning steps (if multi-step)
        if results.get('approach') == 'multi-step reasoning':
            reasoning_summary = results.get('results', {}).get('reasoning_summary', {})
            steps = reasoning_summary.get('steps', [])
            if steps:
                print(f"🧠 Reasoning Steps ({len(steps)} total):")
                print("-" * 20)
                for step in steps:
                    status = "✅" if step.get('completed') else "❌"
                    confidence = step.get('confidence', 0.0)
                    print(f"   {status} {step.get('step_id', 'Unknown')} (Confidence: {confidence:.2f})")
                    print(f"      {step.get('description', 'No description')}")
                print()
        
        # Exported files
        exported_files = results.get('exported_files', {})
        if exported_files:
            print("💾 Exported Files:")
            print("-" * 20)
            for format_type, file_path in exported_files.items():
                print(f"   📄 {format_type.upper()}: {file_path}")
            print()
    
    def interactive_mode(self):
        """Run in interactive mode."""
        print("🎯 Interactive Research Mode")
        print("Type 'help' for commands, 'quit' to exit")
        print()
        
        while True:
            try:
                user_input = input("🔍 Enter your research query (or command): ").strip()
                
                if not user_input:
                    continue
                
                if user_input.lower() in ['quit', 'exit', 'q']:
                    print("👋 Goodbye!")
                    break
                
                elif user_input.lower() == 'help':
                    self._show_help()
                
                elif user_input.lower() == 'status':
                    self._show_status()
                
                elif user_input.lower().startswith('reindex'):
                    force = 'force' in user_input.lower()
                    self.index_documents(force_reindex=force)
                
                elif user_input.lower().startswith('simple:'):
                    query = user_input[7:].strip()
                    if query:
                        self.conduct_research(query, use_reasoning=False)
                
                else:
                    # Regular research query
                    self.conduct_research(user_input, use_reasoning=True)
                
                print()
                
            except KeyboardInterrupt:
                print("\n👋 Goodbye!")
                break
            except Exception as e:
                print(f"❌ Error: {e}")
                print()
    
    def _show_help(self):
        """Show help information."""
        print("📖 Available Commands:")
        print("-" * 30)
        print("  help          - Show this help")
        print("  status        - Show system status")
        print("  reindex       - Reindex documents")
        print("  reindex force - Force reindex (rebuild)")
        print("  simple: <query> - Simple search (no reasoning)")
        print("  quit/exit/q   - Exit the program")
        print()
        print("💡 Tips:")
        print("  - Just type your question for multi-step reasoning")
        print("  - Use specific, clear questions for best results")
        print("  - Add more documents to data/ for better coverage")
        print()
    
    def _show_status(self):
        """Show system status."""
        if not self.agent:
            print("❌ Agent not initialized")
            return
        
        status = self.agent.get_system_status()
        
        print("📊 System Status:")
        print("-" * 20)
        
        storage = status.get('storage', {})
        print(f"🧩 Indexed chunks: {storage.get('total_vectors', 0)}")
        print(f"📚 Sources: {status.get('sources', {}).get('count', 0)}")
        print(f"📄 Exported reports: {status.get('exported_reports', {}).get('count', 0)}")
        print()
        
        # Show recent reports
        recent_reports = status.get('exported_reports', {}).get('recent', [])
        if recent_reports:
            print("📄 Recent Reports:")
            for report in recent_reports[:3]:
                print(f"   📄 {report.get('filename', 'Unknown')} ({report.get('format', 'unknown')})")
            print()
    
    def _wrap_text(self, text: str, width: int) -> str:
        """Wrap text to specified width."""
        import textwrap
        return '\n'.join(textwrap.wrap(text, width=width))


def main():
    """Main function."""
    parser = argparse.ArgumentParser(
        description="Research Agent - Offline AI Research Assistant",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  python main.py                          # Interactive mode
  python main.py --query "What is AI?"    # Single query
  python main.py --reindex                # Reindex documents
  python main.py --simple                 # Use simple search
        """
    )
    
    parser.add_argument('--query', '-q', type=str, help='Research query')
    parser.add_argument('--reindex', action='store_true', help='Reindex documents before research')
    parser.add_argument('--force-reindex', action='store_true', help='Force reindex (rebuild)')
    parser.add_argument('--simple', action='store_true', help='Use simple search (no reasoning)')
    parser.add_argument('--model', type=str, default='all-MiniLM-L6-v2', help='SentenceTransformer model name')
    parser.add_argument('--chunk-size', type=int, default=512, help='Text chunk size')
    parser.add_argument('--chunk-overlap', type=int, default=50, help='Chunk overlap size')
    parser.add_argument('--no-pdf', action='store_true', help='Skip PDF export')
    
    args = parser.parse_args()
    
    # Create CLI instance
    cli = ResearchAgentCLI()
    
    # Check data directory
    if not cli.check_data_directory():
        return 1
    
    # Initialize agent
    if not cli.initialize_agent(
        model_name=args.model,
        chunk_size=args.chunk_size,
        chunk_overlap=args.chunk_overlap
    ):
        return 1
    
    # Handle reindexing
    if args.reindex or args.force_reindex:
        if not cli.index_documents(force_reindex=args.force_reindex):
            return 1
    else:
        # Check if index exists
        status = cli.agent.get_system_status()
        if status.get('storage', {}).get('total_vectors', 0) == 0:
            print("📚 No documents indexed. Indexing now...")
            if not cli.index_documents():
                return 1
    
    # Handle single query
    if args.query:
        export_formats = ['markdown']
        if not args.no_pdf:
            export_formats.append('pdf')
        
        cli.conduct_research(
            query=args.query,
            use_reasoning=not args.simple,
            export_formats=export_formats
        )
    else:
        # Interactive mode
        cli.interactive_mode()
    
    return 0


if __name__ == "__main__":
    sys.exit(main())
