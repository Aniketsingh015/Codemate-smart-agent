# Research Agent - Offline AI Research Assistant

A Python-based research agent that works completely offline and can search, analyze, and synthesize information using local embeddings without relying on external APIs.

## Features

- **Offline Operation**: No external API calls required
- **Local Embeddings**: Uses SentenceTransformers for document embedding
- **Efficient Storage**: FAISS-based vector storage for fast similarity search
- **Multi-step Reasoning**: Breaks down complex queries into smaller tasks
- **Intelligent Synthesis**: Combines results from multiple sources
- **Export Options**: Generate reports in Markdown and PDF formats
- **Interactive Mode**: Command-line interface for easy interaction

## Tech Stack

- **Python 3.9+**
- **sentence-transformers**: For generating embeddings
- **faiss-cpu**: For efficient vector similarity search
- **transformers**: For advanced NLP capabilities
- **reportlab**: For PDF generation
- **markdown**: For Markdown processing

## Installation

1. Clone or download this repository
2. Install dependencies:

```bash
pip install -r requirements.txt
```

## Quick Start

1. **Add Documents**: Place your research documents (.txt or .md files) in the `data/` directory

2. **Run the Agent**:
```bash
python main.py
```

3. **Index Documents**: The system will automatically index your documents on first run

4. **Ask Questions**: Enter your research queries in the interactive mode

## Usage Examples

### Interactive Mode
```bash
python main.py
```

### Single Query
```bash
python main.py --query "What are the benefits of renewable energy?"
```

### Simple Search (No Reasoning)
```bash
python main.py --query "Define artificial intelligence" --simple
```

### Force Reindex
```bash
python main.py --force-reindex
```

## Directory Structure

```
research-agent/
├── data/                   # Input documents (.txt, .md)
├── embeddings/            # FAISS indexes and metadata
├── reports/               # Generated reports (Markdown, PDF)
├── src/                   # Source code modules
│   ├── embeddings.py      # Document processing and embedding
│   ├── storage.py         # FAISS vector storage
│   ├── reasoning.py       # Query decomposition and reasoning
│   ├── summarization.py   # Information synthesis
│   ├── export.py          # Report generation
│   └── agent.py           # Main orchestrator
├── main.py                # Entry point
├── requirements.txt       # Dependencies
└── README.md             # This file
```

## How It Works

### 1. Document Processing
- Loads documents from the `data/` directory
- Splits text into overlapping chunks for better context
- Generates embeddings using SentenceTransformers
- Stores embeddings in FAISS index for fast retrieval

### 2. Query Processing
- Analyzes query type (factual, comparative, analytical, etc.)
- Decomposes complex queries into simpler sub-queries
- Plans multi-step reasoning approach

### 3. Information Retrieval
- Generates query embeddings
- Performs semantic search using FAISS
- Retrieves most relevant document chunks

### 4. Synthesis and Reasoning
- Combines information from multiple sources
- Applies multi-step reasoning for complex queries
- Generates confidence scores for results

### 5. Report Generation
- Creates structured summaries
- Explains reasoning steps
- Exports to Markdown and PDF formats

## Configuration Options

### Model Selection
Choose different SentenceTransformer models:
```bash
python main.py --model "all-mpnet-base-v2"  # Higher quality, slower
python main.py --model "all-MiniLM-L6-v2"   # Default, balanced
```

### Chunk Size
Adjust text chunking parameters:
```bash
python main.py --chunk-size 256 --chunk-overlap 25  # Smaller chunks
python main.py --chunk-size 1024 --chunk-overlap 100  # Larger chunks
```

## Interactive Commands

In interactive mode, you can use these commands:

- `help` - Show available commands
- `status` - Display system status
- `reindex` - Reindex documents
- `reindex force` - Force complete reindex
- `simple: <query>` - Use simple search without reasoning
- `quit` / `exit` / `q` - Exit the program

## Advanced Features

### Multi-step Reasoning
The system automatically breaks down complex queries:

**Query**: "Compare renewable energy sources and their environmental impact"

**Reasoning Steps**:
1. Find information about different renewable energy sources
2. Find information about environmental impacts
3. Synthesize comparison between sources and impacts

### Query Refinement
Get suggestions to improve your queries:
```python
from src.agent import ResearchAgent

agent = ResearchAgent("data", "embeddings", "reports")
results = agent.research("your query")
suggestions = agent.interactive_query_refinement("your query", results)
```

### Reasoning Explanation
Understand how the system processed your query:
```python
explanation = agent.explain_reasoning(results)
```

## Supported Document Formats

Currently supported:
- `.txt` - Plain text files
- `.md` - Markdown files

## Performance Tips

1. **Document Quality**: Use well-structured, informative documents
2. **Query Specificity**: More specific queries yield better results
3. **Document Size**: Optimal document size is 1-10 pages per file
4. **Index Management**: Reindex when adding many new documents

## Troubleshooting

### No Results Found
- Check if documents are in the `data/` directory
- Ensure documents are in supported formats (.txt, .md)
- Try reindexing: `python main.py --force-reindex`
- Make queries more specific or general

### Low Confidence Scores
- Add more relevant documents to your knowledge base
- Refine your query to be more specific
- Check if the information exists in your documents

### Memory Issues
- Reduce chunk size: `--chunk-size 256`
- Use a smaller model: `--model "all-MiniLM-L6-v2"`
- Process fewer documents at once

## Example Queries

### Factual Questions
- "What is machine learning?"
- "Define photosynthesis"
- "Who invented the telephone?"

### Comparative Questions
- "Compare Python and Java programming languages"
- "What are the differences between solar and wind energy?"

### Analytical Questions
- "Why is climate change a global concern?"
- "How does artificial intelligence impact society?"

### Procedural Questions
- "How to implement a neural network?"
- "Steps to start a business"

## API Usage

You can also use the Research Agent programmatically:

```python
from src.agent import ResearchAgent

# Initialize agent
agent = ResearchAgent(
    data_dir="data",
    embeddings_dir="embeddings", 
    reports_dir="reports"
)

# Index documents
stats = agent.index_documents()

# Conduct research
results = agent.research(
    query="Your research question",
    use_reasoning=True,
    export_formats=['markdown', 'pdf']
)

# Get system status
status = agent.get_system_status()
```

## Contributing

This is a self-contained research tool. To extend functionality:

1. Add new document processors in `src/embeddings.py`
2. Implement new reasoning strategies in `src/reasoning.py`
3. Add export formats in `src/export.py`
4. Enhance synthesis algorithms in `src/summarization.py`

## License

This project is provided as-is for educational and research purposes.

## Limitations

- Currently supports only English text
- Limited to text-based documents
- Requires sufficient RAM for large document collections
- No real-time learning or updates

## Future Enhancements

- Support for PDF and DOCX files
- Multi-language support
- Web interface
- Integration with external knowledge bases
- Advanced visualization of reasoning steps
