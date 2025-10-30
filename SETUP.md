# ATAI Chatbot Setup Guide

## Overview
This chatbot uses a knowledge graph and embeddings to answer questions about movies. It integrates with the Speakeasy platform for real-time chat interactions.

## Prerequisites

### 1. Required Files
Ensure you have the following dataset files (add to `.gitignore` as they are large):

- `Datasets/14_graph.ttl` - Knowledge graph in Turtle format
- `Datasets/ddis-graph-embeddings/entity_embeds.npy` - Entity embeddings (~158,901 entities)
- `Datasets/ddis-graph-embeddings/relation_embeds.npy` - Relation embeddings
- `Datasets/ddis-graph-embeddings/entity_ids.del` - Entity ID mappings
- `Datasets/ddis-graph-embeddings/relation_ids.del` - Relation ID mappings

### 2. Python Dependencies
Install required packages:

```bash
pip install -r requirements.txt
pip install spacy numpy scikit-learn rapidfuzz rdflib
```

### 3. spaCy Models
Download the required spaCy language models:

```bash
python -m spacy download en_core_web_trf
python -m spacy download en_core_web_sm
```

## Configuration

### Method 1: Configuration File (Recommended)

1. Copy the example configuration file:
   ```bash
   cp config.example.py config.py
   ```

2. Edit `config.py` and fill in your credentials:
   ```python
   SPEAKEASY_USERNAME = "your-username"
   SPEAKEASY_PASSWORD = "your-password"
   GRAPH_FILE_PATH = "Datasets/14_graph.ttl"
   ```

3. **IMPORTANT**: Never commit `config.py` to version control (it's already in `.gitignore`)

### Method 2: Command Line Arguments

Run the bot with credentials as arguments:

```bash
python usecases/demo_bot.py --username your-username --password your-password
```

Optional: Specify a custom graph file path:
```bash
python usecases/demo_bot.py --username user --password pass --graph-file path/to/graph.ttl
```

## Running the Bot

Once configured, start the bot:

```bash
cd usecases
python demo_bot.py
```

The bot will:
1. Validate all required files exist
2. Connect to Speakeasy and authenticate
3. Load the knowledge graph in the background
4. Load entity embeddings
5. Start listening for messages in active chatrooms

## Features

### Query Types Supported

1. **Director queries**:
   - "Who directed The Matrix?"
   - "Director of Inception?"

2. **Screenwriter queries**:
   - "Who wrote The Matrix?"
   - "Screenwriter of Pulp Fiction?"

3. **Release date queries**:
   - "When was The Matrix released?"
   - "Release date of Inception?"

4. **General queries** (uses embeddings only):
   - "Tell me about The Matrix"
   - Returns similar movies based on embeddings

### Response Format

The bot provides two types of answers:
- **Factual Answer**: From the knowledge graph (SPARQL query)
- **Embedding Answer**: Similar entities based on vector similarity

Example:
```
Factual Answer: The director of 'The Matrix' is Lana Wachowski, Lilly Wachowski.

(Embedding Answer) Entities similar to 'The Matrix':
1. The Matrix Reloaded (Similarity: 0.89)
2. The Matrix Revolutions (Similarity: 0.87)
3. The Animatrix (Similarity: 0.82)
```

## Troubleshooting

### Missing Files Error
```
Error: Graph file not found: Datasets/14_graph.ttl
```
**Solution**: Ensure all dataset files are present in the `Datasets/` directory.

### spaCy Model Not Found
```
Error: spaCy model 'en_core_web_trf' not found
```
**Solution**:
```bash
python -m spacy download en_core_web_trf
```

### Authentication Error
```
Error during Speakeasy login: Unauthorized
```
**Solution**: Check your username and password in `config.py` or command line arguments.

### SPARQL Query Errors
If SPARQL queries return no results, the issue might be:
1. Entity name spelling/formatting
2. Entity not present in the knowledge graph
3. The bot will fall back to providing similar entities via embeddings

## Security Notes

⚠️ **NEVER commit credentials to version control**
- Use `config.py` (already in `.gitignore`)
- Or use environment variables
- Or pass via command line arguments

## Architecture

```
demo_bot.py (Agent)
├── Speakeasy Integration
│   ├── Authentication
│   ├── Chatroom management
│   └── Message handling
├── Knowledge Graph (SPARQL)
│   ├── Director queries (P57)
│   ├── Screenwriter queries (P58)
│   ├── Release date queries (P577)
│   └── Descriptions (schema.org)
└── Embeddings (Vector Similarity)
    ├── Entity vector lookup
    ├── Cosine similarity
    └── Top-N similar entities

embedding_handler_v2.py
├── Load embeddings (.npy files)
├── Load ID mappings (.del files)
├── Entity label resolution
└── Fuzzy matching with rapidfuzz
```

## Development

### Adding New Query Types

1. Add detection logic in `handle_query()` method
2. Create a new `get_<property>()` method
3. Add appropriate SPARQL query with the Wikidata property

Example for adding "cast" queries:
```python
def get_cast(self, entity_label):
    entity_label_lower = entity_label.lower()
    sparql_query = f'''
    PREFIX rdfs: <http://www.w3.org/2000/01/rdf-schema#>
    PREFIX ns1: <http://www.wikidata.org/prop/direct/>

    SELECT ?castLabel WHERE {{
        ?film rdfs:label ?label .
        FILTER (LCASE(str(?label)) = "{entity_label_lower}" && lang(?label) = "en") .

        ?film ns1:P161 ?cast .  # P161 is "cast member"
        ?cast rdfs:label ?castLabel .
        FILTER (lang(?castLabel) = "en")
    }}
    '''
    return self.execute_sparql_query(sparql_query)
```

### Wikidata Properties Reference

Common properties for movies:
- P57: director
- P58: screenwriter
- P161: cast member
- P577: publication date
- P1476: title
- P364: original language

## License

This is a university project for educational purposes.
