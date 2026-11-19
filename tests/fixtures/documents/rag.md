# Retrieval-Augmented Generation

RAG retrieves evidence before generating an answer. Source identifiers let a reader trace a claim to its document.

```python
def cite(source):
    return f"Evidence: {source}"
```

## Tool boundaries

Model Context Protocol (MCP) provides a common interface for tools and resources. Tool access does not guarantee evidence quality.
