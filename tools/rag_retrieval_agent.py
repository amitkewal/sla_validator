from strands import tool
import boto3

RAG_KNOWLEDGEBASE_ID = "your-knowledgebase-id"  # <-- Replace with your KB ID

session = boto3.Session(region_name='us-west-2')

@tool
def rag_retrieval_agent(query: str, retrieval_mode: str = "semantic") -> str:
    """
    Retrieves relevant context from Bedrock Knowledge Base using semantic or hybrid search.
    Args:
        query: The user query.
        retrieval_mode: 'semantic' for semantic search, 'hybrid' for hybrid search.
    Returns:
        Retrieved context as a string.
    """
    try:
        bedrock_runtime = session.client("bedrock-agent-runtime")
        response = bedrock_runtime.retrieve(
            knowledgeBaseId=RAG_KNOWLEDGEBASE_ID,
            retrievalMode=retrieval_mode,
            input=query,
            maxResults=3
        )
        docs = response.get("retrievalResults", [])
        context = "\n\n".join([doc.get("content", "") for doc in docs])
        return context if context else "No relevant context found."
    except Exception as e:
        return f"Error in RAG retrieval: {str(e)}"
