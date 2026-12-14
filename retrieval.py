from langchain_openai import ChatOpenAI
from langchain_core.messages import HumanMessage

from dotenv import load_dotenv

import os

load_dotenv()

llm = ChatOpenAI(
    model=os.getenv("LLM_MODEL", "google/gemma-4-31b-it:free"),
    api_key=os.getenv("OPENROUTER_API_KEY"),
    base_url=os.getenv("LLM_BASE_URL", "https://openrouter.ai/api/v1"),
    temperature=0
)


# Intelligent retrieval
def retrieve_relevant_nodes(query, document_tree):

    metadata_text = ""

    for node in document_tree:

        metadata_text += f"""

        Node ID: {node['node_id']}

        Title:
        {node['title']}

        Metadata:
        {node['metadata']}
        """

    prompt = f"""
    You are a reasoning retrieval system.

    User Question:
    {query}

    Analyze all nodes carefully.

    Select the TOP 2 most relevant nodes.

    Explain WHY they are relevant.

    Return format:

    Node ID: X
    Reason: ...

    Metadata:
    {metadata_text}
    """

    response = llm.invoke([
        HumanMessage(content=prompt)
    ])

    reasoning = response.content

    selected_nodes = []

    for node in document_tree:

        if f"Node ID: {node['node_id']}" in reasoning:
            selected_nodes.append(node)

    return selected_nodes, reasoning