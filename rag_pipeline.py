from indexing import build_index
from retrieval import retrieve_relevant_nodes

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


# Generate grounded answer
def generate_answer(query, nodes):

    context = ""

    for node in nodes:

        context += f"""

        TITLE:
        {node['title']}

        PAGE:
        {node['page']}

        CONTENT:
        {node['raw_content']}
        """

    prompt = f"""
    You are an advanced AI assistant.

    Answer ONLY using provided context.

    Question:
    {query}

    Context:
    {context}

    Requirements:
    - concise
    - grounded
    - structured
    - no hallucinations
    """

    response = llm.invoke([
        HumanMessage(content=prompt)
    ])

    return response.content


# Complete pipeline
def run_vectorless_rag(pdf_path, query):

    document_tree = build_index(pdf_path)

    selected_nodes, reasoning = retrieve_relevant_nodes(
        query,
        document_tree
    )

    final_answer = generate_answer(
        query,
        selected_nodes
    )

    return {
        "nodes": selected_nodes,
        "reasoning": reasoning,
        "answer": final_answer,
        "tree": document_tree
    }