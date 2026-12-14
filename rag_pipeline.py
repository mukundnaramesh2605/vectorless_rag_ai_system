from indexing import build_index
from retrieval import retrieve_relevant_nodes

from llm import ask

NOT_FOUND = "I could not find this in the document."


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
    - if the context does not answer the question, reply exactly: {NOT_FOUND}
    """

    return ask(prompt)


# Complete pipeline
def run_vectorless_rag(pdf_path, query):

    document_tree = build_index(pdf_path)

    selected_nodes, reasoning = retrieve_relevant_nodes(
        query,
        document_tree
    )

    # With no relevant section there is nothing to ground an answer in
    final_answer = generate_answer(
        query,
        selected_nodes
    ) if selected_nodes else NOT_FOUND

    return {
        "nodes": selected_nodes,
        "reasoning": reasoning,
        "answer": final_answer,
        "tree": document_tree
    }