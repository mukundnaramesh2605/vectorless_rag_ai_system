import re

from llm import ask

TOP_K = 2


# Read node IDs in the order the model gave them. Tolerates markdown such as
# "**Node ID:** 3", and never confuses node 1 with node 10.
def parse_node_ids(reasoning, valid_ids):

    # Also reads lists such as "Node IDs: 3, 5"
    found = re.findall(
        r"Node\s*IDs?\W*?(\d+(?:\s*(?:,|and|&)\s*\d+)*)",
        reasoning,
        flags=re.IGNORECASE
    )

    ids = []

    for value in map(int, re.findall(r"\d+", " ".join(found))):

        if value in valid_ids and value not in ids:
            ids.append(value)

    return ids[:TOP_K]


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

    Select the TOP {TOP_K} most relevant nodes.

    Explain WHY they are relevant.

    If no node is relevant, reply with NONE and do not list any node.

    Return format:

    Node ID: <number>
    Reason: ...

    Metadata:
    {metadata_text}
    """

    reasoning = ask(prompt)

    nodes_by_id = {node["node_id"]: node for node in document_tree}

    selected_nodes = [nodes_by_id[i] for i in parse_node_ids(reasoning, nodes_by_id)]

    return selected_nodes, reasoning
