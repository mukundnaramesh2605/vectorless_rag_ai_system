from langchain_openai import ChatOpenAI
from langchain_core.messages import HumanMessage

from utils import (
    load_pdf,
    extract_sections,
    save_json,
    load_json
)

from dotenv import load_dotenv

import os

load_dotenv()

INDEX_PATH = "generated_index/document_index.json"

llm = ChatOpenAI(
    model=os.getenv("LLM_MODEL", "google/gemma-4-31b-it:free"),
    api_key=os.getenv("OPENROUTER_API_KEY"),
    base_url=os.getenv("LLM_BASE_URL", "https://openrouter.ai/api/v1"),
    temperature=0
)


# Generate metadata
def generate_metadata(section):

    prompt = f"""
    Analyze this section.

    Return:
    1. Short Summary
    2. Main Topics

    Keep response concise.

    Section:
    {section}
    """

    response = llm.invoke([
        HumanMessage(content=prompt)
    ])

    return response.content


# Build vectorless index
def build_index(pdf_path):

    # CACHE SYSTEM
    if os.path.exists(INDEX_PATH):

        return load_json(INDEX_PATH)

    pages = load_pdf(pdf_path)

    sections = extract_sections(pages)

    document_tree = []

    for idx, section in enumerate(sections):

        metadata = generate_metadata(
            section["content"]
        )

        node = {
            "node_id": idx,
            "title": section["title"],
            "page": section["page"],
            "raw_content": section["content"],
            "metadata": metadata
        }

        document_tree.append(node)

    save_json(
        document_tree,
        INDEX_PATH
    )

    return document_tree