import hashlib
import os

from llm import MODEL, ask

from utils import (
    load_pdf,
    extract_sections,
    save_json,
    load_json
)

INDEX_DIR = "generated_index"

# Bump this when section extraction or the metadata prompt changes
INDEX_VERSION = 3


# One index per PDF content and model, so a renamed file reuses its index
# and two different files never share one
def index_path(pdf_path):

    digest = hashlib.sha256(f"{INDEX_VERSION}:{MODEL}:".encode())

    with open(pdf_path, "rb") as f:
        digest.update(f.read())

    return os.path.join(INDEX_DIR, digest.hexdigest()[:16] + ".json")


# Generate metadata
def generate_metadata(section):

    prompt = f"""
    Analyze this section.

    Return:
    1. Short Summary
    2. Main Topics

    Keep response under 80 words.

    Section:
    {section}
    """

    return ask(prompt)


# Build vectorless index
def build_index(pdf_path):

    cache = index_path(pdf_path)

    # CACHE SYSTEM
    if os.path.exists(cache):

        return load_json(cache)

    sections = extract_sections(load_pdf(pdf_path))

    document_tree = [
        {
            "node_id": idx,
            "title": section["title"],
            "page": section["page"],
            "end_page": section["end_page"],
            "raw_content": section["content"],
            "metadata": generate_metadata(section["content"])
        }
        for idx, section in enumerate(sections)
    ]

    save_json(document_tree, cache)

    return document_tree
