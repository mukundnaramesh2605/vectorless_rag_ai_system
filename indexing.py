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
INDEX_VERSION = 4


# One index per PDF content and model, so a renamed file reuses its index
# and two different files never share one
def index_path(pdf_path):

    digest = hashlib.sha256(f"{INDEX_VERSION}:{MODEL}:".encode())

    with open(pdf_path, "rb") as f:
        digest.update(f.read())

    return os.path.join(INDEX_DIR, digest.hexdigest()[:16] + ".json")


# A cached file, or None if it is missing or damaged
def read_cache(path):

    try:
        return load_json(path)
    except (FileNotFoundError, ValueError):
        return None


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
    cached = read_cache(cache)

    if cached:

        return cached

    sections = extract_sections(load_pdf(pdf_path))

    # Finished sections are saved as we go, so a rate limit does not lose them
    partial = cache + ".partial"
    document_tree = read_cache(partial) or []

    for idx, section in enumerate(sections):

        if idx < len(document_tree):
            continue

        document_tree.append({
            "node_id": idx,
            "title": section["title"],
            "page": section["page"],
            "end_page": section["end_page"],
            "raw_content": section["content"],
            "metadata": generate_metadata(section["content"])
        })

        save_json(document_tree, partial)

    save_json(document_tree, cache)

    if os.path.exists(partial):
        os.remove(partial)

    return document_tree
