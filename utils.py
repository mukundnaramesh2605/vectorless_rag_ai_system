import json
import os
import re
import tempfile
import textwrap

from pypdf import PdfReader

# A numbered heading: "3. Deep Learning". Long lines and lines ending in
# punctuation are treated as ordinary list items or sentences.
HEADING = re.compile(r"^(\d+\.|\d+(\.\d+)+\.?)\s+[A-Z][^\n]{0,80}(?<![.,;:-])$")

MAX_SECTION_CHARS = 6000

# Sections shorter than this (a bare parent heading) join the next one
MIN_SECTION_CHARS = 100


# Bookmarks as (page number, title), in document order
def read_bookmarks(reader):

    def walk(items):
        for item in items:
            if isinstance(item, list):
                yield from walk(item)
            else:
                number = reader.get_destination_page_number(item)
                if number is not None:
                    yield number + 1, item.title.strip()

    try:
        return list(walk(reader.outline))
    except Exception:
        # Bookmarks are optional, and some PDFs have broken ones
        return []


# Load PDF with pages
def load_pdf(pdf_path):

    reader = PdfReader(pdf_path)
    bookmarks = read_bookmarks(reader)

    return [
        {
            "page": number,
            "text": page.extract_text() or "",
            "bookmarks": [title for where, title in bookmarks if where == number]
        }
        for number, page in enumerate(reader.pages, start=1)
    ]


# Compare headings without numbering, spacing, case or punctuation
def normalize(text):

    text = re.sub(r"^\s*\d+(\.\d+)*\.?\s+", "", text)

    return re.sub(r"\W+", "", text).lower()


# Lines that are bookmarked headings, as {line index: bookmark title}.
# Bookmarks can point at the wrong page, so if the heading is not on that page,
# take the next matching line after the previous heading.
def match_bookmarks(pages, lines):

    matches = {}
    last = -1

    for page in pages:

        for title in page.get("bookmarks", []):

            wanted = normalize(title)
            candidates = []

            for i in range(last + 1, len(lines)):

                line = lines[i][1]
                found = normalize(line)

                # A long title may wrap, leaving only its start on this line
                wrapped = wanted.startswith(found) and (
                    len(found) >= 15 or line.startswith("Appendix")
                )

                if found and not line[0].islower() and (found == wanted or wrapped):
                    candidates.append(i)

            if candidates:
                last = next(
                    (i for i in candidates if lines[i][0] == page["page"]),
                    candidates[0]
                )
                matches[last] = title

    return matches


# Extract sections. A section continues across pages until the next heading.
def extract_sections(pages):

    # Very long lines are wrapped so that no section exceeds the size limit
    lines = [
        (page["page"], piece)
        for page in pages
        for line in page["text"].split("\n")
        for piece in textwrap.wrap(line.strip(), MAX_SECTION_CHARS - 1)
    ]

    if not lines:
        raise ValueError("No text found in this PDF. Scanned PDFs need OCR first.")

    headings = match_bookmarks(pages, lines)

    # Too few bookmarks to trust: look for numbered headings instead
    if len(headings) < 3:
        headings = {i: line for i, (_, line) in enumerate(lines) if HEADING.match(line)}

    has_headings = bool(headings)

    sections = []
    current = None

    for i, (page, line) in enumerate(lines):

        is_heading = i in headings

        # Without headings, fall back to one section per page
        new_page = not has_headings and current and page != current["page"]

        too_long = current and len(current["content"]) + len(line) >= MAX_SECTION_CHARS

        if current is None or is_heading or new_page or too_long:

            if is_heading:
                title = headings[i]
            elif too_long:
                title = current["title"].removesuffix(" (continued)") + " (continued)"
            elif has_headings:
                title = "Preamble"
            else:
                title = f"Page {page}"

            current = {"title": title, "content": "", "page": page, "end_page": page}
            sections.append(current)

        current["content"] += line + "\n"
        current["end_page"] = page

    # A short preamble is just the document title; keep it with the first section
    if len(sections) > 1 and sections[0]["title"] == "Preamble" and len(sections[0]["content"]) < 200:
        preamble = sections.pop(0)
        sections[0]["content"] = preamble["content"] + sections[0]["content"]
        sections[0]["page"] = preamble["page"]

    merged = []
    carried = None

    for section in sections:

        if carried:
            section["content"] = carried["content"] + section["content"]
            section["page"] = carried["page"]
            carried = None

        if len(section["content"]) < MIN_SECTION_CHARS and section is not sections[-1]:
            carried = section
        else:
            merged.append(section)

    return merged


# Save JSON. Written to a temp file first so a crash cannot leave a broken cache.
def save_json(data, path):

    folder = os.path.dirname(path) or "."

    os.makedirs(folder, exist_ok=True)

    with tempfile.NamedTemporaryFile("w", encoding="utf-8", dir=folder, delete=False) as f:
        json.dump(data, f, indent=4)

    os.replace(f.name, path)


# Load JSON
def load_json(path):

    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)
