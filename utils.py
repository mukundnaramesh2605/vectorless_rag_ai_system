import json
import re

from pypdf import PdfReader


# Load PDF with pages
def load_pdf(pdf_path):

    reader = PdfReader(pdf_path)

    pages = []

    for page_num, page in enumerate(reader.pages):

        text = page.extract_text()

        pages.append({
            "page": page_num + 1,
            "text": text
        })

    return pages


# Extract sections intelligently
def extract_sections(pages):

    sections = []

    pattern = r"^\d+\.\s.+"

    for page_data in pages:

        page_num = page_data["page"]

        text = page_data["text"]

        lines = text.split("\n")

        current_section = ""

        current_title = ""

        for line in lines:

            line = line.strip()

            if re.match(pattern, line):

                if current_section != "":

                    sections.append({
                        "title": current_title,
                        "content": current_section,
                        "page": page_num
                    })

                current_title = line
                current_section = line + "\n"

            else:
                current_section += line + "\n"

        if current_section != "":

            sections.append({
                "title": current_title,
                "content": current_section,
                "page": page_num
            })

    return sections


# Save JSON
def save_json(data, path):

    with open(path, "w", encoding="utf-8") as f:
        json.dump(data, f, indent=4)


# Load JSON
def load_json(path):

    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)




# Output Structure

# The final output looks like:

# [
#  {
#    "title": "AI in Healthcare",
#    "content": "...",
#    "page": 4
#  },
#  {
#    "title": "AI Ethics",
#    "content": "...",
#    "page": 5
#  }
# ]