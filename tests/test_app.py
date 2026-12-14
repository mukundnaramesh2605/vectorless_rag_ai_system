import io

import pytest
from pypdf import PdfWriter
from streamlit.testing.v1 import AppTest

import rag_pipeline


def run_app(query):
    app = AppTest.from_file("../app.py", default_timeout=60).run()
    app.text_input[0].set_value(query)
    return app.button[0].click().run()


@pytest.mark.parametrize("query", ["", "   ", "a question"])
def test_button_without_pdf_warns(query):
    app = run_app(query)
    assert not app.exception
    assert app.warning


def blank_pdf(password=None):
    writer = PdfWriter()
    writer.add_blank_page(width=200, height=200)
    if password:
        writer.encrypt(password, algorithm="RC4-128")
    buffer = io.BytesIO()
    writer.write(buffer)
    return buffer.getvalue()


# AppTest cannot upload files, so bad PDFs are checked against the pipeline.
# The app shows any exception from it as an error message.
@pytest.mark.parametrize("data", [b"", b"not a pdf", blank_pdf(), blank_pdf("secret")],
                         ids=["empty", "not-a-pdf", "no-text", "encrypted"])
def test_bad_pdfs_fail_before_any_model_call(tmp_path, index_dir, data):
    path = tmp_path / "bad.pdf"
    path.write_bytes(data)
    with pytest.raises(Exception) as error:
        rag_pipeline.run_vectorless_rag(str(path), "q")
    assert not isinstance(error.value, AssertionError)
