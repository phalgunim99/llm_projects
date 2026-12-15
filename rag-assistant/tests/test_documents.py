import pymupdf

from src.chunking import chunk_text, make_chunks, readable_name
from src.document_loader import load_documents, split_markdown


def test_markdown_sections():
    text = "---\ntitle: x\n---\n# DiskFull\nIntro\n## Fix\n```\n# not a heading\ndf -h\n```\n"
    sections = split_markdown(text, "a.md", "a")
    assert [(s["title"], s["heading"]) for s in sections] == [("DiskFull", ""), ("DiskFull", "Fix")]
    assert "# not a heading" in sections[1]["text"]


def test_chunks_keep_every_word_and_respect_the_limit():
    text = "\n".join(f"line{i} " + " ".join(f"w{i}x{j}" for j in range(i % 40)) for i in range(200))
    chunks = chunk_text(text, size=50, overlap=10)
    assert set(text.split()) == {w for c in chunks for w in c.split()}
    assert max(len(c.split()) for c in chunks) <= 50


def test_one_very_long_line_is_split():
    text = " ".join(f"w{i}" for i in range(500))
    chunks = chunk_text(text, size=100, overlap=20)
    assert set(text.split()) == {w for c in chunks for w in c.split()}
    assert max(len(c.split()) for c in chunks) <= 100


def test_empty_text():
    assert chunk_text("  \n \n") == []


def test_readable_name():
    assert readable_name("KubePodCrashLooping") == "Kube Pod Crash Looping"
    assert readable_name("KubeAPIDown") == "Kube API Down"


def test_pdf_pages_and_unreadable_files(tmp_path):
    with pymupdf.open() as doc:
        for text in ("First page about pumps", "Second page about valves"):
            doc.new_page().insert_text((72, 72), text)
        doc.save(tmp_path / "manual.pdf")
    with pymupdf.open() as doc:
        doc.new_page()
        doc.save(tmp_path / "scan.pdf")
    (tmp_path / "broken.pdf").write_bytes(b"this is not a pdf")
    (tmp_path / "page.html").write_text("<h1>Guide</h1><script>bad()</script><h2>Start</h2><p>Press the button</p>")
    (tmp_path / "ignored.png").write_bytes(b"x")

    sections, problems = load_documents(tmp_path)
    assert [(s["source"], s["page"]) for s in sections if s["page"]] == [("manual.pdf", 1), ("manual.pdf", 2)]
    html = next(s for s in sections if s["source"] == "page.html")
    assert (html["title"], html["heading"], html["text"]) == ("Guide", "Start", "Press the button")
    assert [p.split(":")[0] for p in problems] == ["broken.pdf", "scan.pdf"]
    assert make_chunks(sections)
