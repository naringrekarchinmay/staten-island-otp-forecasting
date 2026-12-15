"""Every local image a document embeds must exist (README pointed at a missing figure)."""
import re
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
DOCS = [ROOT / "README.md", ROOT / "reports" / "paper.md"]

# Markdown ![alt](path "title") and HTML <img src="path">.
IMAGE = re.compile(r"!\[[^\]]*\]\(\s*<?([^)\s>]+)>?(?:\s+\"[^\"]*\")?\s*\)|<img[^>]+src=[\"']([^\"']+)[\"']")


def local_images(md_path):
    text = md_path.read_text(encoding="utf-8")
    for m in IMAGE.finditer(text):
        target = m.group(1) or m.group(2)
        if re.match(r"^[a-z]+://", target):
            continue
        yield target.split("#")[0]


def test_extractor_finds_markdown_and_html_images(tmp_path):
    md = tmp_path / "x.md"
    md.write_text('![a](figs/a.png)\n[![b](figs/b.png)](https://x)\n<img src="figs/c.png">\n'
                  '![badge](https://img.shields.io/x)\n')
    assert list(local_images(md)) == ["figs/a.png", "figs/b.png", "figs/c.png"]


@pytest.mark.parametrize("doc", [d for d in DOCS if d.exists()], ids=lambda d: d.name)
def test_every_local_image_resolves(doc):
    missing = [t for t in local_images(doc) if not (doc.parent / t).is_file()]
    assert not missing, f"{doc.name} embeds images that do not exist: {missing}"
