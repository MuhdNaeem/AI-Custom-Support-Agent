"""Section-aware Markdown document loader and chunker with rich metadata."""

from dataclasses import dataclass
from pathlib import Path
import re


@dataclass
class DocumentChunk:
    """A single indexed text chunk paired with structured metadata."""

    id: str
    text: str
    metadata: dict[str, str | int]


_FRONTMATTER_RE = re.compile(r"^---\s*\n(.*?)\n---\s*\n", re.DOTALL)
_HEADING_RE = re.compile(r"^(#{2})\s+(.+?)\s*$", re.MULTILINE)


def _parse_frontmatter(raw_text: str, fallback_stem: str) -> tuple[dict[str, str], str]:
    """Extract simple key: value YAML frontmatter from a Markdown document."""
    metadata: dict[str, str] = {
        "title": fallback_stem.replace("_", " ").title(),
        "category": fallback_stem.split("_")[0].lower(),
        "last_updated": "",
    }
    match = _FRONTMATTER_RE.match(raw_text)
    if not match:
        return metadata, raw_text.strip()

    frontmatter_block = match.group(1)
    body = raw_text[match.end() :].strip()
    for line in frontmatter_block.splitlines():
        if ":" not in line:
            continue
        key, value = line.split(":", 1)
        key = key.strip().lower()
        value = value.strip().strip('"').strip("'")
        if key in metadata and value:
            metadata[key] = value
    return metadata, body


def _split_into_sections(body: str, doc_title: str) -> list[tuple[str, str]]:
    """Split a Markdown document body into (section_name, section_text) pairs on `##` headings."""
    matches = list(_HEADING_RE.finditer(body))
    if not matches:
        cleaned = body.strip()
        return [(doc_title, cleaned)] if cleaned else []

    sections: list[tuple[str, str]] = []
    preamble = body[: matches[0].start()].strip()
    # Ignore bare H1 title lines when there is no prose before the first H2
    preamble_lines = [
        line for line in preamble.splitlines() if not line.strip().startswith("# ")
    ]
    preamble_text = "\n".join(preamble_lines).strip()
    if preamble_text:
        sections.append(("Overview", preamble_text))

    for idx, match in enumerate(matches):
        section_name = match.group(2).strip()
        start = match.end()
        end = matches[idx + 1].start() if idx + 1 < len(matches) else len(body)
        section_body = body[start:end].strip()
        if section_body:
            sections.append((section_name, section_body))

    return sections


def _split_long_text(text: str, chunk_size: int, chunk_overlap: int) -> list[str]:
    """Split text exceeding `chunk_size` chars along paragraph/sentence boundaries with overlap."""
    if len(text) <= chunk_size:
        return [text]

    chunks: list[str] = []
    start = 0
    text_len = len(text)
    safe_overlap = min(chunk_overlap, max(chunk_size // 4, 0))

    while start < text_len:
        end = min(start + chunk_size, text_len)
        if end < text_len:
            # Prefer splitting on a paragraph break, newline, or sentence period.
            split_at = max(
                text.rfind("\n\n", start, end),
                text.rfind("\n", start, end),
                text.rfind(". ", start, end),
            )
            if split_at > start + chunk_size // 3:
                end = split_at + (1 if text[split_at] == "." else 0)

        piece = text[start:end].strip()
        if piece:
            chunks.append(piece)

        if end >= text_len:
            break
        start = max(end - safe_overlap, start + 1)

    return chunks


def chunk_markdown_file(
    file_path: Path,
    chunk_size: int = 750,
    chunk_overlap: int = 120,
) -> list[DocumentChunk]:
    """Load a single Markdown policy file and produce section-aware DocumentChunks."""
    raw_text = file_path.read_text(encoding="utf-8")
    meta, body = _parse_frontmatter(raw_text, fallback_stem=file_path.stem)
    sections = _split_into_sections(body, doc_title=meta["title"])

    chunks: list[DocumentChunk] = []
    chunk_idx = 0
    for section_name, section_body in sections:
        pieces = _split_long_text(
            section_body,
            chunk_size=chunk_size,
            chunk_overlap=chunk_overlap,
        )
        for piece in pieces:
            contextual_text = f"[{meta['title']} — {section_name}]\n{piece}"
            chunks.append(
                DocumentChunk(
                    id=f"{file_path.stem}::chunk-{chunk_idx:03d}",
                    text=contextual_text,
                    metadata={
                        "source": file_path.name,
                        "title": meta["title"],
                        "category": meta["category"],
                        "section": section_name,
                        "chunk_index": chunk_idx,
                        "last_updated": meta["last_updated"],
                    },
                )
            )
            chunk_idx += 1

    return chunks


def load_and_chunk_directory(
    directory: Path,
    chunk_size: int = 750,
    chunk_overlap: int = 120,
) -> tuple[list[Path], list[DocumentChunk]]:
    """Load and chunk all `.md` files in a directory sorted by filename."""
    if not directory.exists():
        raise FileNotFoundError(f"Knowledge base directory not found: {directory}")

    md_files = sorted(p for p in directory.glob("*.md") if p.is_file())
    all_chunks: list[DocumentChunk] = []
    for file_path in md_files:
        all_chunks.extend(
            chunk_markdown_file(
                file_path,
                chunk_size=chunk_size,
                chunk_overlap=chunk_overlap,
            )
        )
    return md_files, all_chunks
