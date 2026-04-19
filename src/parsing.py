"""
PDF Structure Parser
====================
Extract a hierarchical structure from a PDF and render it as XML:
  - Section nodes with start_page, end_page, and content
  - Table, Image, and Figure nodes nested under the right section

Dependencies:
    pip install pymupdf pymupdf4llm

Usage:
    python pdf_structure_parser.py path/to/file.pdf
    # or import and call parse_pdf_structure(path)
"""

import re
import sys
import uuid
from dataclasses import dataclass
from typing import Optional

import pymupdf
import pymupdf4llm


# -----------------------------------------------------------------------------
# Data model
# -----------------------------------------------------------------------------


@dataclass
class PDFNode:
    type: str  # section | table | image | figure | chart
    name: str
    id: str
    level: int = 0  # heading depth 1-6; 999 = leaf (table/image/figure)
    content: str = ""  # first paragraph of a section
    description: str = ""
    start_page: int = 0
    end_page: int = 0
    parent_id: Optional[str] = None


# -----------------------------------------------------------------------------
# Helpers
# -----------------------------------------------------------------------------


def _make_id(prefix: str) -> str:
    return f"{prefix}-{uuid.uuid4().hex[:8]}"


def _clean(text: str) -> str:
    """Escape XML attribute characters."""
    return (
        text.replace("&", "&amp;")
        .replace('"', "&quot;")
        .replace("<", "&lt;")
        .replace(">", "&gt;")
        .strip()
    )


def _strip_md_syntax(text: str) -> str:
    """Remove a few common markdown markers from plain text."""
    text = re.sub(r"\[([^\]]+)\]\([^)]+\)", r"\1", text)
    text = re.sub(r"\*{1,3}|_{1,3}", "", text)
    text = re.sub(r"`[^`]+`", "", text)
    return text.strip()


def _normalize_whitespace(text: str) -> str:
    return re.sub(r"\s+", " ", text).strip()


def _normalize_heading_key(text: str) -> str:
    return _normalize_whitespace(_strip_md_syntax(_clean(text))).casefold()


# -----------------------------------------------------------------------------
# Step 1: detect TOC pages
# -----------------------------------------------------------------------------


_TOC_TITLE_RE = re.compile(
    r"(table\s+of\s+contents?|contents?|muc\s+luc|目录)",
    re.IGNORECASE,
)
_TOC_LINE_RE = re.compile(r"^.+[\s\.\u00b7\u2022]{3,}\s*\d+\s*$")


def _detect_toc_pages(doc: pymupdf.Document) -> set[int]:
    """
    Return a set of 1-based page numbers that belong to the table of contents.
    """
    toc_pages: set[int] = set()
    for page in doc:
        pno = page.number + 1
        text = page.get_text("text")
        lines = [line.strip() for line in text.split("\n") if line.strip()]
        if not lines:
            continue
        if _TOC_TITLE_RE.search(lines[0]):
            toc_pages.add(pno)
            continue
        if sum(1 for line in lines if _TOC_LINE_RE.match(line)) >= 5:
            toc_pages.add(pno)
    return toc_pages


# -----------------------------------------------------------------------------
# Step 2: read bookmark hierarchy if available
# -----------------------------------------------------------------------------


def _get_bookmark_headings(doc: pymupdf.Document) -> dict[str, int]:
    """
    Return {clean_title: level} from PDF bookmarks.
    """
    toc = doc.get_toc()
    if not toc:
        return {}
    return {_normalize_heading_key(entry[1]): entry[0] for entry in toc}


def _get_bookmark_sections(doc: pymupdf.Document, toc_pages: set[int]) -> list[PDFNode]:
    """
    Build section nodes directly from the PDF outline when it exists.
    """
    sections: list[PDFNode] = []
    for level, title, page_num in doc.get_toc():
        clean_title = _normalize_whitespace(title)
        if not clean_title or page_num <= 0:
            continue
        if page_num in toc_pages:
            continue
        if _TOC_TITLE_RE.search(clean_title):
            continue
        sections.append(
            PDFNode(
                type="section",
                name=_clean(clean_title),
                id=_make_id("sec"),
                level=level,
                start_page=page_num,
                end_page=page_num,
            )
        )
    return sections


# -----------------------------------------------------------------------------
# Step 3: parse markdown blocks into nodes
# -----------------------------------------------------------------------------


_HEADING_RE = re.compile(r"^(#{1,6})\s+(.+)$")
_CHAPTER_TITLE_RE = re.compile(r"^\**\s*(chapter|appendix)\b", re.IGNORECASE)
_NUMBERED_HEADING_RE = re.compile(r"^\**\s*(\d+(?:\.\d+)+)\b")
_CAPTION_PREFIX_RE = re.compile(r"^(figure|fig\.?|table|chart|graph|plot)\b", re.IGNORECASE)
_ORDERED_LIST_ITEM_RE = re.compile(r"^(?:step\s+)?\d+\.\s+\S+", re.IGNORECASE)


def _infer_heading_level(title: str, raw_level: int) -> int:
    """
    Promote obvious container headings like "CHAPTER 1 ..." above the
    flat markdown levels emitted by pymupdf4llm.
    """
    plain_title = _strip_md_syntax(title)

    if _CHAPTER_TITLE_RE.match(plain_title):
        return 1

    numbered_match = _NUMBERED_HEADING_RE.match(plain_title)
    if numbered_match:
        depth = numbered_match.group(1).count(".") + 1
        return min(6, depth + 1)

    return max(2, raw_level)


def _looks_like_inline_label(title: str) -> bool:
    stripped = title.strip()
    plain_title = _strip_md_syntax(title)
    word_count = len(plain_title.split())
    fully_emphasized = (
        (stripped.startswith("_") and stripped.endswith("_"))
        or (stripped.startswith("*") and stripped.endswith("*"))
        or (stripped.startswith("`") and stripped.endswith("`"))
    )
    return fully_emphasized and word_count <= 4


def _should_skip_heading(title: str, raw_level: int) -> bool:
    plain_title = _strip_md_syntax(title)

    if len(title) < 2 or re.match(r"^\d+\.?$", title):
        return True

    if _ORDERED_LIST_ITEM_RE.match(plain_title):
        return True

    if _looks_like_inline_label(title) and raw_level >= 2:
        return True

    return False


def _find_nearby_caption(page: pymupdf.Page, rect: pymupdf.Rect) -> str:
    """
    Find a likely caption block near an asset rectangle.
    """
    best_text = ""
    best_distance = float("inf")
    probe_top = rect.y0 - 36
    probe_bottom = rect.y1 + 48

    for block in page.get_text("blocks"):
        x0, y0, x1, y1, text = block[:5]
        text = _normalize_whitespace(_strip_md_syntax(text))
        if not text:
            continue
        block_rect = pymupdf.Rect(x0, y0, x1, y1)
        horizontally_overlaps = not (block_rect.x1 < rect.x0 or block_rect.x0 > rect.x1)
        if not horizontally_overlaps:
            continue
        if y1 < probe_top or y0 > probe_bottom:
            continue
        distance = min(abs(y1 - rect.y0), abs(y0 - rect.y1))
        starts_like_caption = bool(_CAPTION_PREFIX_RE.match(text))
        if starts_like_caption:
            distance -= 1000
        if distance < best_distance:
            best_distance = distance
            best_text = text[:200]

    return best_text


def _classify_visual_type(caption: str, has_raster: bool) -> str:
    caption_lower = caption.lower()
    if any(word in caption_lower for word in ("chart", "graph", "plot")):
        return "chart"
    if "figure" in caption_lower or "fig." in caption_lower:
        return "figure"
    return "image" if has_raster else "figure"


def _extract_page_assets(doc: pymupdf.Document, page_num: int) -> list[PDFNode]:
    """
    Extract tables, raster images, and large vector visuals directly from PyMuPDF.
    """
    page = doc[page_num - 1]
    page_area = page.rect.width * page.rect.height
    assets: list[PDFNode] = []

    try:
        tables = page.find_tables().tables
    except Exception:
        tables = []

    for index, table in enumerate(tables, start=1):
        header_names = getattr(table.header, "names", None) or []
        table_name = " | ".join(str(cell) for cell in header_names if cell)[:80]
        if not table_name:
            table_name = f"Table {index} (p.{page_num})"
        caption = _find_nearby_caption(page, pymupdf.Rect(table.bbox))
        description = f"bbox={tuple(round(v, 1) for v in table.bbox)}"
        if caption:
            description = f"{caption} | {description}"
        assets.append(
            PDFNode(
                type="table",
                name=_clean(table_name),
                id=_make_id("tbl"),
                description=_clean(description),
                start_page=page_num,
                end_page=page_num,
                level=999,
            )
        )

    seen_image_xrefs: set[int] = set()
    for index, image_info in enumerate(page.get_images(full=True), start=1):
        xref = image_info[0]
        if xref in seen_image_xrefs:
            continue
        seen_image_xrefs.add(xref)

        rects = page.get_image_rects(xref)
        if not rects:
            continue
        rect = rects[0]
        if rect.get_area() < page_area * 0.01:
            continue

        caption = _find_nearby_caption(page, rect)
        visual_type = _classify_visual_type(caption, has_raster=True)
        label = caption if caption else f"{visual_type.title()} (p.{page_num})"
        width = max(1, round(rect.width))
        height = max(1, round(rect.height))
        assets.append(
            PDFNode(
                type=visual_type,
                name=_clean(label[:120]),
                id=_make_id("img" if visual_type == "image" else visual_type[:3]),
                description=_clean(f"Raster asset, approx {width}x{height}px"),
                start_page=page_num,
                end_page=page_num,
                level=999,
            )
        )

    for index, drawing in enumerate(page.get_drawings(), start=1):
        rect = drawing["rect"]
        area = rect.get_area()
        if area < page_area * 0.03:
            continue
        if rect.width < page.rect.width * 0.15 or rect.height < page.rect.height * 0.1:
            continue

        caption = _find_nearby_caption(page, rect)
        if not _CAPTION_PREFIX_RE.match(caption):
            continue
        visual_type = _classify_visual_type(caption, has_raster=False)
        label = caption if caption else f"{visual_type.title()} (p.{page_num})"
        assets.append(
            PDFNode(
                type=visual_type,
                name=_clean(label[:120]),
                id=_make_id("fig" if visual_type == "figure" else visual_type[:3]),
                description=_clean(
                    f"Vector asset, bbox=({rect.x0:.0f},{rect.y0:.0f},{rect.x1:.0f},{rect.y1:.0f})"
                ),
                start_page=page_num,
                end_page=page_num,
                level=999,
            )
        )

    return assets


def _extract_section_content(md_text: str, section_title: str) -> str:
    """
    Extract the first paragraph after a section heading from markdown text.
    """
    target_key = _normalize_heading_key(section_title)
    lines = md_text.splitlines()
    in_code_block = False
    seen_target = False
    paragraph_lines: list[str] = []

    for line in lines:
        stripped = line.strip()

        if stripped.startswith("```"):
            in_code_block = not in_code_block
            continue

        if in_code_block:
            continue

        match = _HEADING_RE.match(stripped)
        if match:
            heading_key = _normalize_heading_key(match.group(2).strip())
            if not seen_target:
                seen_target = heading_key == target_key
                continue
            if paragraph_lines:
                break
            continue

        if not seen_target:
            continue

        if not stripped:
            if paragraph_lines:
                break
            continue

        if stripped.startswith(("![]", "|", ">")):
            continue

        paragraph_lines.append(_strip_md_syntax(stripped))

    return _normalize_whitespace(" ".join(paragraph_lines))[:250]


def _fill_section_content_from_pages(sections: list[PDFNode], page_markdown: dict[int, str]) -> None:
    """
    Populate section.content from the markdown extracted for the section's page range.
    """
    for section in sections:
        for page_num in range(section.start_page, section.end_page + 1):
            md_text = page_markdown.get(page_num, "")
            if not md_text:
                continue
            content = _extract_section_content(md_text, section.name)
            if content:
                section.content = _clean(content)
                break


def _merge_sections_and_assets(sections: list[PDFNode], assets: list[PDFNode]) -> list[PDFNode]:
    """
    Merge sections and page-level assets into a single sequence for XML building.
    """
    merged: list[PDFNode] = []
    asset_index = 0
    sorted_assets = sorted(assets, key=lambda asset: (asset.start_page, asset.type, asset.name))

    for section in sections:
        while asset_index < len(sorted_assets) and sorted_assets[asset_index].start_page < section.start_page:
            merged.append(sorted_assets[asset_index])
            asset_index += 1
        merged.append(section)

    merged.extend(sorted_assets[asset_index:])
    return merged


def _parse_markdown_blocks(
    md_text: str,
    page_num: int,
    elements: list[PDFNode],
    bookmark_headings: dict[str, int],
) -> None:
    """
    Parse a markdown page chunk into section nodes.
    """
    lines = md_text.split("\n")
    current_section: Optional[PDFNode] = None
    body_buffer: list[str] = []
    in_toc_section = False
    in_code_block = False

    def flush_body() -> None:
        nonlocal body_buffer
        if current_section and not current_section.content and body_buffer:
            raw = " ".join(body_buffer)
            first_para = re.split(r"\n\n|  \n", raw)[0]
            current_section.content = _clean(_strip_md_syntax(first_para))[:250]
        body_buffer.clear()

    for line in lines:
        stripped = line.strip()

        if stripped.startswith("```"):
            in_code_block = not in_code_block
            continue

        if in_code_block:
            continue

        match = _HEADING_RE.match(stripped)

        if match:
            raw_level = len(match.group(1))
            title = _clean(match.group(2).strip())

            if _should_skip_heading(title, raw_level):
                continue

            if _TOC_TITLE_RE.search(title):
                in_toc_section = True
                flush_body()
                current_section = None
                continue

            in_toc_section = False
            flush_body()

            if bookmark_headings:
                heading_key = _normalize_heading_key(title)
                if heading_key not in bookmark_headings:
                    current_section = None
                    continue
                level = bookmark_headings[heading_key]
            else:
                level = _infer_heading_level(title, raw_level)

            current_section = PDFNode(
                type="section",
                name=title,
                id=_make_id("sec"),
                level=level,
                start_page=page_num,
                end_page=page_num,
            )
            elements.append(current_section)
        else:
            if in_toc_section:
                continue
            if stripped and not stripped.startswith("![]") and not stripped.startswith("|"):
                body_buffer.append(stripped)

    flush_body()


# -----------------------------------------------------------------------------
# Step 4: compute section page ranges
# -----------------------------------------------------------------------------


def _fill_section_pages(elements: list[PDFNode]) -> None:
    """
    Build a section tree from levels and compute page boundaries from that tree.

    A section ends at the next sibling inside the same parent. Children can
    extend the parent range, but cannot cross a parent's boundary.
    """
    sections = [e for e in elements if e.type == "section"]
    if not sections:
        return

    last_page = max(e.start_page for e in elements)

    parent_indices: list[Optional[int]] = [None] * len(sections)
    children: list[list[int]] = [[] for _ in sections]

    stack: list[int] = []
    for i, sec in enumerate(sections):
        while stack and sections[stack[-1]].level >= sec.level:
            stack.pop()
        if stack:
            parent_idx = stack[-1]
            parent_indices[i] = parent_idx
            children[parent_idx].append(i)
            sec.parent_id = sections[parent_idx].id
        stack.append(i)

    def _compute_end(idx: int, boundary: int) -> int:
        sec = sections[idx]
        end_page = max(sec.start_page, boundary)

        sibling_ids = children[idx]
        for pos, child_idx in enumerate(sibling_ids):
            child_boundary = boundary
            if pos + 1 < len(sibling_ids):
                child_boundary = min(child_boundary, sections[sibling_ids[pos + 1]].start_page - 1)
            child_end = _compute_end(child_idx, child_boundary)
            if child_end > end_page:
                end_page = child_end

        sec.end_page = end_page
        return end_page

    root_indices = [i for i, parent_idx in enumerate(parent_indices) if parent_idx is None]
    for pos, idx in enumerate(root_indices):
        boundary = last_page
        if pos + 1 < len(root_indices):
            boundary = min(boundary, sections[root_indices[pos + 1]].start_page - 1)
        _compute_end(idx, boundary)


# -----------------------------------------------------------------------------
# Step 5: build XML
# -----------------------------------------------------------------------------


def _build_xml(elements: list[PDFNode]) -> str:
    """
    Build an XML string with correct nesting based on section levels.
    """
    lines: list[str] = []
    open_levels: list[int] = []
    pad = "  "

    def indent() -> str:
        return pad * len(open_levels)

    def close_until(target_level: int) -> None:
        while open_levels and open_levels[-1] >= target_level:
            open_levels.pop()
            lines.append(f"{pad * len(open_levels)}</Section>")

    for elem in elements:
        if elem.type == "section":
            close_until(elem.level)
            content_attr = f' content="{elem.content}"' if elem.content else ""
            lines.append(
                f'{indent()}<Section'
                f' name="{elem.name}"'
                f' id="{elem.id}"'
                f' start_page="{elem.start_page}"'
                f' end_page="{elem.end_page}"'
                f'{content_attr}>'
            )
            open_levels.append(elem.level)
        elif elem.type == "table":
            lines.append(
                f'{indent()}<Table'
                f' id="{elem.id}"'
                f' name="{elem.name}"'
                f' description="{elem.description}"'
                f' page="{elem.start_page}">'
                f'</Table>'
            )
        elif elem.type == "image":
            lines.append(
                f'{indent()}<Image'
                f' id="{elem.id}"'
                f' name="{elem.name}"'
                f' description="{elem.description}"'
                f' page="{elem.start_page}">'
                f'</Image>'
            )
        elif elem.type == "figure":
            lines.append(
                f'{indent()}<Figure'
                f' id="{elem.id}"'
                f' name="{elem.name}"'
                f' description="{elem.description}"'
                f' page="{elem.start_page}">'
                f'</Figure>'
            )
        elif elem.type == "chart":
            lines.append(
                f'{indent()}<Chart'
                f' id="{elem.id}"'
                f' name="{elem.name}"'
                f' description="{elem.description}"'
                f' page="{elem.start_page}">'
                f'</Chart>'
            )

    while open_levels:
        open_levels.pop()
        lines.append(f"{pad * len(open_levels)}</Section>")

    return "\n".join(lines)


# -----------------------------------------------------------------------------
# Public API
# -----------------------------------------------------------------------------


def parse_pdf_structure(pdf_path: str) -> str:
    """
    Parse a PDF and return its structure as XML.
    """
    doc = pymupdf.open(pdf_path)

    toc_pages = _detect_toc_pages(doc)
    bookmark_headings = _get_bookmark_headings(doc)
    bookmark_sections = _get_bookmark_sections(doc, toc_pages)

    valid_page_indices = [i for i in range(len(doc)) if (i + 1) not in toc_pages]
    chunks = pymupdf4llm.to_markdown(
        doc,
        page_chunks=True,
        pages=valid_page_indices,
        header=False,
        footer=False,
        write_images=False,
    )

    page_markdown: dict[int, str] = {}
    asset_elements: list[PDFNode] = []
    parsed_sections: list[PDFNode] = []

    for chunk in chunks:
        page_num: int = chunk["metadata"]["page_number"]
        md_text: str = chunk["text"]
        page_markdown[page_num] = md_text
        if not bookmark_sections:
            _parse_markdown_blocks(md_text, page_num, parsed_sections, bookmark_headings)
        asset_elements.extend(_extract_page_assets(doc, page_num))

    if bookmark_sections:
        _fill_section_pages(bookmark_sections + asset_elements)
        _fill_section_content_from_pages(bookmark_sections, page_markdown)
        all_elements = _merge_sections_and_assets(bookmark_sections, asset_elements)
    else:
        all_elements = parsed_sections + asset_elements
        _fill_section_pages(all_elements)

    return _build_xml(all_elements)


# -----------------------------------------------------------------------------
# CLI
# -----------------------------------------------------------------------------


if __name__ == "__main__":
    if len(sys.argv) < 2:
        print("Usage: python pdf_structure_parser.py <path_to_pdf>")
        sys.exit(1)

    xml_output = parse_pdf_structure(sys.argv[1])
    print(xml_output)
