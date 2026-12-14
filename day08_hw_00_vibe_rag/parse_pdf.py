"""Parse the youth welfare PDF into page-aware text elements."""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any

from langchain_community.document_loaders import PyPDFLoader


BASE_DIR = Path(__file__).resolve().parent
PDF_PATH = BASE_DIR / "data" / "youth_welfare_2026.pdf"
OUTPUT_PATH = BASE_DIR / "outputs" / "parsed_elements.jsonl"

SUBSECTION_LABELS = {
    "대상": "eligibility",
    "내용": "support",
    "방법": "application",
    "문의": "contact",
    "지원가능주택": "eligible_housing",
}

SECTION_LINE = re.compile(
    r"^\s*(?:\d+\s+)?(?P<section>고용지원|주거지원|주거대출)\s*$"
)
SUBSECTION_LINE = re.compile(
    r"^\s*Ⅰ\s*(?P<label>지원가능\s*주택|대상|내용|방법|문의)(?=\s|∙|·|$)(?P<rest>.*)$"
)
FAQ_HEADING = "자주 하는 질문"
CHANGE_HEADING = "2026년, 이렇게 달라집니다."

TABLE_MARKERS = (
    "구분",
    "지원대상",
    "지원내용",
    "소득 및 자산",
    "입주 자격",
    "훈련비 지원율",
    "필요요건",
    "사업명",
    "단독기업형",
    "지원 금액",
)


def extract_original_page_number(page_text: str) -> int:
    """Read the printed folio from the page footer, not the PDF index."""
    patterns = (
        r"(?m)^\s*(\d{1,3})\s+2026\s+나에게\s+힘이\s+되는\s+복지서비스\s*$",
        r"(?m)^\s*청년층\s+(\d{1,3})\s*$",
    )
    for pattern in patterns:
        match = re.search(pattern, page_text)
        if match:
            return int(match.group(1))
    raise ValueError("원본 쪽 번호를 하단에서 찾지 못했습니다.")


def _normalize_line(line: str) -> str:
    return re.sub(r"\s+", " ", line).strip()


def extract_section(page_text: str) -> str | None:
    for line in page_text.splitlines():
        match = SECTION_LINE.match(_normalize_line(line))
        if match:
            return match.group("section")
    return None


def _title_line_indexes(lines: list[str]) -> list[int]:
    """Find short title lines before the first content marker.

    PyPDFLoader may return the footer and top header in a different order from
    the visual page. The category header is therefore used as evidence that
    this is a titled page, while the title is read from the text before the
    first content marker.
    """
    if not any(SECTION_LINE.match(_normalize_line(line)) for line in lines):
        return []

    marker_index = next(
        (
            i
            for i, line in enumerate(lines)
            if SUBSECTION_LINE.match(_normalize_line(line))
            or _normalize_line(line) == FAQ_HEADING
            or CHANGE_HEADING in _normalize_line(line)
        ),
        None,
    )
    if marker_index is None:
        return []

    indexes = [
        i
        for i, line in enumerate(lines[:marker_index])
        if line.strip()
        and not _is_footer(line)
        and not SECTION_LINE.match(_normalize_line(line))
    ]
    title = " ".join(lines[i].strip() for i in indexes)
    if not indexes or len(indexes) > 3 or len(title) > 160:
        return []
    return indexes


def extract_title(page_text: str) -> str | None:
    lines = page_text.splitlines()
    indexes = _title_line_indexes(lines)
    title = " ".join(lines[i].strip() for i in indexes)
    title = re.sub(r"\s+", " ", title).strip()
    return title or None


def _is_footer(line: str) -> bool:
    return bool(
        re.match(r"^\s*청년층\s+\d{1,3}\s*$", line)
        or re.match(
            r"^\s*\d{1,3}\s+2026\s+나에게\s+힘이\s+되는\s+복지서비스\s*$",
            line,
        )
        or re.match(r"^\s*2026\s+나에게\s+힘이\s+되는\s+복지서비스\s*$", line)
    )


def _is_table_text(text: str) -> bool:
    return any(marker in text for marker in TABLE_MARKERS)


def _layout_cells(line: str) -> list[tuple[int, str]]:
    """Return cell start positions and text from a layout-aligned table row."""
    return [
        (match.start(), match.group().strip())
        for match in re.finditer(r"\S.*?(?= {4,}|$)", line)
    ]


def _structure_country_grants(content: str) -> str:
    """Keep the country-to-amount columns together in the WELL grant table."""
    lines = content.splitlines()
    heading_index = next(
        (
            i
            for i, line in enumerate(lines)
            if re.fullmatch(r"※\s*국가별\s*지원금", _normalize_line(line))
        ),
        None,
    )
    if heading_index is None:
        return content

    country_row_index = next(
        (
            i
            for i in range(heading_index + 1, len(lines))
            if lines[i].strip()
        ),
        None,
    )
    if country_row_index is None or len(_layout_cells(lines[country_row_index])) != 5:
        return content

    amount_row_index = next(
        (
            i
            for i in range(country_row_index + 1, len(lines))
            if len(_layout_cells(lines[i])) == 5
            and all(
                re.fullmatch(r"\d+만\s*원", cell)
                for _, cell in _layout_cells(lines[i])
            )
        ),
        None,
    )
    if amount_row_index is None:
        return content

    first_country_cells = _layout_cells(lines[country_row_index])
    column_starts = [position for position, _ in first_country_cells]
    boundaries = [
        (left + right) / 2
        for left, right in zip(column_starts, column_starts[1:])
    ]
    countries = [cell.replace(",  ", ", ").rstrip(",") for _, cell in first_country_cells]

    for line in lines[country_row_index + 1 : amount_row_index]:
        for position, cell in _layout_cells(line):
            column = sum(position >= boundary for boundary in boundaries)
            countries[column] = f"{countries[column]}, {cell.rstrip(',')}"

    amounts = [
        re.sub(r"\s+", " ", cell).strip()
        for _, cell in _layout_cells(lines[amount_row_index])
    ]
    structured_rows = [
        f"국가: {country} | 국가별 지원금: {amount}"
        for country, amount in zip(countries, amounts)
    ]
    lines[heading_index] = "※ 국가별 지원금"
    lines[country_row_index : amount_row_index + 1] = structured_rows
    return "\n".join(lines)


def _make_element(
    content: str,
    *,
    element_type: str,
    subsection: str | None = None,
) -> dict[str, str]:
    content = _structure_country_grants(content).strip()
    result = {"element_type": element_type, "content": content}
    if subsection:
        result["subsection"] = subsection
    return result


def _split_faq(content: str) -> list[str]:
    """Keep each FAQ question together with its answer text."""
    groups: list[list[str]] = []
    for line in content.splitlines():
        if not line.strip():
            continue
        if line.strip().endswith("?"):
            groups.append([line.strip()])
        elif groups:
            groups[-1].append(line.strip())
        else:
            groups.append([line.strip()])
    return ["\n".join(group) for group in groups if group]


def extract_elements(page_text: str) -> list[dict[str, str]]:
    """Split a page at explicit section, FAQ, and update headings."""
    raw_lines = page_text.splitlines()
    title_indexes = set(_title_line_indexes(raw_lines))
    lines = [
        line.rstrip()
        for i, line in enumerate(raw_lines)
        if line.strip()
        and not _is_footer(line)
        and not SECTION_LINE.match(_normalize_line(line))
        and i not in title_indexes
    ]

    markers: list[tuple[int, str, str | None, str]] = []
    for i, line in enumerate(lines):
        stripped = _normalize_line(line)
        subsection = SUBSECTION_LINE.match(stripped)
        if subsection:
            label = re.sub(r"\s+", "", subsection.group("label"))
            markers.append((i, "subsection", SUBSECTION_LABELS[label], subsection.group("rest")))
        elif stripped == FAQ_HEADING:
            markers.append((i, "faq", None, ""))
        elif CHANGE_HEADING in stripped:
            markers.append((i, "change_notice", None, ""))

    if not markers:
        content = "\n".join(lines).strip()
        if not content:
            return []
        kind = "table_text" if _is_table_text(content) else "continuation_text"
        return [_make_element(content, element_type=kind)]

    elements: list[dict[str, str]] = []
    preamble = "\n".join(line for line in lines[: markers[0][0]] if line.strip()).strip()
    if preamble:
        subsection = (
            "support"
            if "지원내용" in preamble or "지원 금액" in preamble
            else None
        )
        element_type = "table_text" if _is_table_text(preamble) else "continuation_text"
        elements.append(
            _make_element(
                preamble,
                element_type=element_type,
                subsection=subsection,
            )
        )

    for marker_index, (start, marker_type, subsection, rest) in enumerate(markers):
        end = markers[marker_index + 1][0] if marker_index + 1 < len(markers) else len(lines)
        body_lines = [rest] if rest.strip() else []
        body_lines.extend(lines[start + 1 : end])
        content = "\n".join(line for line in body_lines if line.strip()).strip()

        if marker_type == "faq":
            for faq in _split_faq(content):
                elements.append(_make_element(faq, element_type="faq"))
            continue
        if marker_type == "change_notice":
            if content:
                elements.append(_make_element(content, element_type="change_notice"))
            continue

        if not content:
            continue
        element_type = "table_text" if _is_table_text(content) else subsection or "section_text"
        elements.append(
            _make_element(content, element_type=element_type, subsection=subsection)
        )

    return elements


def parse_pdf(pdf_path: Path = PDF_PATH) -> list[dict[str, Any]]:
    """Load PDF pages and attach printed page and section metadata to elements."""
    pages = PyPDFLoader(
        str(pdf_path), mode="page", extraction_mode="layout"
    ).load()
    records: list[dict[str, Any]] = []
    current_section: str | None = None
    current_title: str | None = None

    for document in pages:
        page_text = document.page_content
        pdf_page_index = document.metadata.get("page")
        if not isinstance(pdf_page_index, int):
            raise ValueError("PyPDFLoader 결과에서 PDF 쪽 인덱스를 찾지 못했습니다.")

        original_page = extract_original_page_number(page_text)
        current_section = extract_section(page_text) or current_section
        current_title = extract_title(page_text) or current_title
        if current_section is None:
            raise ValueError(f"PDF {pdf_page_index + 1}쪽에서 절 이름을 찾지 못했습니다.")

        for element in extract_elements(page_text):
            records.append(
                {
                    "page": original_page,
                    "pdf_page": pdf_page_index + 1,
                    "section": current_section,
                    "title": current_title,
                    **element,
                }
            )

    return records


def save_jsonl(records: list[dict[str, Any]], output_path: Path = OUTPUT_PATH) -> None:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("w", encoding="utf-8") as output_file:
        for record in records:
            output_file.write(json.dumps(record, ensure_ascii=False) + "\n")


def main() -> None:
    records = parse_pdf()
    save_jsonl(records)
    original_pages = sorted({record["page"] for record in records})
    print(f"저장 완료: {OUTPUT_PATH}")
    print(f"요소 수: {len(records)}")
    print(f"원본 쪽 번호: {original_pages[0]}~{original_pages[-1]} ({len(original_pages)}쪽)")


if __name__ == "__main__":
    main()
