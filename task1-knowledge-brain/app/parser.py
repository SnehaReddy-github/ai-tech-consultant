import hashlib
import re
from dataclasses import dataclass, field
from urllib.parse import urljoin
from bs4 import BeautifulSoup, Tag


@dataclass
class ExtractedImage:
    url: str
    alt_text: str
    surrounding_text: str
    section_heading: str


@dataclass
class ExtractedSection:
    heading: str
    text: str


@dataclass
class ParsedArticle:
    url: str
    title: str
    content_hash: str
    full_text: str
    sections: list[ExtractedSection] = field(default_factory=list)
    images: list[ExtractedImage] = field(default_factory=list)


NOISE_SELECTORS = [
    "nav", "header", "footer", "script", "style", "noscript",
    ".sidebar", ".breadcrumb", ".breadcrumbs", ".related-articles",
    ".article-vote", ".article-comments", "#header", "#footer"
]

IGNORED_IMG_PATTERNS = re.compile(
    r"(logo|avatar|icon|emoji|badge|spinner|pixel|tracking|1x1|\.svg$)",
    re.IGNORECASE,
)


def parse_article_html(url: str, html: str) -> ParsedArticle:
    soup = BeautifulSoup(html, "lxml")

    title_tag = soup.find("h1") or soup.find("title")
    title = title_tag.get_text(" ", strip=True) if title_tag else url.split("/")[-1]
    title = re.sub(r"\s*[:|-]\s*Brilliant Directories.*$", "", title).strip()

    for selector in NOISE_SELECTORS:
        for bad in soup.select(selector):
            bad.decompose()

    main_container = (
        soup.select_one("article")
        or soup.select_one(".article-body")
        or soup.select_one(".fw-content")
        or soup.select_one("main")
        or soup.body
        or soup
    )

    sections: list[ExtractedSection] = []
    images: list[ExtractedImage] = []
    seen_img_urls: set[str] = set()

    current_heading = "Overview"
    current_lines: list[str] = []

    def flush_section() -> None:
        nonlocal current_lines
        body = "\n".join(line for line in current_lines if line.strip()).strip()
        if body:
            sections.append(ExtractedSection(heading=current_heading, text=body))
        current_lines = []

    for elem in main_container.descendants:
        if not isinstance(elem, Tag):
            continue

        if elem.name in {"h1", "h2", "h3", "h4"}:
            heading_text = elem.get_text(" ", strip=True)
            if heading_text and heading_text != title:
                flush_section()
                current_heading = heading_text

        elif elem.name in {"p", "li", "pre", "blockquote"}:
            # Avoid duplicating nested <p> inside <li>
            if elem.name == "p" and elem.find_parent("li"):
                continue
            txt = elem.get_text(" ", strip=True)
            if txt:
                prefix = "- " if elem.name == "li" else ""
                current_lines.append(f"{prefix}{txt}")

        elif elem.name == "table":
            rows_text = []
            for tr in elem.find_all("tr"):
                cells = [c.get_text(" ", strip=True) for c in tr.find_all(["th", "td"])]
                if any(cells):
                    rows_text.append(" | ".join(cells))
            if rows_text:
                current_lines.append("\n".join(rows_text))

        elif elem.name == "img":
            raw_src = elem.get("src") or elem.get("data-src") or ""
            if not raw_src or raw_src.startswith("data:"):
                continue
            abs_url = urljoin(url, raw_src.strip())
            if abs_url in seen_img_urls or IGNORED_IMG_PATTERNS.search(abs_url):
                continue
            seen_img_urls.add(abs_url)

            alt = (elem.get("alt") or "").strip()
            context_snippet = " ".join(current_lines[-3:])[-400:]
            images.append(
                ExtractedImage(
                    url=abs_url,
                    alt_text=alt,
                    surrounding_text=context_snippet,
                    section_heading=current_heading,
                )
            )

    flush_section()

    if not sections:
        fallback_text = main_container.get_text("\n", strip=True)
        if fallback_text:
            sections.append(ExtractedSection(heading="Overview", text=fallback_text))

    full_text = "\n\n".join(f"## {s.heading}\n{s.text}" for s in sections)
    content_hash = hashlib.sha256(f"{title}\n{full_text}".encode("utf-8")).hexdigest()

    return ParsedArticle(
        url=url,
        title=title,
        content_hash=content_hash,
        full_text=full_text,
        sections=sections,
        images=images,
    )
