import asyncio
import logging
import xml.etree.ElementTree as ET
import anthropic
import httpx
from app.config import settings
from app.database import get_conn, utc_now_iso
from app.parser import parse_article_html
from app.retriever import retriever
from app.vision import describe_screenshot

logger = logging.getLogger(__name__)


def parse_sitemap_xml(xml_text: str) -> list[dict[str, str | None]]:
    root = ET.fromstring(xml_text)
    entries: list[dict[str, str | None]] = []
    seen: set[str] = set()

    for url_elem in root.findall(".//{*}url"):
        loc_elem = url_elem.find("{*}loc")
        if loc_elem is None or not loc_elem.text:
            continue
        loc = loc_elem.text.strip()
        if not loc.startswith("http") or loc in seen:
            continue
        seen.add(loc)
        lastmod_elem = url_elem.find("{*}lastmod")
        lastmod = lastmod_elem.text.strip() if (lastmod_elem is not None and lastmod_elem.text) else None
        entries.append({"url": loc, "lastmod": lastmod})

    return entries


async def fetch_with_retry(client: httpx.AsyncClient, url: str) -> str:
    delay = 1.0
    for attempt in range(1, settings.max_retries + 1):
        try:
            resp = await client.get(url, timeout=settings.request_timeout_seconds, follow_redirects=True)
            if resp.status_code in {404, 410}:
                raise ValueError(f"Permanent HTTP {resp.status_code}")
            resp.raise_for_status()
            return resp.text
        except ValueError:
            raise
        except Exception as exc:
            if attempt == settings.max_retries:
                raise RuntimeError(f"Failed after {attempt} attempts: {exc}") from exc
            await asyncio.sleep(delay)
            delay *= 2.0
    raise RuntimeError("Unreachable retry loop")


async def run_ingestion(limit: int | None = None, include_images: bool = True) -> dict:
    started_at = utc_now_iso()
    with get_conn() as conn:
        cur = conn.execute(
            "INSERT INTO ingestion_runs (started_at, status) VALUES (?, 'running')",
            (started_at,),
        )
        run_id = cur.lastrowid

    headers = {"User-Agent": "AI-Tech-Consultant-KB-Bot/1.0 (Educational Capstone)"}
    async with httpx.AsyncClient(headers=headers) as http_client:
        xml_text = await fetch_with_retry(http_client, settings.sitemap_url)
        sitemap_entries = parse_sitemap_xml(xml_text)

        sitemap_map = {e["url"]: e["lastmod"] for e in sitemap_entries if e["url"]}

        with get_conn() as conn:
            existing_rows = conn.execute(
                "SELECT url, lastmod, content_hash, status FROM crawl_manifest"
            ).fetchall()
        existing_map = {r["url"]: dict(r) for r in existing_rows}

        # Deactivate pages removed from the sitemap
        removed_urls = set(existing_map.keys()) - set(sitemap_map.keys())
        removed_count = 0
        for rem_url in removed_urls:
            if existing_map[rem_url]["status"] != "removed":
                retriever.deactivate_url(rem_url)
                with get_conn() as conn:
                    conn.execute(
                        "UPDATE crawl_manifest SET status = 'removed', updated_at = ? WHERE url = ?",
                        (utc_now_iso(), rem_url),
                    )
                removed_count += 1

        # Determine pages to crawl (new, changed lastmod, or previously failed/pending)
        candidates: list[tuple[str, str | None, bool]] = []
        unchanged_count = 0
        for entry in sitemap_entries:
            u = entry["url"]
            lm = entry["lastmod"]
            if not u:
                continue
            prev = existing_map.get(u)
            if prev is None:
                candidates.append((u, lm, True))
            elif prev["status"] in {"failed", "pending"}:
                candidates.append((u, lm, False))
            elif lm and prev["lastmod"] and lm != prev["lastmod"]:
                candidates.append((u, lm, False))
            else:
                unchanged_count += 1

        if limit is not None:
            candidates = candidates[:limit]

        semaphore = asyncio.Semaphore(settings.max_concurrent_requests)
        anthropic_client = anthropic.AsyncAnthropic(api_key=settings.anthropic_api_key)

        stats = {
            "added": 0,
            "updated": 0,
            "removed": removed_count,
            "unchanged": unchanged_count,
            "failed": 0,
        }
        lock = asyncio.Lock()

        async def process_one(url: str, lastmod: str | None, is_new: bool) -> None:
            async with semaphore:
                await asyncio.sleep(settings.crawl_delay_seconds)
                try:
                    html = await fetch_with_retry(http_client, url)
                    parsed = parse_article_html(url, html)

                    prev = existing_map.get(url)
                    if prev and prev.get("content_hash") == parsed.content_hash and prev.get("status") == "completed":
                        with get_conn() as conn:
                            conn.execute(
                                "UPDATE crawl_manifest SET lastmod = ?, updated_at = ? WHERE url = ?",
                                (lastmod, utc_now_iso(), url),
                            )
                        async with lock:
                            stats["unchanged"] += 1
                        return

                    img_descriptions: list[tuple[str, str, str]] = []
                    if include_images and parsed.images:
                        for img in parsed.images[:5]:
                            desc = await describe_screenshot(
                                http_client, anthropic_client, parsed.title, img
                            )
                            if desc:
                                img_descriptions.append((img.url, img.section_heading, desc))

                    retriever.index_article(parsed, img_descriptions)

                    with get_conn() as conn:
                        conn.execute(
                            '''
                            INSERT INTO crawl_manifest (
                                url, lastmod, title, content_hash, status, attempts, last_error, updated_at
                            ) VALUES (?, ?, ?, ?, 'completed', 1, NULL, ?)
                            ON CONFLICT(url) DO UPDATE SET
                                lastmod = excluded.lastmod,
                                title = excluded.title,
                                content_hash = excluded.content_hash,
                                status = 'completed',
                                attempts = crawl_manifest.attempts + 1,
                                last_error = NULL,
                                updated_at = excluded.updated_at
                            ''',
                            (url, lastmod, parsed.title, parsed.content_hash, utc_now_iso()),
                        )

                    async with lock:
                        if is_new:
                            stats["added"] += 1
                        else:
                            stats["updated"] += 1

                except Exception as exc:
                    logger.error("Ingestion error for %s: %s", url, exc)
                    with get_conn() as conn:
                        conn.execute(
                            '''
                            INSERT INTO crawl_manifest (
                                url, lastmod, status, attempts, last_error, updated_at
                            ) VALUES (?, ?, 'failed', 1, ?, ?)
                            ON CONFLICT(url) DO UPDATE SET
                                status = 'failed',
                                attempts = crawl_manifest.attempts + 1,
                                last_error = excluded.last_error,
                                updated_at = excluded.updated_at
                            ''',
                            (url, lastmod, str(exc)[:500], utc_now_iso()),
                        )
                    async with lock:
                        stats["failed"] += 1

        await asyncio.gather(*(process_one(u, lm, is_new) for u, lm, is_new in candidates))

    with get_conn() as conn:
        conn.execute(
            '''
            UPDATE ingestion_runs
            SET finished_at = ?, status = 'completed',
                added_count = ?, updated_count = ?, removed_count = ?,
                unchanged_count = ?, failed_count = ?
            WHERE id = ?
            ''',
            (
                utc_now_iso(),
                stats["added"],
                stats["updated"],
                stats["removed"],
                stats["unchanged"],
                stats["failed"],
                run_id,
            ),
        )

    return {"run_id": run_id, **stats}
