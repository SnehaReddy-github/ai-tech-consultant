import base64
import logging
import anthropic
import httpx
from app.config import settings
from app.parser import ExtractedImage

logger = logging.getLogger(__name__)

SUPPORTED_MEDIA_TYPES = {
    "image/jpeg": "image/jpeg",
    "image/jpg": "image/jpeg",
    "image/png": "image/png",
    "image/webp": "image/webp",
    "image/gif": "image/gif",
}


async def describe_screenshot(
    client: httpx.AsyncClient,
    anthropic_client: anthropic.AsyncAnthropic,
    article_title: str,
    image: ExtractedImage,
) -> str | None:
    if not settings.anthropic_api_key or settings.anthropic_api_key == "your_anthropic_api_key_here":
        return f"Screenshot in section '{image.section_heading}' (alt: {image.alt_text or 'none'})."

    try:
        resp = await client.get(image.url, timeout=15.0, follow_redirects=True)
        resp.raise_for_status()
        content_type = resp.headers.get("content-type", "").split(";")[0].strip().lower()
        media_type = SUPPORTED_MEDIA_TYPES.get(content_type)
        if not media_type:
            return None

        # Skip tiny icons (<4KB) or huge files (>4MB)
        raw_bytes = resp.content
        if len(raw_bytes) < 4096 or len(raw_bytes) > 4 * 1024 * 1024:
            return None

        b64_data = base64.standard_b64encode(raw_bytes).decode("utf-8")

        prompt = (
            f"You are indexing a help-center screenshot for '{article_title}' "
            f"(section: '{image.section_heading}').\n"
            f"Surrounding article context: {image.surrounding_text or 'N/A'}\n\n"
            "Extract all visible UI labels, menu paths, buttons, toggles, field names, "
            "and configuration values shown in the screenshot in 2-4 concise factual sentences. "
            "Do not guess unreadable text; state if anything is unclear."
        )

        msg = await anthropic_client.messages.create(
            model=settings.vision_model,
            max_tokens=220,
            messages=[
                {
                    "role": "user",
                    "content": [
                        {
                            "type": "image",
                            "source": {
                                "type": "base64",
                                "media_type": media_type,
                                "data": b64_data,
                            },
                        },
                        {"type": "text", "text": prompt},
                    ],
                }
            ],
        )
        return msg.content[0].text.strip()
    except Exception as exc:
        logger.warning("Failed to analyze screenshot %s: %s", image.url, exc)
        return None
