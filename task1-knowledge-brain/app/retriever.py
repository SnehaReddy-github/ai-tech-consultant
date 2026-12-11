import hashlib
import re
from dataclasses import dataclass
import numpy as np
from rank_bm25 import BM25Okapi
from sentence_transformers import SentenceTransformer
from app.config import settings
from app.database import get_conn, utc_now_iso
from app.parser import ParsedArticle


@dataclass
class RetrievedChunk:
    chunk_id: str
    url: str
    article_title: str
    section_heading: str
    chunk_type: str
    content: str
    image_url: str | None
    score: float


def _tokenize(text: str) -> list[str]:
    return re.findall(r"[a-z0-9]+", text.lower())


def chunk_text(text: str, max_chars: int = 1100, overlap: int = 150) -> list[str]:
    text = text.strip()
    if len(text) <= max_chars:
        return [text] if text else []

    chunks: list[str] = []
    start = 0
    while start < len(text):
        end = min(len(text), start + max_chars)
        if end < len(text):
            split_at = text.rfind("\n", start + max_chars // 2, end)
            if split_at == -1:
                split_at = text.rfind(" ", start + max_chars // 2, end)
            if split_at != -1:
                end = split_at
        piece = text[start:end].strip()
        if piece:
            chunks.append(piece)
        if end >= len(text):
            break
        start = max(0, end - overlap)
    return chunks


class HybridRetriever:
    def __init__(self) -> None:
        self._model: SentenceTransformer | None = None

    @property
    def model(self) -> SentenceTransformer:
        if self._model is None:
            self._model = SentenceTransformer(settings.embedding_model)
        return self._model

    def embed(self, texts: list[str]) -> np.ndarray:
        vecs = self.model.encode(texts, normalize_embeddings=True, show_progress_bar=False)
        return np.asarray(vecs, dtype=np.float32)

    def deactivate_url(self, url: str) -> None:
        with get_conn() as conn:
            conn.execute("UPDATE chunks SET is_active = 0 WHERE url = ?", (url,))

    def index_article(self, article: ParsedArticle, image_descriptions: list[tuple[str, str, str]]) -> int:
        """
        Replace all active chunks for an article idempotently.
        image_descriptions: list of (image_url, section_heading, description)
        """
        records: list[tuple[str, str, str, str, str, str | None]] = []

        for idx, section in enumerate(article.sections):
            for sub_idx, piece in enumerate(chunk_text(section.text)):
                formatted = f"Article: {article.title}\nSection: {section.heading}\n{piece}"
                cid = hashlib.sha256(f"{article.url}:text:{idx}:{sub_idx}".encode()).hexdigest()[:24]
                records.append((cid, article.url, article.title, section.heading, "text", formatted, None))

        for img_idx, (img_url, sec_heading, desc) in enumerate(image_descriptions):
            formatted = (
                f"Article: {article.title}\nSection: {sec_heading}\n"
                f"Screenshot ({img_url}): {desc}"
            )
            cid = hashlib.sha256(f"{article.url}:image:{img_idx}:{img_url}".encode()).hexdigest()[:24]
            records.append((cid, article.url, article.title, sec_heading, "image", formatted, img_url))

        if not records:
            self.deactivate_url(article.url)
            return 0

        embeddings = self.embed([r[5] for r in records])
        now = utc_now_iso()

        with get_conn() as conn:
            conn.execute("DELETE FROM chunks WHERE url = ?", (article.url,))
            for rec, vec in zip(records, embeddings):
                conn.execute(
                    '''
                    INSERT INTO chunks (
                        chunk_id, url, article_title, section_heading,
                        chunk_type, content, image_url, embedding, is_active, created_at
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, 1, ?)
                    ''',
                    (rec[0], rec[1], rec[2], rec[3], rec[4], rec[5], rec[6], vec.tobytes(), now),
                )
        return len(records)

    def index_expert_resolution(self, escalation_id: int, question: str, answer: str, source_url: str | None) -> str:
        url = source_url or f"internal://escalation/{escalation_id}"
        title = f"Verified Expert Resolution #{escalation_id}"
        content = f"Verified Q&A\nQuestion: {question}\nApproved Expert Answer: {answer}"
        cid = f"expert-{escalation_id}"
        vec = self.embed([content])[0]
        with get_conn() as conn:
            conn.execute(
                '''
                INSERT OR REPLACE INTO chunks (
                    chunk_id, url, article_title, section_heading,
                    chunk_type, content, image_url, embedding, is_active, created_at
                ) VALUES (?, ?, ?, ?, 'expert', ?, NULL, ?, 1, ?)
                ''',
                (cid, url, title, "Expert Knowledge", content, vec.tobytes(), utc_now_iso()),
            )
        return cid

    def search(self, query: str, top_k: int = 6) -> list[RetrievedChunk]:
        with get_conn() as conn:
            rows = conn.execute(
                '''
                SELECT chunk_id, url, article_title, section_heading,
                       chunk_type, content, image_url, embedding
                FROM chunks
                WHERE is_active = 1
                '''
            ).fetchall()

        if not rows:
            return []

        q_vec = self.embed([query])[0]
        matrix = np.vstack([np.frombuffer(r["embedding"], dtype=np.float32) for r in rows])
        semantic_scores = np.clip(matrix @ q_vec, 0.0, 1.0)

        tokenized_corpus = [_tokenize(r["content"]) for r in rows]
        bm25 = BM25Okapi(tokenized_corpus)
        raw_bm25 = np.array(bm25.get_scores(_tokenize(query)), dtype=np.float32)
        max_bm25 = float(raw_bm25.max()) if raw_bm25.size > 0 else 0.0
        norm_bm25 = (raw_bm25 / max_bm25) if max_bm25 > 0 else np.zeros_like(raw_bm25)

        hybrid_scores = 0.70 * semantic_scores + 0.30 * norm_bm25
        top_indices = np.argsort(hybrid_scores)[::-1][:top_k]

        results: list[RetrievedChunk] = []
        for idx in top_indices:
            row = rows[int(idx)]
            results.append(
                RetrievedChunk(
                    chunk_id=row["chunk_id"],
                    url=row["url"],
                    article_title=row["article_title"],
                    section_heading=row["section_heading"] or "Overview",
                    chunk_type=row["chunk_type"],
                    content=row["content"],
                    image_url=row["image_url"],
                    score=round(float(hybrid_scores[int(idx)]), 4),
                )
            )
        return results


retriever = HybridRetriever()
