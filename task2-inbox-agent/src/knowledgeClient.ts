import { KBQueryResult } from "./types.js";

const KB_API_URL = process.env.KB_API_URL || "http://localhost:8001";
const KB_API_KEY = process.env.KB_API_KEY || "local-dev-secret-key";

export async function queryKnowledgeBrain(
  question: string,
  context?: string,
  autoEscalate = true
): Promise<KBQueryResult> {
  const controller = new AbortController();
  const timeout = setTimeout(() => controller.abort(), 15000);

  try {
    const resp = await fetch(`${KB_API_URL}/query`, {
      method: "POST",
      headers: {
        "Content-Type": "application/json",
        "X-API-Key": KB_API_KEY,
      },
      body: JSON.stringify({
        question,
        context: context ?? null,
        top_k: 5,
        auto_escalate: autoEscalate,
      }),
      signal: controller.signal,
    });

    if (!resp.ok) {
      const errText = await resp.text();
      return {
        available: false,
        answer: `Knowledge service returned HTTP ${resp.status}: ${errText}`,
        status: "service_unavailable",
        sources: [],
        image_references: [],
        confidence: 0,
        needs_human: true,
        escalation_id: null,
      };
    }

    const data = (await resp.json()) as {
      answer: string;
      status: "answered" | "insufficient_evidence";
      sources: KBQueryResult["sources"];
      image_references: string[];
      confidence: number;
      needs_human: boolean;
      escalation_id: number | null;
    };

    return {
      available: true,
      answer: data.answer,
      status: data.status,
      sources: data.sources ?? [],
      image_references: data.image_references ?? [],
      confidence: data.confidence ?? 0,
      needs_human: data.needs_human ?? false,
      escalation_id: data.escalation_id ?? null,
    };
  } catch (err) {
    const message = err instanceof Error ? err.message : String(err);
    return {
      available: false,
      answer: `Knowledge service unavailable (${message}). Do not guess product behavior.`,
      status: "service_unavailable",
      sources: [],
      image_references: [],
      confidence: 0,
      needs_human: true,
      escalation_id: null,
    };
  } finally {
    clearTimeout(timeout);
  }
}
