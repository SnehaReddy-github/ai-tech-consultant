import { z } from "zod";

export const EmailCategorySchema = z.enum([
  "how_to",
  "troubleshooting",
  "project_request",
  "refund_cancellation",
  "complaint",
  "quote_request",
  "follow_up",
]);

export type EmailCategory = z.infer<typeof EmailCategorySchema>;

export const RiskLevelSchema = z.enum(["low", "moderate", "high"]);
export type RiskLevel = z.infer<typeof RiskLevelSchema>;

export const ClassificationOutputSchema = z.object({
  category: EmailCategorySchema,
  risk_level: RiskLevelSchema,
  summary: z.string().min(5),
  needs_product_knowledge: z.boolean(),
  search_query: z.string().min(3),
});

export type ClassificationOutput = z.infer<typeof ClassificationOutputSchema>;

export const DraftOutputSchema = z.object({
  suggested_reply: z.string().min(10),
  requires_human_approval: z.boolean(),
  next_action: z.string(),
  safety_notes: z.string(),
});

export type DraftOutput = z.infer<typeof DraftOutputSchema>;

export interface KBSource {
  title: string;
  url: string;
  section: string;
  chunk_type: string;
  image_url: string | null;
  relevance: number;
}

export interface KBQueryResult {
  available: boolean;
  answer: string;
  status: "answered" | "insufficient_evidence" | "service_unavailable";
  sources: KBSource[];
  image_references: string[];
  confidence: number;
  needs_human: boolean;
  escalation_id: number | null;
}

export interface EmailRecord {
  id: string;
  sender: string;
  subject: string;
  body: string;
  expected_category?: EmailCategory;
  split?: "dev" | "test";
  status: "unprocessed" | "drafted" | "sent" | "rejected" | "escalated";
  classification?: ClassificationOutput;
  kb_result?: KBQueryResult;
  draft?: DraftOutput;
  final_sent_reply?: string;
  human_edited?: boolean;
  reviewer_note?: string;
  prompt_version?: string;
  auto_sent?: boolean;
  latency_ms?: number;
  cost_usd?: number;
  updated_at?: string;
}

export interface CategoryAutonomyState {
  category: EmailCategory;
  consecutive_unedited_approvals: number;
  total_reviewed: number;
  total_edited: number;
  autonomous_enabled: boolean;
  safety_locked: boolean;
  last_event: string;
}

export interface PromptVersion {
  version: string;
  notes: string;
  tone_instructions: string;
  created_at: string;
}

export interface InboxState {
  active_prompt_version: string;
  prompt_versions: PromptVersion[];
  autonomy: Record<EmailCategory, CategoryAutonomyState>;
  emails: EmailRecord[];
}
