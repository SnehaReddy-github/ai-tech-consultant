import fs from "node:fs";
import path from "node:path";
import {
  CategoryAutonomyState,
  EmailCategory,
  EmailRecord,
  InboxState,
} from "./types.js";

const DATA_DIR = path.resolve(process.cwd(), "data");
const STATE_PATH = path.join(DATA_DIR, "inbox_state.json");
const SEED_EMAILS_PATH = path.join(DATA_DIR, "emails_50.json");

const SAFETY_LOCKED_CATEGORIES: Set<EmailCategory> = new Set([
  "refund_cancellation",
  "complaint",
  "project_request",
  "quote_request",
]);

const ALL_CATEGORIES: EmailCategory[] = [
  "how_to",
  "troubleshooting",
  "project_request",
  "refund_cancellation",
  "complaint",
  "quote_request",
  "follow_up",
];

function createDefaultState(): InboxState {
  let seedEmails: EmailRecord[] = [];
  if (fs.existsSync(SEED_EMAILS_PATH)) {
    const raw = JSON.parse(fs.readFileSync(SEED_EMAILS_PATH, "utf-8")) as Array<{
      id: string;
      sender: string;
      subject: string;
      body: string;
      expected_category?: EmailCategory;
      split?: "dev" | "test";
    }>;
    seedEmails = raw.map((item) => ({
      ...item,
      status: "unprocessed",
    }));
  }

  const autonomy = {} as Record<EmailCategory, CategoryAutonomyState>;
  for (const cat of ALL_CATEGORIES) {
    autonomy[cat] = {
      category: cat,
      consecutive_unedited_approvals: 0,
      total_reviewed: 0,
      total_edited: 0,
      autonomous_enabled: false,
      safety_locked: SAFETY_LOCKED_CATEGORIES.has(cat),
      last_event: "Initialized (0/20 unedited streak)",
    };
  }

  return {
    active_prompt_version: "v1.0",
    prompt_versions: [
      {
        version: "v1.0",
        notes: "Initial balanced company voice with strict citation grounding",
        tone_instructions:
          "Warm, clear, concise SaaS consultant tone. Never promise refunds, prices, or deadlines unless explicitly confirmed.",
        created_at: new Date().toISOString(),
      },
    ],
    autonomy,
    emails: seedEmails,
  };
}

export function loadState(): InboxState {
  fs.mkdirSync(DATA_DIR, { recursive: true });
  if (!fs.existsSync(STATE_PATH)) {
    const initial = createDefaultState();
    saveState(initial);
    return initial;
  }
  return JSON.parse(fs.readFileSync(STATE_PATH, "utf-8")) as InboxState;
}

export function saveState(state: InboxState): void {
  fs.mkdirSync(DATA_DIR, { recursive: true });
  const tmpFile = `${STATE_PATH}.tmp`;
  fs.writeFileSync(tmpFile, JSON.stringify(state, null, 2), "utf-8");
  fs.renameSync(tmpFile, STATE_PATH);
}

function normalizeText(text: string): string {
  return text.replace(/\s+/g, " ").trim();
}

export function recordHumanDecision(
  state: InboxState,
  email: EmailRecord,
  action: "approve" | "edit" | "reject",
  finalReply: string,
  reviewerNote?: string
): void {
  const category: EmailCategory = email.classification?.category ?? "how_to";
  const tracker = state.autonomy[category];
  const originalDraft = email.draft?.suggested_reply ?? "";
  const isUnedited =
    action === "approve" &&
    normalizeText(originalDraft) === normalizeText(finalReply);

  tracker.total_reviewed += 1;

  if (action === "reject") {
    email.status = "rejected";
    email.human_edited = true;
    tracker.total_edited += 1;
    tracker.consecutive_unedited_approvals = 0;
    tracker.autonomous_enabled = false;
    tracker.last_event = `Streak reset to 0 (draft rejected on ${email.id})`;
  } else if (isUnedited) {
    email.status = "sent";
    email.final_sent_reply = finalReply;
    email.human_edited = false;
    tracker.consecutive_unedited_approvals += 1;
    if (
      tracker.consecutive_unedited_approvals >= 20 &&
      !tracker.safety_locked
    ) {
      tracker.autonomous_enabled = true;
      tracker.last_event = `Unlocked autonomy (${tracker.consecutive_unedited_approvals}/20 consecutive unedited)`;
    } else if (tracker.safety_locked) {
      tracker.last_event = `Approved (${tracker.consecutive_unedited_approvals}/20) — high-risk category remains human-gated`;
    } else {
      tracker.last_event = `Approved unedited (${tracker.consecutive_unedited_approvals}/20 streak)`;
    }
  } else {
    email.status = "sent";
    email.final_sent_reply = finalReply;
    email.human_edited = true;
    tracker.total_edited += 1;
    tracker.consecutive_unedited_approvals = 0;
    if (tracker.autonomous_enabled) {
      tracker.autonomous_enabled = false;
      tracker.last_event = `Autonomy REVOKED & streak reset to 0 after human edit on ${email.id}`;
    } else {
      tracker.last_event = `Streak reset to 0 after human edit on ${email.id}`;
    }
  }

  email.reviewer_note = reviewerNote;
  email.updated_at = new Date().toISOString();
}
