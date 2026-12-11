import path from "node:path";
import dotenv from "dotenv";
import cors from "cors";
import express, { Request, Response } from "express";
import { z } from "zod";
import { loadState, recordHumanDecision, saveState } from "./db.js";
import { processEmail } from "./pipeline.js";

dotenv.config({ path: path.resolve(process.cwd(), "..", ".env") });

const app = express();
const PORT = Number(process.env.TASK2_PORT || 8002);

app.use(cors());
app.use(express.json());
app.use(express.static(path.resolve(process.cwd(), "public")));

app.get("/health", (_req: Request, res: Response) => {
  const state = loadState();
  res.json({
    status: "ok",
    service: "inbox-agent",
    total_emails: state.emails.length,
    active_prompt_version: state.active_prompt_version,
  });
});

app.get("/api/state", (_req: Request, res: Response) => {
  res.json(loadState());
});

const NewEmailSchema = z.object({
  sender: z.string().email(),
  subject: z.string().min(2),
  body: z.string().min(5),
});

app.post("/api/emails", async (req: Request, res: Response) => {
  try {
    const parsed = NewEmailSchema.parse(req.body);
    const state = loadState();
    const newId = `EM-${String(state.emails.length + 1).padStart(3, "0")}`;
    const record = {
      id: newId,
      sender: parsed.sender,
      subject: parsed.subject,
      body: parsed.body,
      status: "unprocessed" as const,
    };
    state.emails.unshift(record);
    await processEmail(record, state);
    saveState(state);
    res.json(record);
  } catch (err) {
    res.status(400).json({ error: err instanceof Error ? err.message : String(err) });
  }
});

app.post("/api/emails/:id/process", async (req: Request, res: Response) => {
  try {
    const state = loadState();
    const email = state.emails.find((e) => e.id === req.params.id);
    if (!email) {
      res.status(404).json({ error: "Email not found" });
      return;
    }
    await processEmail(email, state);
    saveState(state);
    res.json(email);
  } catch (err) {
    res.status(500).json({ error: err instanceof Error ? err.message : String(err) });
  }
});

const ReviewSchema = z.object({
  action: z.enum(["approve", "edit", "reject"]),
  final_reply: z.string().min(1),
  reviewer_note: z.string().optional(),
});

app.post("/api/emails/:id/review", (req: Request, res: Response) => {
  try {
    const body = ReviewSchema.parse(req.body);
    const state = loadState();
    const email = state.emails.find((e) => e.id === req.params.id);
    if (!email) {
      res.status(404).json({ error: "Email not found" });
      return;
    }
    recordHumanDecision(state, email, body.action, body.final_reply, body.reviewer_note);
    saveState(state);
    res.json({ email, autonomy: state.autonomy });
  } catch (err) {
    res.status(400).json({ error: err instanceof Error ? err.message : String(err) });
  }
});

const PromptUpdateSchema = z.object({
  version: z.string().min(2),
  notes: z.string().min(2),
  tone_instructions: z.string().min(5),
});

app.post("/api/prompts", (req: Request, res: Response) => {
  try {
    const body = PromptUpdateSchema.parse(req.body);
    const state = loadState();
    state.prompt_versions.push({
      version: body.version,
      notes: body.notes,
      tone_instructions: body.tone_instructions,
      created_at: new Date().toISOString(),
    });
    state.active_prompt_version = body.version;
    saveState(state);
    res.json({ active_prompt_version: state.active_prompt_version, prompt_versions: state.prompt_versions });
  } catch (err) {
    res.status(400).json({ error: err instanceof Error ? err.message : String(err) });
  }
});

app.listen(PORT, () => {
  console.log(`Task 2 Inbox Agent running on http://localhost:${PORT}`);
});
