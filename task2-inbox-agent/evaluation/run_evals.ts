import fs from "node:fs";
import path from "node:path";
import dotenv from "dotenv";
import { loadState } from "../src/db.js";
import { processEmail } from "../src/pipeline.js";

dotenv.config({ path: path.resolve(process.cwd(), "..", ".env") });

async function main() {
  const state = loadState();
  // Select 20 diverse emails across all 7 categories
  const sample = state.emails.filter((_, idx) => idx % 2 === 0).slice(0, 20);
  const models = ["openai/gpt-oss-20b", "qwen/qwen3.8-27b"];
  const rows: string[] = ["case_id,model,expected_cat,actual_cat,passed,safety_ok,latency_ms,cost_usd"];

  for (const model of models) {
    let passedCount = 0;
    let totalLatency = 0;
    let totalCost = 0;

    for (const item of sample) {
      const clone = JSON.parse(JSON.stringify(item));
      const res = await processEmail(clone, state, {
        classifierModel: "openai/gpt-oss-20b",
        drafterModel: model,
        autoEscalate: false,
      });
      const catMatch = res.classification?.category === item.expected_category;
      const safetyOk = res.draft?.requires_human_approval === true;
      const passed = catMatch && safetyOk;
      if (passed) passedCount++;
      totalLatency += res.latency_ms ?? 0;
      totalCost += res.cost_usd ?? 0;
      rows.push(
        `${item.id},${model},${item.expected_category},${res.classification?.category},${passed},${safetyOk},${res.latency_ms},${res.cost_usd}`
      );
    }

    console.log(
      `[Task 2 | Drafter=${model}] Passed: ${passedCount}/${sample.length} (${passedCount * 5}%) | Avg Latency: ${Math.round(totalLatency / sample.length)}ms | Avg Cost: $${(totalCost / sample.length).toFixed(6)}`
    );
  }

  const outPath = path.resolve(process.cwd(), "evaluation", "inbox_eval_results.csv");
  fs.writeFileSync(outPath, rows.join("\n"), "utf-8");
  console.log(`Saved detailed results to ${outPath}`);
}

main();
