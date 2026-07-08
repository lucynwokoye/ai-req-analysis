/**
 * main.js
 *
 * AI for Developers - Task 3
 * Intelligent Software Requirements Analysis System
 *
 * Implements a 5-stage LangChain LCEL prompt chain that takes a client's
 * free-text project description and produces:
 *   1. Interpretation of the request
 *   2. Possible project categories
 *   3. The single best-fit category
 *   4. Missing requirements
 *   5. A final initial project assessment
 *
 * Usage:
 *   node main.js "Client project description goes here"
 *
 * Environment variables (loaded from .env in the same folder):
 *   OPENROUTER_API_KEY - API key for OpenRouter
 *   MODEL_NAME          - Model to call via OpenRouter (e.g. "openai/gpt-4o-mini")
 */

import "dotenv/config";
import fs from "node:fs";
import path from "node:path";
import { fileURLToPath } from "node:url";

import { ChatOpenAI } from "@langchain/openai";
import { PromptTemplate } from "@langchain/core/prompts";
import { StringOutputParser } from "@langchain/core/output_parsers";
import { RunnablePassthrough, RunnableLambda } from "@langchain/core/runnables";

const __dirname = path.dirname(fileURLToPath(import.meta.url));
const PROMPTS_DIR = path.join(__dirname, "prompts");

function loadPrompt(filename) {
  const filePath = path.join(PROMPTS_DIR, filename);
  return fs.readFileSync(filePath, "utf-8");
}

function assertEnv() {
  const missing = [];
  if (!process.env.OPENROUTER_API_KEY) missing.push("OPENROUTER_API_KEY");
  if (!process.env.MODEL_NAME) missing.push("MODEL_NAME");
  if (missing.length) {
    console.error(
      `Missing required environment variable(s): ${missing.join(", ")}.\n` +
        `Create a .env file in this folder (see .env.example) with these values set.`
    );
    process.exit(1);
  }
}

function printStage(title, content) {
  console.log("\n" + "=".repeat(80));
  console.log(title);
  console.log("=".repeat(80));
  console.log(content.trim());
}

// A small helper that turns "print this stage's output, then pass state through"
// into a Runnable step we can drop into the LCEL sequence.
function logStage(title, key) {
  return RunnableLambda.from((state) => {
    printStage(title, state[key]);
    return state;
  });
}

async function main() {
  assertEnv();

  const projectDescription = process.argv[2];
  if (!projectDescription || !projectDescription.trim()) {
    console.error(
      'Please provide the client project description as the first command-line argument.\n' +
        'Example: node main.js "We need an app for customers to book appointments online."'
    );
    process.exit(1);
  }

  const model = new ChatOpenAI({
    apiKey: process.env.OPENROUTER_API_KEY,
    modelName: process.env.MODEL_NAME,
    temperature: 0.3,
    configuration: {
      baseURL: "https://openrouter.ai/api/v1",
    },
  });

  const outputParser = new StringOutputParser();

  // ---- Build each stage's runnable: prompt | model | parser ----

  const interpretPrompt = PromptTemplate.fromTemplate(loadPrompt("1_interpret_request.txt"));
  const interpretChain = interpretPrompt.pipe(model).pipe(outputParser);

  const categoriesPrompt = PromptTemplate.fromTemplate(loadPrompt("2_identify_categories.txt"));
  const categoriesChain = categoriesPrompt.pipe(model).pipe(outputParser);

  const selectPrompt = PromptTemplate.fromTemplate(loadPrompt("3_select_category.txt"));
  const selectChain = selectPrompt.pipe(model).pipe(outputParser);

  const missingPrompt = PromptTemplate.fromTemplate(loadPrompt("4_extract_missing_requirements.txt"));
  const missingChain = missingPrompt.pipe(model).pipe(outputParser);

  const assessmentPrompt = PromptTemplate.fromTemplate(loadPrompt("5_generate_assessment.txt"));
  const assessmentChain = assessmentPrompt.pipe(model).pipe(outputParser);

  // ---- Compose the full 5-stage chain using LCEL ----
  // RunnablePassthrough.assign lets each stage read everything produced so
  // far (project_description + prior stage outputs) and add its own output
  // as a new key, which the next stage then has access to. logStage prints
  // each stage's result before the chain proceeds to the next one.
  const chain = RunnablePassthrough.assign({ interpretation: interpretChain })
    .pipe(logStage("STAGE 1: Interpretation of the Project Request", "interpretation"))
    .pipe(RunnablePassthrough.assign({ possible_categories: categoriesChain }))
    .pipe(logStage("STAGE 2: Possible Project Categories", "possible_categories"))
    .pipe(RunnablePassthrough.assign({ selected_category_raw: selectChain }))
    .pipe(logStage("STAGE 3: Selected Category", "selected_category_raw"))
    .pipe(
      RunnablePassthrough.assign({
        selected_category: (state) => extractSelectedCategory(state.selected_category_raw),
      })
    )
    .pipe(RunnablePassthrough.assign({ missing_requirements: missingChain }))
    .pipe(logStage("STAGE 4: Missing Requirements", "missing_requirements"))
    .pipe(RunnablePassthrough.assign({ final_assessment: assessmentChain }));

  const result = await chain.invoke({ project_description: projectDescription });

  printStage("STAGE 5: FINAL PROJECT ASSESSMENT", result.final_assessment);
  console.log("\n" + "=".repeat(80));
}

// Pulls the clean category name out of stage 3's "Selected Category: X" line
// so stage 4/5 prompts get a tidy value instead of the full reasoning block.
function extractSelectedCategory(rawText) {
  const match = rawText.match(/Selected Category:\s*(.+)/i);
  return match ? match[1].trim() : rawText.trim();
}

main().catch((err) => {
  console.error("\nSomething went wrong while running the prompt chain:");
  console.error(err.message || err);
  process.exit(1);
});
