# AI Requirements Analysis Chain

KodeCamp AI for Developers — Task 3

A 5-stage LangChain LCEL prompt chain that turns a client's free-text project
description into a structured initial project assessment, ready for
estimation and team assignment.

## Pipeline

```
project_description
      │
      ▼
1. Interpret the Project Request      (prompts/1_interpret_request.txt)
      │
      ▼
2. Identify Possible Categories       (prompts/2_identify_categories.txt)
      │
      ▼
3. Select the Best Category           (prompts/3_select_category.txt)
      │
      ▼
4. Extract Missing Requirements       (prompts/4_extract_missing_requirements.txt)
      │
      ▼
5. Generate Initial Assessment        (prompts/5_generate_assessment.txt)
```

Each stage is built as `PromptTemplate | ChatOpenAI | StringOutputParser`
and the whole pipeline is composed with `RunnablePassthrough.assign(...)`
LCEL calls, so each stage's output is added to a shared state object and
becomes available as an input variable to every later stage. The output of
every stage is printed to the console before the next stage runs, and the
final assessment is printed clearly at the end.

## Requirements

- Node.js 18+
- An [OpenRouter](https://openrouter.ai/keys) API key

## Setup

```bash
npm install
cp .env.example .env
# then edit .env and set OPENROUTER_API_KEY and MODEL_NAME
```

## Usage

```bash
node main.js "We need a platform where customers can book appointments with our stylists online, pay upfront, and get reminders before their session."
```

The project description is read from the first command-line argument. Wrap
it in quotes since it's free text.

## Project Structure

```
.
├── main.js                                  # entry point, builds and runs the LCEL chain
├── prompts/
│   ├── 1_interpret_request.txt
│   ├── 2_identify_categories.txt
│   ├── 3_select_category.txt
│   ├── 4_extract_missing_requirements.txt
│   └── 5_generate_assessment.txt
├── package.json
├── .env.example
└── .gitignore
```

## Notes

- `OPENROUTER_API_KEY` and `MODEL_NAME` are read from environment variables
  (via a local `.env` file, loaded with `dotenv`) — no API key is hardcoded.
- The available project categories are fixed and enforced via the prompts:
  Web Application, Mobile Application, API / Backend Service, Data Analytics
  Platform, AI / Machine Learning System, E-Commerce Platform, Enterprise
  Management System, System Integration, DevOps / Infrastructure Automation,
  General Software Project.
