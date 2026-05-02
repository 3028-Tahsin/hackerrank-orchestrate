markdown# Support Triage Agent

A terminal-based AI agent that triages support tickets for HackerRank, Claude, and Visa using RAG (Retrieval-Augmented Generation).

## Architecture
Ticket Input
↓
Router (pre-LLM safety checks)
↓
RAG Retriever (keyword-overlap)
↓
LLM Reasoner (Groq / Llama 3.3)
↓
Structured JSON Output → output.csv

## How It Works

1. **Router** — detects company, checks for prompt injection, harmful requests, and high-risk issues before calling the LLM
2. **RAG Retriever** — scores each corpus document by keyword overlap with the ticket, returns top 3 most relevant docs
3. **LLM Reasoner** — uses only the retrieved corpus to generate a grounded response
4. **Output** — writes structured predictions to `support_tickets/output.csv`

## Setup

### Install dependencies
pip install groq

### Set API key
export GROQ_API_KEY="your_groq_api_key"

### Run
python code/main.py

## Output Format

| Column | Values |
|--------|--------|
| status | `replied`, `escalated` |
| product_area | `account_access`, `billing`, `bug`, `security`, `general_support`, `privacy`, `interview`, `assessment`, `subscription` |
| response | User-facing answer grounded in corpus |
| justification | Concise reason for decision |
| request_type | `product_issue`, `feature_request`, `bug`, `invalid` |

## Escalation Logic

Escalates when:
- Identity theft, fraud, account hacking, security breach
- Security vulnerability reports (bug bounty)
- System-wide outage with no fix possible
- Privacy-sensitive data handling requests
- Dangerous or harmful action requests
- Prompt injection attempts detected

Replies when:
- FAQ or instructions exist in corpus
- Billing, subscription, account management questions
- Troubleshooting steps available
- General info or onboarding questions
- When in doubt → always replies

## Project Structure
code/
└── main.py          ← full agent (loader, retriever, router, reasoner)
data/
├── hackerrank/      ← HackerRank support corpus
├── claude/          ← Claude Help Center corpus
└── visa/            ← Visa support corpus
support_tickets/
├── support_tickets.csv       ← input tickets
├── sample_support_tickets.csv ← sample with expected outputs
└── output.csv                ← agent predictions

