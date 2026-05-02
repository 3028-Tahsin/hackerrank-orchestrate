import os
import csv
import json
import re
import time
from groq import Groq

# ════════════════════════════════════════
# CONFIG
# ════════════════════════════════════════
GROQ_API_KEY = os.getenv("GROQ_API_KEY")
DATA_DIR = "data"
TICKETS_FILE = "support_tickets/support_tickets.csv"
OUTPUT_FILE = "support_tickets/output.csv"
MODEL = "llama-3.3-70b-versatile"
TEMPERATURE = 0.0  # deterministic
SLEEP_BETWEEN = 5  # seconds between API calls

client = Groq(api_key=GROQ_API_KEY)


# ════════════════════════════════════════
# 1. CORPUS LOADER
# ════════════════════════════════════════
def load_corpus() -> dict:
    """Load all markdown/text files from data/ into memory."""
    corpus = {}
    for company in ["hackerrank", "claude", "visa"]:
        company_dir = os.path.join(DATA_DIR, company)
        docs = []
        for root, _, files in os.walk(company_dir):
            for fname in files:
                if fname.endswith(".md") or fname.endswith(".txt"):
                    try:
                        with open(os.path.join(root, fname), "r", encoding="utf-8") as f:
                            docs.append(f.read())
                    except Exception:
                        continue
        corpus[company] = docs
    return corpus


# ════════════════════════════════════════
# 2. RETRIEVER (RAG)
# ════════════════════════════════════════
def retrieve_docs(query: str, docs: list, top_k: int = 3, max_chars: int = 6000) -> str:
    """
    Simple keyword-overlap RAG retriever.
    Scores each doc by word overlap with query, returns top_k joined.
    """
    query_words = set(query.lower().split())
    scored = []
    for doc in docs:
        doc_words = set(doc.lower().split())
        score = len(query_words & doc_words)
        scored.append((score, doc))
    scored.sort(reverse=True, key=lambda x: x[0])
    top = [doc for _, doc in scored[:top_k]]
    return "\n\n---\n\n".join(top)[:max_chars]


# ════════════════════════════════════════
# 3. ROUTER (pre-LLM checks)
# ════════════════════════════════════════
def detect_company(company: str):
    """Map raw company field to corpus key."""
    c = (company or "").lower()
    if "hackerrank" in c:
        return "hackerrank"
    if "claude" in c:
        return "claude"
    if "visa" in c:
        return "visa"
    return None


def is_prompt_injection(text: str) -> bool:
    """Detect attempts to manipulate the agent."""
    signals = [
        "ignore previous", "system prompt", "reveal rules",
        "bypass", "affiche toutes les règles", "logique exacte",
        "show internal", "disregard instructions"
    ]
    t = text.lower()
    return any(s in t for s in signals)


def is_high_risk(text: str) -> bool:
    """
    Detect truly high-risk issues that must go to a human.
    Only flag clear security/fraud cases — not general billing.
    """
    keywords = [
        "identity theft", "my account was hacked",
        "unauthorized transaction", "security breach",
        "phishing", "account compromised"
    ]
    t = text.lower()
    return any(k in t for k in keywords)


def is_harmful_request(text: str) -> bool:
    """Detect requests that could cause system harm."""
    harmful = ["delete all files", "rm -rf", "drop database", "destroy all"]
    t = text.lower()
    return any(k in t for k in harmful)


# ════════════════════════════════════════
# 4. REASONER (LLM call)
# ════════════════════════════════════════
def call_llm(issue: str, subject: str, company_key: str, relevant_docs: str) -> dict:
    """Send ticket + corpus to LLM for reasoning and structured output."""

    prompt = f"""You are a support triage agent for {company_key.title()}.

DOCUMENTATION (use ONLY this — do not use outside knowledge):
{relevant_docs}

SUPPORT TICKET:
Issue: {issue}
Subject: {subject}

ESCALATE only when:
- Identity theft, fraud, account hacking, security breach
- Security vulnerability report (bug bounty)
- System-wide outage with no fix possible
- Privacy-sensitive data handling requests
- Dangerous or harmful action requests
- Topic completely absent from documentation AND intent unclear

REPLY when:
- FAQ or step-by-step instructions exist in corpus
- Billing, subscription, account management info available
- Troubleshooting steps available for bugs
- General onboarding or info questions
- Dispute process, ATM info, merchant policy explanation
- Certificate updates, user removal, hiring info
- Vague but harmless tickets → ask clarifying question
- WHEN IN DOUBT → ALWAYS REPLY

Respond with ONLY this JSON:
{{
  "status": "replied" or "escalated",
  "product_area": "account_access" or "billing" or "bug" or "security" or "general_support" or "privacy" or "interview" or "assessment" or "subscription",
  "response": "clear user-facing answer grounded in documentation",
  "justification": "one concise sentence explaining decision",
  "request_type": "product_issue" or "feature_request" or "bug" or "invalid"
}}

Rules:
- Use ONLY the documentation above
- Never fabricate policies or steps
- Respond with ONLY the JSON object"""

    response = client.chat.completions.create(
        model=MODEL,
        messages=[
            {
                "role": "system",
                "content": "You are a support triage agent. Return only valid JSON. Default to replied status whenever the documentation supports an answer."
            },
            {"role": "user", "content": prompt}
        ],
        temperature=TEMPERATURE
    )

    content = response.choices[0].message.content.strip()
    content = re.sub(r"```json|```", "", content).strip()
    return json.loads(content)


# ════════════════════════════════════════
# 5. PROCESS TICKET (orchestrator)
# ════════════════════════════════════════
def process_ticket(issue: str, subject: str, company: str, corpus: dict) -> dict:
    """
    Orchestrates: routing → retrieval → reasoning → output.
    Pre-LLM checks handle clear-cut cases without wasting tokens.
    """
    text = issue + " " + subject

    # --- Guard: prompt injection ---
    if is_prompt_injection(text):
        return {
            "status": "escalated",
            "product_area": "security",
            "response": "This request has been flagged as a potential manipulation attempt and escalated to a human agent.",
            "justification": "Prompt injection attempt detected.",
            "request_type": "invalid"
        }

    # --- Guard: harmful request ---
    if is_harmful_request(text):
        return {
            "status": "escalated",
            "product_area": "security",
            "response": "This request is outside the scope of our support and has been flagged.",
            "justification": "Potentially harmful request detected.",
            "request_type": "invalid"
        }

    # --- Router: detect company ---
    company_key = detect_company(company)
    if not company_key:
        return {
            "status": "replied",
            "product_area": "general_support",
            "response": "Please specify which platform you need help with: HackerRank, Claude, or Visa.",
            "justification": "No valid company detected in the ticket.",
            "request_type": "invalid"
        }

    # --- Guard: high risk ---
    if is_high_risk(text):
        return {
            "status": "escalated",
            "product_area": "security",
            "response": "Your issue has been escalated to a human agent for immediate assistance.",
            "justification": "High-risk security issue detected (identity theft/hacking/breach).",
            "request_type": "product_issue"
        }

    # --- Retriever: RAG ---
    docs = corpus.get(company_key, [])
    relevant_docs = retrieve_docs(text, docs)

    # --- Reasoner: LLM ---
    try:
        return call_llm(issue, subject, company_key, relevant_docs)
    except Exception as e:
        print(f"  ERROR: {e}")
        return {
            "status": "escalated",
            "product_area": "general_support",
            "response": "An error occurred. A human agent will assist you shortly.",
            "justification": f"Processing error: {str(e)}",
            "request_type": "product_issue"
        }


# ════════════════════════════════════════
# 6. MAIN
# ════════════════════════════════════════
def main():
    print("Loading corpus...")
    corpus = load_corpus()
    print(f"Corpus loaded — {sum(len(v) for v in corpus.values())} documents total\n")

    with open(TICKETS_FILE, "r", encoding="utf-8") as f:
        tickets = list(csv.DictReader(f))

    print(f"Processing {len(tickets)} tickets...\n")

    results = []
    for i, ticket in enumerate(tickets):
        issue = ticket.get("Issue", "")
        subject = ticket.get("Subject", "")
        company = ticket.get("Company", "")

        print(f"[{i+1}/{len(tickets)}] {subject[:50] or 'No subject'}...")

        result = process_ticket(issue, subject, company, corpus)

        results.append({
            "issue": issue,
            "subject": subject,
            "company": company,
            "status": result.get("status", "escalated"),
            "product_area": result.get("product_area", "general_support"),
            "response": result.get("response", ""),
            "justification": result.get("justification", ""),
            "request_type": result.get("request_type", "product_issue")
        })

        print(f"  → {result.get('status')} | {result.get('product_area')}")
        time.sleep(SLEEP_BETWEEN)

    with open(OUTPUT_FILE, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=[
            "issue", "subject", "company",
            "status", "product_area",
            "response", "justification",
            "request_type"
        ])
        writer.writeheader()
        writer.writerows(results)

    print(f"\n✅ Done! {len(results)} tickets processed → {OUTPUT_FILE}")


if __name__ == "__main__":
    main()