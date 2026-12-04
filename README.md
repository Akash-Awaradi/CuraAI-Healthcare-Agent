# CuraAI – Intelligent Healthcare AI Agent

> **Course:** BTAM531 – Artificial Intelligence (Third-Year B.Tech AI & ML)  
> **Assignment:** CIA-3 – Design and Development of an Intelligent AI Agent  
> **Disclaimer:** CuraAI is an educational general healthcare information assistant. It does **not** diagnose diseases, prescribe medications, recommend personalized dosages, or replace licensed healthcare professionals.

---

## Overview

**CuraAI** is a full-stack intelligent healthcare assistant built with a **React + Vite + Tailwind CSS** frontend and a **Python FastAPI** backend backed by **SQLite**. It implements a **hybrid AI architecture** that combines real Large Language Model reasoning (Google Gemini API, local Ollama models, or OpenAI-compatible APIs), an evidence-grounded **WHO / NHS / CDC knowledge base**, and a **rule-based clinical safety and reasoning engine**.

Unlike dummy chatbots or hardcoded keyword scripts, CuraAI:
- Maintains multi-turn conversation memory in SQLite.
- Normalizes spelling errors and informal phrasing (e.g., `"hedache"` → `"headache"`).
- Detects potential emergency warning signs (such as chest pain with breathing difficulty) and prioritizes emergency care.
- Enforces strict medical boundaries (refusing to prescribe medication or provide definitive diagnoses).
- Refuses to fabricate AI responses when credentials or models are unavailable—reporting clear diagnostic errors and troubleshooting steps instead.

---

## Intelligent Agent Architecture

```text
User Input
  │
  ▼
[1. Perception Module]          ──► Text cleanup & fuzzy spelling normalization
  │
  ▼
[2. Natural Language Understanding] ──► Intent classification, symptom & duration extraction
  │
  ▼
[3. Context Management]         ──► SQLite multi-turn conversation retrieval & thread summary
  │
  ▼
[4. Healthcare Knowledge Base]  ──► WHO / NHS / CDC article & plain-language glossary grounding
  │
  ▼
[5. Safety & Reasoning Engine]  ──► Emergency red flags, minor/pediatric rules, prescription/diagnosis guardrails
  │
  ▼
[6. AI Decision-Making]         ──► Strategy selection + augmented system prompt assembly
  │
  ▼
[7. Response Generation (LLM)]  ──► Real-time streaming (SSE) via Gemini / Ollama / OpenAI-compatible API
  │
  ▼
[8. User Feedback & Persistence]──► Markdown rendering, reasoning trace inspection, SQLite & PDF export
```

---

## Key Features

- **Landing Page:** Glassmorphic SaaS design, animated hero, SVG healthcare illustration, agent pipeline overview, and privacy/safety guarantees.
- **Interactive Dashboard:** Honest backend & AI provider live status, user-logged wellness averages & Recharts visualizations (never fabricated stats), recent conversations, and WHO/NHS/CDC education highlights.
- **AI Healthcare Chatbot:** Real-time SSE streaming responses, typing indicator, **Stop Generation**, **Regenerate**, **Copy**, **Markdown + PDF Export**, persistent SQLite history, inspectable **Agent Reasoning Trace**, and clear error diagnostics.
- **Intelligent Symptom Assessment:** Collects age group, symptoms, duration, severity, and notes; generates structured educational summary, warning signs, care guidance, reasoning trace, and follow-up questions.
- **Wellness Tracker:** Supportive logging for sleep, hydration, activity minutes, mood, and notes with editing, deletion, and Recharts trends.
- **Healthcare Knowledge Hub:** Searchable articles and plain-language medical glossary sourced from **WHO**, **NHS**, and **CDC**.
- **Consultation History & PDF Export:** Searchable session archive with downloadable ReportLab PDF consultation summaries clearly marked as educational guidance.
- **Settings & Diagnostics:** Secure backend-only API key configuration (never exposed to frontend), provider/model selection, live **Test AI Connection**, Dark/Light mode toggle, and one-click local data deletion.

---

## Project Structure

```text
CuraAI/
├── backend/
│   ├── app.py                # FastAPI server & REST/SSE endpoints
│   ├── ai_agent.py           # Hybrid 9-stage intelligent agent & LLM gateway
│   ├── safety_engine.py      # Rule-based emergency, minor & boundary checks
│   ├── knowledge_base.json   # Verified WHO/NHS/CDC articles & glossary
│   ├── database.py           # SQLite persistence layer
│   ├── pdf_generator.py      # ReportLab Consultation Summary PDF builder
│   └── requirements.txt
├── frontend/
│   ├── src/
│   │   ├── api/client.js
│   │   ├── context/AppContext.jsx
│   │   ├── components/
│   │   └── pages/
│   ├── package.json
│   └── vite.config.js
├── documentation/
│   ├── Project_Report.pdf
│   └── Viva_Questions.pdf
├── screenshots/
├── tests/
│   └── test_curaai.py
├── .env.example
├── .gitignore
├── LICENSE
├── setup.bat / setup.sh
└── start.bat / start.sh
```

---

## Installation & Running

### Option 1: One-Click Scripts (Recommended)

**Windows:**
```bat
setup.bat
start.bat
```

**Linux / macOS:**
```bash
chmod +x setup.sh start.sh
./setup.sh
./start.sh
```

### Option 2: Manual Installation

1. **Copy environment template:**
   ```bash
   cp .env.example .env
   ```
2. **Backend setup:**
   ```bash
   cd backend
   python -m venv .venv
   # Windows: .venv\Scripts\activate
   # Unix:    source .venv/bin/activate
   pip install -r requirements.txt
   uvicorn app:app --host 127.0.0.1 --port 8000 --reload
   ```
3. **Frontend setup (new terminal):**
   ```bash
   cd frontend
   npm install
   npm run dev
   ```
4. Open `http://localhost:5173` in your browser.

---

## AI Provider Configuration

1. Open **Settings** inside CuraAI (`http://localhost:5173/settings`) **or** edit `.env` in the project root.
2. Choose a provider:
   - **Google Gemini API (Recommended Cloud):** Get a free-tier key from Google AI Studio (`https://aistudio.google.com/apikey`), enter it in Settings (or `GEMINI_API_KEY` in `.env`), and select `gemini-2.5-flash`.
   - **Ollama (Offline Local AI):** Install Ollama from `https://ollama.com`, run `ollama pull llama3.2` and `ollama serve`, select **Ollama** in Settings, and verify `http://127.0.0.1:11434`.
   - **OpenAI / Groq / OpenRouter:** Select the provider, supply your API key, and choose a supported model.
3. Click **Test AI Connection** to confirm live model connectivity.

---

## Running Tests

```bash
cd CuraAI
backend\.venv\Scripts\python.exe -m pytest tests/test_curaai.py -v
```

---

## Troubleshooting

| Symptom | Cause | Resolution |
|---|---|---|
| `Backend Offline` badge | FastAPI server not running on port `8000` | Run `start.bat` or `uvicorn app:app --port 8000` inside `backend/`. |
| `MISSING_API_KEY` | No API key saved for Gemini/OpenAI/Groq | Add key in **Settings** or `.env`, then click **Test AI Connection**. |
| `INVALID_API_KEY` (HTTP 401/403) | Expired, revoked, or mistyped API key | Re-copy key cleanly in **Settings** without extra whitespace. |
| `OLLAMA_UNREACHABLE` | Ollama daemon not started or wrong port | Run `ollama serve` and `ollama pull llama3.2`. |
| `npm.ps1` execution policy error on Windows | PowerShell restricts `.ps1` scripts | Use `npm.cmd` (already configured in `setup.bat` and `start.bat`). |

---

## GitHub Upload Instructions

```bash
cd CuraAI
git init
git add .
git status   # Confirm .env, *.db, node_modules, and .venv are excluded by .gitignore
git commit -m "Initial commit: CuraAI Intelligent Healthcare AI Agent (BTAM531)"
git branch -M main
git remote add origin https://github.com/<your-username>/CuraAI.git
git push -u origin main
```

---

## License

MIT License — see [LICENSE](LICENSE).
