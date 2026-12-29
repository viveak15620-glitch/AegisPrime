<p align="center"><img src="shield.webp" alt="AegisPrime shield" width="220"></p>

# AegisPrime

**A cybersecurity AI assistant — a custom LLM knowledge base with a live web interface.**

AegisPrime is a work-in-progress cybersecurity assistant built around a small local language model, a hand-written knowledge base, training examples, and a polished chat website. The goal is a fast, practical assistant for learning and doing cybersecurity work: web and API security, networking, Linux, forensics, bug-bounty methodology, and more.

🌐 **Live demo:** https://harshyadav180107-aegisprime.hf.space/

> ⚠️ **Status: in progress.** The website is live and the knowledge/training foundation is ready. The model itself has not yet been fine-tuned on the training examples, and the owner's rule book is still to be written. See [Project status](#-project-status) for an honest breakdown.

---

## ✨ Features

### Website (`website/`)
- Chat interface with a cybersecurity theme, icon-rail navigation, and time-based greeting
- **Chats** — streaming answers, brief/detailed response modes, numbered headings, feedback buttons, and related follow-up questions
- **Projects** — project cards with folder animations
- **Library** — uploaded files and images with search, filters, and sorting
- **Settings** — multiple colour themes (including a pure-black theme), model selection, and temperature control
- Attachments (files, folders, images), voice input, and voice replies
- Recent-chats panel with a diagonal tile opening animation
- No login required on the hosted version

### LLM pack (`llm/`)
- **26 knowledge files** covering networking, Linux, web vulnerabilities, API security, mobile security, Wi-Fi lab testing, cryptography, MITRE ATT&CK, incident response, bug-bounty methodology, Python for security, CTF approach, cloud security, forensics (basics + deep), secure coding, real-world case patterns, glossary, interview Q&A, and a 90-day study plan
- **250 training examples** (`llm/training/examples.jsonl`) in English and Hinglish
- **50-question evaluation set** with a scoring rubric (`llm/eval/questions.md`)
- **Tool runner** (`llm/tools/tool_runner.py`) — runs allowlisted security tools (nmap, ffuf, nuclei) only after explicit user confirmation, then asks the local model to explain the output
- **RAG script** (`llm/rag.py`) — ChromaDB + Ollama retrieval over the knowledge folder
- **LoRA training guide** (`llm/train_lora.md`) — MLX-based fine-tuning steps for Apple Silicon
- **Modelfile** with a placeholder for the owner's own rules

---

## 🧰 Tech stack

| Part | Technology |
| --- | --- |
| Local model | Ollama · `qwen2.5:3b` (~2 GB, runs on an 8 GB Mac) |
| Hosted model | Qwen2.5-3B-Instruct inside a Hugging Face Space (ZeroGPU) |
| Website backend | Python · FastAPI · Gradio |
| Website frontend | HTML · CSS · JavaScript (single file, no build step) |
| Knowledge / RAG | Markdown knowledge base · ChromaDB |
| Fine-tuning plan | LoRA via MLX-LM on Apple Silicon |
| Hosting | Hugging Face Spaces (free tier) |

---

## 🚀 Getting started

### Run the model locally
```bash
# Install Ollama from https://ollama.com/download, then:
ollama pull qwen2.5:3b
ollama run qwen2.5:3b
```

### Create your own model version
Edit `llm/Modelfile` to add your rules in the `SYSTEM` section, then:
```bash
cd llm
ollama create harsh-llm -f Modelfile
ollama run harsh-llm
```

### Open the website locally
Open `website/index.html` in a browser. For microphone access, serve it over localhost:
```bash
cd website
python3 -m http.server 8000
# then open http://localhost:8000
```
The local page talks to Ollama at `http://localhost:11434`. If the browser cannot connect, allow cross-origin requests and restart Ollama:
```bash
launchctl setenv OLLAMA_ORIGINS "*"
```

### Use the knowledge base (RAG)
```bash
cd llm
python3 rag.py
```

---

## 📁 Repository structure

```
aegisprime/
├── website/            # Live chat website (Hugging Face Space source)
│   ├── app.py          # Backend: serves frontend + model chat
│   ├── index.html      # Frontend (single file)
│   ├── requirements.txt
│   ├── hacker.webp     # Avatar artwork
│   └── shield.webp     # Logo artwork
└── llm/                # Local LLM pack
    ├── Modelfile       # Model definition (rules placeholder)
    ├── rag.py          # Retrieval over the knowledge folder
    ├── train_lora.md   # Fine-tuning guide
    ├── knowledge/      # 26 cybersecurity knowledge files
    ├── training/       # 250 Q&A training examples (JSONL)
    ├── eval/           # 50-question evaluation set
    └── tools/          # Allowlisted tool runner
```

---

## 📊 Project status

| Area | Status |
| --- | --- |
| Local model running (Ollama, qwen2.5:3b) | ✅ Done |
| Knowledge base (26 files) | ✅ Done |
| Training examples (250 Q&A pairs) | ✅ Ready, not yet trained into the model |
| Evaluation set (50 questions) | ✅ Done |
| Website UI (29 iterations) | ✅ Done |
| Website live on Hugging Face Spaces | ✅ Live (no login) |
| Hosted model replies | 🔄 In progress — free-GPU setup being finalised |
| Owner's rule book (Modelfile SYSTEM) | 🔄 To be written by the owner |
| LoRA fine-tuning on the examples | 🔄 Planned |
| Real-case data from ongoing work | 🔄 Ongoing |

Overall foundation progress: roughly **40–45%** of the full vision. The base model's built-in safety training remains; the knowledge base and rules shape how it answers.

**Free-hosting limits:** the hosted demo runs on a free GPU tier, so first replies can be slow (cold start) and daily usage is quota-limited. The local Ollama version has no such limits.

---

## 🤝 Contributing (work partner guide)

Two people maintain this project together. To keep work smooth:

1. **Knowledge first** — add your own notes and real cases to `llm/knowledge/` every week. Write in your own words; do not paste copyrighted book text.
2. **Training examples** — add question/answer pairs to `llm/training/examples.jsonl`, one JSON object per line, following the existing format.
3. **Test the website** — check every button and page, and keep a list of bugs you find before fixing.
4. **Stay in sync** — pull before you start work, commit small changes with clear messages, and push when done, so both partners always work on the same version.
5. **Rules are the owner's** — the Modelfile `SYSTEM` rules are written by the project owner only.
6. **Never commit secrets** — no tokens, passwords, API keys, or `.env` files. They are blocked by `.gitignore`; keep it that way.
7. **Ethics** — all security content is for authorised testing, labs, and defence. Only test systems you own or have written permission to test.

---

## 🔐 Security & ethics

AegisPrime is built for **authorised** cybersecurity work: learning, lab practice, defensive security, and permission-based testing. The tool runner only executes allowlisted tools after explicit confirmation. Do not use this project against systems without permission.

---

## 📄 License

No license has been chosen yet. Until one is added, all rights are reserved by the project owner.
