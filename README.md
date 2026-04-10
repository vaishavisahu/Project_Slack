## SmartestMember — step-by-step RAG Slack bot (local Chroma)

This project builds a Slack “resident expert” bot:
- **Listens** in a Slack channel (Socket Mode)
- When mentioned, it **answers questions using RAG**:
  - **Retrieve** relevant chunks from a local vector database (**Chroma**)
  - **Generate** the final answer using the NVIDIA Chat API

---

## How the bot works (big picture)

When you type in Slack:
> `@SmartestMember when is our next social?`

The flow is:
1) **Slack → WebSocket (Socket Mode)** sends an `app_mention` event to your running Python process
2) `slack_bot.py` extracts the “question text” (removes `<@BOTID>`)
3) `rag.py` runs the RAG pipeline:
   - Embed question with NVIDIA embeddings
   - Query Chroma for top related chunks
   - Call NVIDIA chat with the retrieved chunks as context
4) Bot replies in a **thread**

---

## Files (what each one does)

### `slack_bot.py`
The Slack “ears and mouth.”
- Connects to Slack using **Socket Mode** (WebSocket)
- Handles `app_mention` events
- Calls `answer_question()` in `rag.py`
- Replies back to Slack (in a thread)

### `rag.py`
The “brain.”
- If no docs are loaded yet, tells you to run ingestion
- Otherwise:
  - embeds the question (NVIDIA embeddings)
  - retrieves similar chunks (Chroma)
  - generates an answer (NVIDIA chat), using only those chunks

### `ingest_chroma.py`
Loads your documents into the local vector DB.
- Walks a folder (PDF / TXT / MD)
- Extracts text (PDFs via `pypdf`)
- Splits text into chunks
- Embeds chunks (NVIDIA embeddings)
- Stores `{chunk text + metadata + embedding}` in Chroma on disk

### `chroma_store.py`
Small wrapper around Chroma to keep code simple.
- `upsert_texts(...)` stores chunks and their embeddings
- `query(...)` retrieves top matches for a query embedding

### `nvidia_utils.py`
NVIDIA API client.
- `embed_texts([...])` → list of embeddings (4096 floats each)
- `chat(messages)` → generated answer text

### `env_utils.py`
Loads `.env` (and provides a `require_env` helper).
- Keeps secrets out of code

### `test_nvidia.py`
Standalone NVIDIA smoke test (chat + embeddings).

### `requirements.txt`
Pins Python dependencies.

---

## Setup (one-time)

### 1) Install dependencies

```bash
python3 -m pip install -r requirements.txt
```

### 2) Create `.env` (secrets)

Add at least:
- `NVIDIA_API_KEY=...`
- `SLACK_BOT_TOKEN=xoxb-...`
- `SLACK_APP_TOKEN=xapp-...`

Optional (defaults shown):
- `CHROMA_PERSIST_DIR=chroma_db`
- `CHROMA_COLLECTION=club_docs`

---

## Ingest your docs (build the knowledge base)

Your docs folder (example):
- `/Users/vsahu/Downloads/Documents for SlackBot`

Run:

```bash
python3 ingest_chroma.py --docs_dir "/Users/vsahu/Downloads/Documents for SlackBot"
```

This creates a local folder `chroma_db/` containing your vector DB.

---

## Run the Slack bot

```bash
python3 slack_bot.py
```

Then in Slack, mention the bot:
> `@SmartestMember when is our next social?`

---

## Debugging tips

- If the bot says “I don't have any documents loaded yet”, ingestion didn’t run or wrote to a different persist dir.
- If Slack connection fails with SSL errors, `slack_bot.py` sets `SSL_CERT_FILE` to `certifi` to fix common macOS Python certificate issues.


