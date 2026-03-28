# 🎙️ Discord Voice Transcription Bot

A Discord bot that automatically detects and transcribes voice messages using a dual-backend system — Groq Whisper for fast multi-language support and a fine-tuned HuggingFace model for accurate Uzbek transcription.

---

## Features

- ✅ Auto-detects Discord native voice messages
- ✅ Supports MP3, WAV, OGG, M4A, WEBM, FLAC uploads
- ✅ English and 90+ languages via Groq Whisper large-v3
- ✅ Accurate Uzbek transcription via `jamshidahmadov/whisper-uz`
- ✅ Mixed language (Uzbek + English code-switching) support
- ✅ Forwarded voice messages are also transcribed
- ✅ Slash commands: `/language`, `/transcribe`, `/ping`

---

## Quick Start

### 1. Clone the repo

```bash
git clone https://github.com/your-org/discord-transcription-bot
cd discord-transcription-bot
```

### 2. Create virtual environment

```bash
python -m venv .venv

# Mac/Linux
source .venv/bin/activate

# Windows
.venv\Scripts\activate
```

### 3. Install dependencies

```bash
pip install -r requirements.txt
```

### 4. Configure environment

```bash
cp .env.example .env
# Edit .env and add your tokens
```

### 5. Run the bot

```bash
python discord_bot.py
```

---

## Environment Variables

| Variable | Default | Description |
|---|---|---|
| `DISCORD_TOKEN` | required | Bot token from Discord Developer Portal |
| `WHISPER_BACKEND` | `auto` | `auto` / `groq` / `huggingface` / `local` / `openai` |
| `GROQ_API_KEY` | required | Free API key from [console.groq.com](https://console.groq.com) |
| `HF_MODEL` | `jamshidahmadov/whisper-uz` | HuggingFace model for Uzbek |
| `DEFAULT_LANGUAGE` | `auto` | `auto` / `en` / `uz` / `ru` etc. |
| `MAX_AUDIO_BYTES` | `26214400` | Max audio file size (25 MB) |

---

## Discord Bot Setup

1. Go to https://discord.com/developers/applications
2. Create a **New Application** → navigate to **Bot**
3. Enable **Message Content Intent** and **Server Members Intent**
4. Click **Reset Token** and copy it to `.env`
5. Use **OAuth2 → URL Generator** with scopes: `bot` + `applications.commands`
6. Bot permissions: `Send Messages`, `Read Message History`, `View Channels`

**Bot invite link:**
```
https://discord.com/oauth2/authorize?client_id=YOUR_CLIENT_ID&permissions=274877991936&scope=bot+applications.commands
```

---

## How It Works

Every voice message goes through a two-step process:

```
Voice message received
        ↓
Groq API — auto language detection (1–2 sec)
        ↓
Uzbek / Turkic language?
   Yes → HuggingFace whisper-uz (accurate Uzbek)
   No  → Groq result returned directly (English, Russian, etc.)
```

For mixed language (Uzbek + English), both backends run in parallel and the HuggingFace result is used as the primary output.

---

## Slash Commands

| Command | Description | Permission |
|---|---|---|
| `/language <code>` | Set server transcription language | Admins only |
| `/transcribe <url>` | Manually transcribe an audio URL | Everyone |
| `/ping` | Check bot latency | Everyone |

**Supported language codes:** `auto`, `en`, `uz`, `ru`, `tr`, `fr`, `de`, `es`, `zh`, `ar`, `ja`, `ko`

---

## Project Structure

```
discord/
├── discord_bot.py      — main bot, event listeners, slash commands
├── transcriber.py      — STT backend abstraction (Groq + HuggingFace)
├── .env                — environment variables (secrets, not committed)
├── .env.example        — example environment variables
└── requirements.txt    — Python dependencies
```

---

## Known Limitations

- Uzbek transcription takes 10–30 seconds on CPU (no GPU)
- Whisper sometimes misidentifies Uzbek as Turkish, Azerbaijani, or Polish — the bot routes all Turkic-adjacent languages to the Uzbek model as a workaround
- Mixed language accuracy is not perfect — HuggingFace model handles it better than Groq

---
