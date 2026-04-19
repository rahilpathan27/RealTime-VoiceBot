# 🎙️ Realtime Multilingual Voicebot

A real-time, browser-based voice assistant that understands and responds in **English and Indic languages** (Hindi, Bengali, Gujarati, Marathi, Punjabi). Speak into your browser — the bot transcribes your speech, generates an intelligent response, and speaks back to you — all with low latency via a streaming WebSocket pipeline.

---

## ✨ Features

- **Real-time speech-to-speech** — Record audio in the browser, get a spoken response back
- **Automatic language detection** — Switches seamlessly between English and Indic languages mid-sentence
- **Whisper ASR** — `openai/whisper-large-v3` for accurate multilingual transcription
- **Groq LLM** — Fast inference via Groq's API (default: `gemma2-9b-it`)
- **Dual TTS engines**
  - 🇬🇧 English: [ChatterboxTTS](https://github.com/resemble-ai/chatterbox)
  - 🇮🇳 Indic: [ai4bharat/indic-parler-tts](https://huggingface.co/ai4bharat/indic-parler-tts)
- **Parallel processing** — ASR, LLM, and TTS run in separate processes for non-blocking performance
- **WebSocket streaming** — Audio chunks sent and received without page reloads

---

## 🏗️ Architecture

```
Browser (index.html)
    │  WebM audio chunks (WebSocket)
    ▼
FastAPI Server (main.py)
    │
    ├─► ASR Process (Whisper large-v3)
    │       │ transcript text
    │       ▼
    │   Language Router (FastText lid.176.bin)
    │       │
    │   ┌───┴────────────┐
    │   ▼                ▼
    │ English         Hindi/Indic
    │ Process         Process
    │   │                │
    │   ├─ Groq LLM ─────┤
    │   │                │
    │   ├─ ChatterboxTTS  ├─ Indic-Parler-TTS
    │   └───────┬─────────┘
    │           │ WAV audio bytes
    ▼           ▼
Browser ◄── WebSocket response (text + audio hex)
```

**Processing pipeline per request:**
1. Browser records audio → sends WebM blob over WebSocket
2. Server decodes WebM → resamples to 16 kHz mono WAV
3. Whisper transcribes the audio to text
4. FastText detects language per sentence chunk
5. Each chunk is routed to an English or Hindi/Indic worker process
6. Worker calls Groq API for LLM response
7. Worker synthesizes speech (ChatterboxTTS or Indic-Parler-TTS)
8. WAV bytes are hex-encoded and sent back over WebSocket
9. Browser decodes and plays the audio, queuing responses sequentially

---

## 🛠️ Prerequisites

| Requirement | Version |
|-------------|---------|
| Python | 3.10+ |
| pip | Latest |
| ffmpeg | Any recent (for pydub) |

**API keys required:**
- [Groq API key](https://console.groq.com/keys) — for LLM inference
- [HuggingFace token](https://huggingface.co/settings/tokens) — for gated model access (Whisper, Indic-Parler-TTS)

---

## 🚀 Getting Started

### 1. Clone the repository

```bash
git clone https://github.com/your-username/realtime-voicebot.git
cd realtime-voicebot
```

### 2. Create a virtual environment

```bash
python -m venv venv
source venv/bin/activate        # macOS / Linux
# venv\Scripts\activate         # Windows
```

### 3. Install dependencies

```bash
pip install -r requirements.txt
```

Install the TTS packages separately (they have non-standard sources):

```bash
# English TTS — ChatterboxTTS
pip install chatterbox-tts

# Hindi/Indic TTS — Parler TTS
pip install git+https://github.com/huggingface/parler-tts.git
```

Install ffmpeg if not already present:

```bash
# Ubuntu / Debian
sudo apt install ffmpeg

# macOS (Homebrew)
brew install ffmpeg

# Windows — download from https://ffmpeg.org/download.html
```

### 4. Download the FastText language model

```bash
wget https://dl.fbaipublicfiles.com/fasttext/supervised-models/lid.176.bin
# Place lid.176.bin in the project root (or update FASTTEXT_MODEL_PATH in .env)
```

### 5. Configure environment variables

```bash
cp .env.example .env
```

Open `.env` and fill in your keys:

```env
GROQ_API_KEY=your_groq_api_key_here
HUGGINGFACE_TOKEN=your_huggingface_token_here
FASTTEXT_MODEL_PATH=lid.176.bin
```

### 6. Run the server

```bash
python main.py
```

The server starts on `http://localhost:8000`.

### 7. Open the UI

Open `index.html` in your browser (double-click or serve it locally):

```bash
# Optional: serve via Python's built-in HTTP server
python -m http.server 3000
# Then visit http://localhost:3000
```

> **Note:** The frontend connects to `ws://localhost:8000/ws/audio`. If you deploy the backend to a remote server, update the WebSocket URL in `index.html` accordingly.

---

## 🎤 Usage

1. Click **"🎤 Start Speaking"**
2. Speak in English or any supported Indic language
3. Click **"⏹ Stop"** when done
4. Watch the transcript appear and wait for the bot's spoken response

The chat box shows both your transcribed speech and the bot's text reply. Audio responses are queued and played sequentially.

---

## ⚙️ Configuration

All configuration is via environment variables (`.env`):

| Variable | Default | Description |
|----------|---------|-------------|
| `GROQ_API_KEY` | *(required)* | Your Groq API key |
| `HUGGINGFACE_TOKEN` | *(required)* | HuggingFace access token |
| `LLM_URL` | `https://api.groq.com/openai/v1/chat/completions` | Groq-compatible chat endpoint |
| `GROQ_MODEL` | `gemma2-9b-it` | LLM model name |
| `FASTTEXT_MODEL_PATH` | `lid.176.bin` | Path to FastText language ID model |

---

## 🌐 Supported Languages

Language detection uses FastText (`lid.176.bin`). The following Indic scripts route to the Hindi/Indic TTS pipeline:

| Language | Code |
|----------|------|
| Hindi | `hi` |
| Bengali | `bn` |
| Gujarati | `gu` |
| Marathi | `mr` |
| Punjabi | `pa` |

All other detected languages fall back to English processing.

---

## 📁 Project Structure

```
realtime-voicebot/
├── main.py              # FastAPI server — WebSocket, ASR, routing, TTS orchestration
├── index.html           # Browser UI — recording, WebSocket client, audio playback
├── requirements.txt     # Python dependencies
├── .env.example         # Environment variable template
├── .gitignore
└── README.md
```

---

## 🔒 Security Notes

- **Never commit your `.env` file.** It is listed in `.gitignore`.
- The `.env.example` file is safe to commit — it contains no real credentials.
- CORS is currently set to `allow_origins=["*"]`. Restrict this in production.

---

## 📝 License

MIT License. See [LICENSE](LICENSE) for details.
