import os
import io
import json
import asyncio
import uuid
import numpy as np
import requests
import soundfile as sf
import multiprocessing as mp
from fastapi import FastAPI, WebSocket
from fastapi.middleware.cors import CORSMiddleware
from fastapi.websockets import WebSocketDisconnect
from transformers import AutoTokenizer, WhisperProcessor, WhisperForConditionalGeneration
import torch
import torchaudio
from pydub import AudioSegment
import fasttext
import nltk
from nltk.tokenize import sent_tokenize
from dotenv import load_dotenv

load_dotenv()

nltk.download('punkt')
os.environ["TOKENIZERS_PARALLELISM"] = "false"

app = FastAPI()
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

SAMPLE_RATE = 16000

GROQ_API_KEY = os.getenv("GROQ_API_KEY")
LLM_URL = os.getenv("LLM_URL", "https://api.groq.com/openai/v1/chat/completions")
HUGGINGFACE_TOKEN = os.getenv("HUGGINGFACE_TOKEN")
GROQ_MODEL = os.getenv("GROQ_MODEL", "gemma2-9b-it")
FASTTEXT_MODEL_PATH = os.getenv("FASTTEXT_MODEL_PATH", "lid.176.bin")

if not GROQ_API_KEY:
    raise EnvironmentError("GROQ_API_KEY is not set. Please configure your .env file.")
if not HUGGINGFACE_TOKEN:
    raise EnvironmentError("HUGGINGFACE_TOKEN is not set. Please configure your .env file.")

fasttext_model = fasttext.load_model(FASTTEXT_MODEL_PATH)


def detect_fasttext(text):
    lang_code = fasttext_model.predict(text)[0][0].replace("__label__", "")
    return "hi" if lang_code in ["hi", "bn", "gu", "mr", "pa"] else "en"


def split_by_language_chunks(text, chunk_size=5):
    sentences = sent_tokenize(text)
    sentence_chunks = [(sentence, detect_fasttext(sentence)) for sentence in sentences]

    if len(sentence_chunks) == 1:
        words = text.strip().split()
        for i in range(0, len(words), chunk_size):
            chunk_text = " ".join(words[i:i + chunk_size])
            sentence_chunks.append((chunk_text, detect_fasttext(chunk_text)))

    merged = []
    buffer = []
    prev_lang = None

    for chunk_text, lang in sentence_chunks:
        if lang == prev_lang or prev_lang is None:
            buffer.append(chunk_text)
            prev_lang = lang
        else:
            merged.append((" ".join(buffer), prev_lang))
            buffer = [chunk_text]
            prev_lang = lang

    if buffer:
        merged.append((" ".join(buffer), prev_lang))

    return merged


def asr_worker(asr_queue, split_queue):
    asr_model = WhisperForConditionalGeneration.from_pretrained("openai/whisper-large-v3").to("cpu")
    asr_processor = WhisperProcessor.from_pretrained("openai/whisper-large-v3")
    asr_model.eval()

    while True:
        segment_id, audio_np = asr_queue.get()
        try:
            inputs = asr_processor(audio_np, sampling_rate=SAMPLE_RATE, return_tensors="pt")
            with torch.no_grad():
                result = asr_model.generate(**inputs)
            text_output = asr_processor.batch_decode(result, skip_special_tokens=True)[0]
            split_queue.put((segment_id, text_output))
        except Exception as e:
            print(f"[ASR ERROR] {e}")


websocket_registry = {}


def process_segment(in_q, out_q, lang):
    from chatterbox.tts import ChatterboxTTS
    from parler_tts import ParlerTTSForConditionalGeneration

    if lang == "en":
        tts_en = ChatterboxTTS.from_pretrained(device="cpu")
    else:
        tts_hi = ParlerTTSForConditionalGeneration.from_pretrained(
            "ai4bharat/indic-parler-tts",
            use_auth_token=HUGGINGFACE_TOKEN
        ).to("cpu")
        tokenizer_hi = AutoTokenizer.from_pretrained(
            "ai4bharat/indic-parler-tts",
            use_auth_token=HUGGINGFACE_TOKEN
        )
        desc_tokenizer = AutoTokenizer.from_pretrained(
            tts_hi.config.text_encoder._name_or_path,
            use_auth_token=HUGGINGFACE_TOKEN
        )
        desc_inputs = desc_tokenizer(
            "A female speaker delivers expressive speech with a moderate speed and pitch. The voice is clear and close up.",
            return_tensors="pt"
        ).to("cpu")

    while True:
        item = in_q.get()
        if item is None:
            break

        segment_id, text = item
        print(f"[PROCESS] LLM + TTS for segment {segment_id} in {lang.upper()} -> {text}")

        try:
            response = requests.post(
                LLM_URL,
                headers={"Authorization": f"Bearer {GROQ_API_KEY}"},
                json={
                    "model": GROQ_MODEL,
                    "messages": [
                        {"role": "system", "content": "You are a helpful assistant."},
                        {"role": "user", "content": text}
                    ],
                },
            )

            if response.status_code != 200:
                print(f"[LLM ERROR] Non-200: {response.status_code}, {response.text}")
                continue

            data = response.json()
            bot_text = data.get("choices", [{}])[0].get("message", {}).get("content", "")

            if not bot_text.strip():
                print(f"[LLM ERROR] Empty response for segment {segment_id}")
                continue

        except Exception as e:
            print(f"[LLM EXCEPTION] {e}")
            continue

        try:
            if lang == "en":
                waveform = tts_en.generate(text=bot_text[:400])
                buffer = io.BytesIO()
                sf.write(buffer, waveform.squeeze().numpy(), samplerate=tts_en.sr, format="WAV")
            else:
                prompt_inputs = tokenizer_hi(bot_text, return_tensors="pt").to("cpu")
                generation = tts_hi.generate(
                    input_ids=desc_inputs.input_ids,
                    attention_mask=desc_inputs.attention_mask,
                    prompt_input_ids=prompt_inputs.input_ids,
                    prompt_attention_mask=prompt_inputs.attention_mask
                )
                audio_arr = generation.cpu().numpy().squeeze()
                buffer = io.BytesIO()
                sf.write(buffer, audio_arr, samplerate=tts_hi.config.sampling_rate, format="WAV")

            audio_response = buffer.getvalue()
            out_q.put((segment_id, bot_text, audio_response))
        except Exception as e:
            print(f"[TTS ERROR] {e}")
            continue


@app.on_event("startup")
async def startup_event():
    mp.set_start_method("spawn", force=True)
    app.state.asr_queue = mp.Queue()
    app.state.split_queue = mp.Queue()
    app.state.english_queue = mp.Queue()
    app.state.hindi_queue = mp.Queue()
    app.state.result_queue = mp.Queue()

    mp.Process(target=asr_worker, args=(app.state.asr_queue, app.state.split_queue), daemon=True).start()
    mp.Process(target=process_segment, args=(app.state.english_queue, app.state.result_queue, "en"), daemon=True).start()
    mp.Process(target=process_segment, args=(app.state.hindi_queue, app.state.result_queue, "hi"), daemon=True).start()

    asyncio.create_task(router_task())
    asyncio.create_task(send_results_task())


@app.websocket("/ws/audio")
async def websocket_endpoint(websocket: WebSocket):
    await websocket.accept()
    print("[SERVER] ✅ WebSocket connection established")

    try:
        while True:
            chunk = await websocket.receive_bytes()
            print(f"[SERVER] 🔄 Received {len(chunk)} bytes")

            try:
                audio = AudioSegment.from_file(io.BytesIO(chunk), format="webm")
                audio = audio.set_channels(1).set_frame_rate(SAMPLE_RATE)
                buffer_wav = io.BytesIO()
                audio.export(buffer_wav, format="wav")
                buffer_wav.seek(0)

                audio_np, sr = sf.read(buffer_wav, dtype='float32')
                if audio_np.ndim > 1:
                    audio_np = np.mean(audio_np, axis=1)

                if sr != SAMPLE_RATE:
                    audio_np = torch.tensor(audio_np)
                    audio_np = torchaudio.functional.resample(audio_np, sr, SAMPLE_RATE)
                    audio_np = audio_np.numpy()

                if audio_np.ndim > 1:
                    audio_np = audio_np.flatten()

                segment_id = str(uuid.uuid4())
                websocket_registry[segment_id] = websocket
                app.state.asr_queue.put((segment_id, audio_np))
                print(f"[SERVER] 🎧 Queued segment {segment_id} for ASR")

            except Exception as e:
                print(f"[ERROR] ❌ Failed to preprocess audio chunk: {e}")
                continue

    except WebSocketDisconnect:
        print("[SERVER] 🔌 Client disconnected")


async def router_task():
    while True:
        segment_id, text_output = await asyncio.to_thread(app.state.split_queue.get)
        print(f"[ASR] {segment_id}: {text_output}")
        segments = split_by_language_chunks(text_output)
        for seg_text, lang in segments:
            sub_id = f"{segment_id}-{uuid.uuid4().hex[:4]}"
            websocket_registry[sub_id] = websocket_registry.get(segment_id)
            await websocket_registry[sub_id].send_text(json.dumps({"status": "transcribed", "transcript": seg_text}))
            if lang == "hi":
                app.state.hindi_queue.put((sub_id, seg_text))
            else:
                app.state.english_queue.put((sub_id, seg_text))


async def send_results_task():
    while True:
        segment_id, bot_text, audio_bytes = await asyncio.to_thread(app.state.result_queue.get)
        websocket = websocket_registry.get(segment_id)
        if websocket:
            await websocket.send_text(json.dumps({
                "id": segment_id,
                "status": "response",
                "text": bot_text,
                "audio": audio_bytes.hex()
            }))
            del websocket_registry[segment_id]


if __name__ == "__main__":
    import uvicorn
    uvicorn.run("main:app", host="0.0.0.0", port=8000, reload=False)
