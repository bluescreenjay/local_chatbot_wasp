import os
import io
import base64
import tempfile
import traceback
import asyncio
from concurrent.futures import ThreadPoolExecutor
from typing import Optional

from fastapi import FastAPI, UploadFile, File, Form, Body
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse, FileResponse
from fastapi.staticfiles import StaticFiles

# Audio handling
from pydub import AudioSegment

# Environment
LLM_BACKEND = os.environ.get("LLM_BACKEND", "echo")
LLM_MODEL_PATH = os.environ.get("LLM_MODEL_PATH", "")
TTS_BACKEND = os.environ.get("TTS_BACKEND", "pyttsx3")
WHISPER_MODEL = os.environ.get("WHISPER_MODEL", "base")

app = FastAPI()
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Serve the single-file frontend safely:
# Mount static files under /static and provide a GET / route for index.html so
# POST routes (like /start and /message) are not blocked by StaticFiles.
try:
    app.mount("/static", StaticFiles(directory=".", html=True), name="static")
except Exception:
    pass


@app.get("/")
async def root():
    index_path = os.path.join(os.path.dirname(__file__), "index.html")
    if os.path.exists(index_path):
        return FileResponse(index_path, media_type="text/html")
    return JSONResponse({"error": "index.html not found"}, status_code=404)

# -----------------------------
# STT abstraction
# -----------------------------
class STTBackend:
    def transcribe_audio(self, audio_bytes: bytes) -> str:
        """Transcribe WAV bytes -> text. Default: placeholder."""
        # Try whisper (if installed)
        try:
            import whisper  # type: ignore
            model = whisper.load_model(WHISPER_MODEL)  # type: ignore
            # whisper expects a file path or numpy array; write to temp file
            with tempfile.NamedTemporaryFile(suffix=".wav", delete=False) as f:
                f.write(audio_bytes)
                tmp_path = f.name
            result = model.transcribe(tmp_path)
            text = result.get("text", "")
            return text.strip()
        except Exception:
            # Fallback placeholder
            return "[stt_unavailable]"

# -----------------------------
# LLM abstraction
# -----------------------------
class LLMBackendBase:
    def generate(self, prompt: str, conversation_history: Optional[list] = None, system_instructions: Optional[str] = None) -> str:
        raise NotImplementedError()

class EchoLLM(LLMBackendBase):
    """Simple rule-based conversational assistant (fully local, no model needed)."""
    
    def generate(self, prompt: str, conversation_history: Optional[list] = None, system_instructions: Optional[str] = None) -> str:
        # Simple local behaviour with conversational awareness
        if not prompt or prompt == "[stt_unavailable]":
            return "I didn't quite catch that. Could you please repeat?"
        
        # Check if this is the initial greeting
        if not conversation_history or len(conversation_history) == 0:
            # Use system instructions if provided
            if system_instructions and "friendly" in system_instructions.lower():
                return "Hey there! I'm your friendly local voice assistant. What can I do for you today?"
            return "Hello! I'm your local voice assistant. How can I help you today?"
        
        # Simple conversational responses
        prompt_lower = prompt.lower()
        
        if any(word in prompt_lower for word in ["hello", "hi", "hey", "greetings"]):
            return "Hello! It's nice to talk with you. What can I help you with?"
        
        if any(word in prompt_lower for word in ["how are you", "how's it going", "what's up"]):
            return "I'm doing great, thank you for asking! I'm here to assist you. What would you like to know?"
        
        if any(word in prompt_lower for word in ["thank", "thanks"]):
            return "You're welcome! Is there anything else I can help you with?"
        
        if any(word in prompt_lower for word in ["bye", "goodbye", "see you"]):
            return "Goodbye! It was nice talking with you. Have a great day!"
        
        # Default response
        return f"I heard you say: '{prompt[:150]}'. I'm currently using a simple echo mode. To enable a real AI conversation, set LLM_BACKEND=transformers in your environment."

class TransformersLLM(LLMBackendBase):
    def __init__(self, model_path: Optional[str] = None):
        from transformers import AutoTokenizer, AutoModelForCausalLM
        import torch
        
        # Determine if we can use GPU
        device = 0 if torch.cuda.is_available() else -1
        
        if model_path:
            model_name = model_path
        else:
            # Use TinyLlama Chat model by default
            model_name = "TinyLlama/TinyLlama-1.1B-Chat-v1.0"
        
        print(f"Loading {model_name}...")
        
        self.tokenizer = AutoTokenizer.from_pretrained(model_name)
        self.model = AutoModelForCausalLM.from_pretrained(
            model_name,
            torch_dtype=torch.float16 if torch.cuda.is_available() else torch.float32,
            device_map="auto" if torch.cuda.is_available() else None
        )
        
        # Store device for later use
        self.device = 'cuda' if torch.cuda.is_available() else 'cpu'
        if not torch.cuda.is_available():
            self.model = self.model.to(self.device)  # type: ignore
        
        print(f"✅ {model_name} loaded successfully on {self.device}!")

    def generate(self, prompt: str, conversation_history: Optional[list] = None, system_instructions: Optional[str] = None) -> str:
        # Build messages in ChatML format for TinyLlama
        messages = []
        
        # Add system message if provided
        if system_instructions:
            messages.append({"role": "system", "content": system_instructions})
        
        # If this is the initial greeting (empty prompt)
        if not prompt and (not conversation_history or len(conversation_history) == 0):
            messages.append({"role": "user", "content": "Please greet me and ask how you can help."})
        else:
            # Add conversation history
            if conversation_history:
                for turn in conversation_history[-3:]:  # Keep last 3 turns
                    messages.append({"role": "user", "content": turn['user']})
                    messages.append({"role": "assistant", "content": turn['assistant']})
            
            # Add current user message
            if prompt:
                messages.append({"role": "user", "content": prompt})
        
        try:
            # Apply chat template - this formats the messages correctly for TinyLlama
            formatted_prompt = self.tokenizer.apply_chat_template(
                messages,
                tokenize=False,
                add_generation_prompt=True
            )
            
            # Tokenize
            inputs = self.tokenizer(formatted_prompt, return_tensors="pt").to(self.device)
            
            # Generate response
            outputs = self.model.generate(
                **inputs,
                max_new_tokens=150,
                temperature=0.7,
                top_p=0.9,
                do_sample=True,
                pad_token_id=self.tokenizer.eos_token_id
            )
            
            # Decode only the new tokens (not the prompt)
            response = self.tokenizer.decode(
                outputs[0][inputs['input_ids'].shape[1]:], 
                skip_special_tokens=True
            )
            
            return response.strip() if response.strip() else "I'm here to help. What would you like to know?"
            
        except Exception as e:
            print(f"LLM Error: {e}")
            traceback.print_exc()
            return "I encountered an error processing your request. Please try again."


def load_llm_backend(name: str, model_path: str) -> LLMBackendBase:
    name = (name or "").lower()
    if name == "transformers":
        try:
            return TransformersLLM(model_path or None)
        except Exception:
            traceback.print_exc()
            return EchoLLM()
    # Add more backends (llamacpp, gpt4all) here
    return EchoLLM()

# -----------------------------
# TTS abstraction
# -----------------------------
class TTSBackendBase:
    def synthesize_speech(self, text: str) -> bytes:
        raise NotImplementedError()

class Pyttsx3TTS(TTSBackendBase):
    def __init__(self):
        try:
            import pyttsx3
            self.pyttsx3 = pyttsx3
        except Exception:
            self.pyttsx3 = None

    def synthesize_speech(self, text: str) -> bytes:
        if not self.pyttsx3:
            print(f"TTS (no pyttsx3): {text[:50]}...")
            return generate_silence_wav(duration_ms=1000)
        
        # Create temp file path
        with tempfile.NamedTemporaryFile(suffix=".wav", delete=False) as f:
            tmp_path = f.name
        
        try:
            # Run pyttsx3 in a subprocess to avoid blocking the main event loop
            import subprocess
            import sys
            code = f'''
import pyttsx3
engine = pyttsx3.init()
engine.save_to_file({repr(text)}, {repr(tmp_path)})
engine.runAndWait()
'''
            # Use the same Python interpreter as the running process
            subprocess.run([
                sys.executable, "-c", code
            ], timeout=10, check=True, capture_output=True)
            
            # Read the generated file
            with open(tmp_path, "rb") as fh:
                audio_data = fh.read()
            
            # Clean up temp file
            try:
                os.unlink(tmp_path)
            except Exception:
                pass
            
            # Convert to proper WAV format
            try:
                audio = AudioSegment.from_file(io.BytesIO(audio_data))
                out = io.BytesIO()
                audio.export(out, format="wav")
                return out.getvalue()
            except Exception:
                return audio_data if audio_data else generate_silence_wav()
                
        except Exception as e:
            print(f"TTS Error: {e}")
            traceback.print_exc()
            try:
                os.unlink(tmp_path)
            except Exception:
                pass
            return generate_silence_wav()
            traceback.print_exc()
            return generate_silence_wav()


class GTTSTS(TTSBackendBase):
    """Google Text-to-Speech - async-friendly and high quality."""
    
    def __init__(self):
        try:
            from gtts import gTTS
            self.gTTS = gTTS
            self.available = True
        except Exception:
            self.gTTS = None
            self.available = False
    
    def synthesize_speech(self, text: str) -> bytes:
        if not self.available or not self.gTTS:
            print(f"gTTS not available, using silence: {text[:50]}...")
            return generate_silence_wav()
        
        try:
            print(f"gTTS: Starting synthesis for: {text[:50]}...")
            # Create gTTS object
            tts = self.gTTS(text=text, lang='en', slow=False)
            print("gTTS: Created TTS object")
            
            # Save to temp file
            with tempfile.NamedTemporaryFile(suffix=".mp3", delete=False) as f:
                tmp_path = f.name
            
            print(f"gTTS: Saving to {tmp_path}")
            tts.save(tmp_path)
            print("gTTS: Saved MP3")
            
            # Convert MP3 to WAV using pydub
            try:
                print("gTTS: Converting MP3 to WAV...")
                audio = AudioSegment.from_mp3(tmp_path)
                out = io.BytesIO()
                audio.export(out, format="wav")
                wav_bytes = out.getvalue()
                
                # Clean up
                try:
                    os.unlink(tmp_path)
                except Exception:
                    pass
                
                print(f"gTTS: Generated {len(wav_bytes)} bytes")
                return wav_bytes
            except Exception as e:
                print(f"Error converting MP3 to WAV: {e}")
                traceback.print_exc()
                try:
                    os.unlink(tmp_path)
                except Exception:
                    pass
                return generate_silence_wav()
                
        except Exception as e:
            print(f"gTTS error: {e}")
            traceback.print_exc()
            return generate_silence_wav()


def generate_silence_wav(duration_ms: int = 500) -> bytes:
    seg = AudioSegment.silent(duration=duration_ms)
    buf = io.BytesIO()
    seg.export(buf, format="wav")
    return buf.getvalue()


def load_tts_backend(name: str) -> TTSBackendBase:
    name = (name or "").lower()
    if name == "pyttsx3":
        return Pyttsx3TTS()
    elif name == "gtts":
        return GTTSTS()
    # Default to gTTS (works best with async)
    return GTTSTS()

# -----------------------------
# Helpers
# -----------------------------

def convert_to_wav_bytes(input_bytes: bytes, input_format: Optional[str] = None) -> bytes:
    """Convert uploaded audio (webm/wav/ogg) bytes to WAV bytes using pydub.
    input_format: if provided, passed to AudioSegment.from_file
    """
    try:
        buf = io.BytesIO(input_bytes)
        if not input_format:
            # try to detect by magic bytes: simple heuristics
            hdr = input_bytes[:12]
            if b"RIFF" in hdr:
                input_format = "wav"
            elif b"WEBM" in hdr or b"webm" in hdr:
                input_format = "webm"
            elif b"OggS" in hdr:
                input_format = "ogg"
            else:
                input_format = "webm"
        audio = AudioSegment.from_file(buf, format=input_format)
        out = io.BytesIO()
        audio.export(out, format="wav")
        return out.getvalue()
    except Exception:
        traceback.print_exc()
        # If conversion fails, return a short silence wav
        return generate_silence_wav()

# -----------------------------
# Initialize backends
# -----------------------------
stt = STTBackend()
llm = load_llm_backend(LLM_BACKEND, LLM_MODEL_PATH)
tts = load_tts_backend(TTS_BACKEND)

# Thread pool for blocking operations
executor = ThreadPoolExecutor(max_workers=4)

# Conversation history storage (in production, use session management)
# For simplicity, we'll use a simple dict with session IDs
# Format: { session_id: { 'history': [...], 'system_instructions': '...' } }
conversations = {}

# Helper function to run TTS in thread pool
async def run_tts_async(text: str) -> bytes:
    """Run TTS synchronously - pyttsx3 doesn't work well in thread pools."""
    # Just call it directly - it's fast enough
    return tts.synthesize_speech(text)

# -----------------------------
# API Endpoints
# -----------------------------

@app.post("/start")
async def start(request: dict = Body(...)):
    """Return a greeting audio when the conversation starts."""
    try:
        print("DEBUG: /start endpoint called")
        
        # Get system instructions from request
        system_instructions = request.get('system_instructions', 'You are a helpful voice assistant.')
        print(f"DEBUG: System instructions: {system_instructions[:100]}")
        
        # Generate initial greeting using LLM with system instructions
        greeting = llm.generate("", conversation_history=[], system_instructions=system_instructions)
        print(f"DEBUG: LLM greeting: {greeting[:50]}")
        
        # Generate TTS audio
        print("DEBUG: Starting TTS...")
        audio_bytes = await run_tts_async(greeting)
        print(f"DEBUG: TTS completed, size: {len(audio_bytes)}")
        
        audio_base64 = base64.b64encode(audio_bytes).decode('utf-8')
        
        # Create a new conversation session with system instructions
        session_id = base64.b64encode(os.urandom(16)).decode('utf-8')
        conversations[session_id] = {
            'history': [],
            'system_instructions': system_instructions
        }
        
        print("DEBUG: Returning response")
        return JSONResponse({
            "text": greeting,
            "audio_base64": audio_base64,
            "session_id": session_id
        })
    except Exception as e:
        print(f"DEBUG: Error in /start: {e}")
        traceback.print_exc()
        return JSONResponse({"error": str(e)}, status_code=500)

@app.post("/message")
async def message(file: UploadFile = File(...), session_id: str = Form(None)):
    """Process user audio, transcribe it, generate response, and return TTS audio."""
    try:
        # 1. Read uploaded audio
        contents = await file.read()
        
        # 2. Convert to WAV
        input_format = None
        filename = file.filename or ""
        if filename.endswith(".webm"):
            input_format = "webm"
        elif filename.endswith(".wav"):
            input_format = "wav"
        elif filename.endswith(".ogg"):
            input_format = "ogg"
        wav_bytes = convert_to_wav_bytes(contents, input_format)
        
        # 3. Transcribe
        user_text = stt.transcribe_audio(wav_bytes)
        
        # 4. Get conversation session data
        session_data = conversations.get(session_id, {}) if session_id else {}
        conversation_history = session_data.get('history', [])
        system_instructions = session_data.get('system_instructions', 'You are a helpful assistant.')
        
        # 5. Generate LLM response with system instructions
        assistant_text = llm.generate(
            user_text, 
            conversation_history=conversation_history,
            system_instructions=system_instructions
        )
        
        # 6. Update conversation history
        if session_id:
            if session_id not in conversations:
                conversations[session_id] = {'history': [], 'system_instructions': system_instructions}
            conversations[session_id]['history'].append({
                "user": user_text,
                "assistant": assistant_text
            })
            # Keep only last 10 turns to avoid memory issues
            if len(conversations[session_id]['history']) > 10:
                conversations[session_id]['history'] = conversations[session_id]['history'][-10:]
        
        # 7. Synthesize speech
        audio_bytes = await run_tts_async(assistant_text)
        audio_base64 = base64.b64encode(audio_bytes).decode('utf-8')
        
        return JSONResponse({
            "user_text": user_text,
            "assistant_text": assistant_text,
            "audio_base64": audio_base64
        })
    except Exception as e:
        traceback.print_exc()
        return JSONResponse({"error": str(e)}, status_code=500)

@app.post("/transcribe")
async def transcribe(file: UploadFile = File(...)):
    """Transcribe audio to text (for testing/debugging)."""
    try:
        contents = await file.read()
        # Convert to WAV bytes
        input_format = None
        filename = file.filename or ""
        if filename.endswith(".webm"):
            input_format = "webm"
        elif filename.endswith(".wav"):
            input_format = "wav"
        elif filename.endswith(".ogg"):
            input_format = "ogg"
        wav_bytes = convert_to_wav_bytes(contents, input_format)
        
        stt_error = None
        try:
            transcribed_text = stt.transcribe_audio(wav_bytes)
        except Exception as e:
            # Capture STT failure and return it in response for debugging
            stt_error = str(e)
            traceback.print_exc()
            transcribed_text = "[stt_unavailable]"

        resp = {"text": transcribed_text}
        if stt_error:
            resp["error"] = stt_error
        return JSONResponse(resp)
    except Exception as e:
        traceback.print_exc()
        return JSONResponse({"error": str(e)}, status_code=500)

# Simple health endpoint
@app.get("/health")
async def health():
    return {"status": "ok"}
