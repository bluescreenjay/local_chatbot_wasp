# Voice Chatbot with Local AI

A real-time voice chatbot application featuring local speech-to-text (Whisper), conversational AI (TinyLlama), and text-to-speech capabilities. Talk to your AI assistant entirely through voice with customizable system instructions.

## Features

- 🎤 **Voice Input**: Click-to-record interface using your browser's microphone
- 🧠 **Local AI**: TinyLlama-1.1B-Chat running entirely on your machine
- 🔊 **Text-to-Speech**: Hear AI responses spoken back to you
- ⚙️ **Customizable**: Set system instructions to tune the AI's personality and behavior
- 🔒 **Privacy-First**: All processing happens locally - no data sent to external APIs

## Prerequisites

- **Python 3.8+** (tested on Python 3.9+)
- **macOS/Linux** (Windows support may require adjustments for TTS)
- **4GB+ RAM** recommended for running the TinyLlama model
- **Modern web browser** with microphone access (Chrome, Firefox, Safari, Edge)

## Installation

### 1. Clone the Repository

```bash
git clone <your-repo-url>
cd frontend_chatbot
```

### 2. Create a Virtual Environment

```bash
python3 -m venv .venv
source .venv/bin/activate  # On Windows: .venv\Scripts\activate
```

### 3. Install Dependencies

```bash
pip install -r requirements.txt
```

This will install:
- FastAPI and uvicorn (web server)
- openai-whisper (speech-to-text)
- transformers and torch (AI models)
- pyttsx3 (text-to-speech)
- pydub (audio processing)

**Note**: On first run, the application will automatically download:
- Whisper base model (~139MB)
- TinyLlama-1.1B-Chat model (~2.2GB)

### 4. Install System Dependencies

**macOS**:
```bash
brew install ffmpeg
```

**Linux (Ubuntu/Debian)**:
```bash
sudo apt-get update
sudo apt-get install ffmpeg espeak
```

**Linux (Fedora/RHEL)**:
```bash
sudo dnf install ffmpeg espeak
```

## Usage

### Starting the Server

#### With AI Model (TinyLlama)
```bash
source .venv/bin/activate
LLM_BACKEND=transformers python -m uvicorn server:app --host 127.0.0.1 --port 8000
```

#### Echo Mode (For Testing)
```bash
source .venv/bin/activate
LLM_BACKEND=echo python -m uvicorn server:app --host 127.0.0.1 --port 8000
```

### Accessing the Application

1. Open your web browser
2. Navigate to: `http://127.0.0.1:8000`
3. Allow microphone access when prompted
4. Click **"Start Conversation"** to begin
5. Click **"Hold to Record"** and speak your question
6. Release to send - the AI will transcribe, process, and respond with voice

## Configuration

### Environment Variables

- `LLM_BACKEND`: Choose AI backend
  - `transformers` - Use TinyLlama (default, requires model download)
  - `echo` - Simple echo backend for testing
  
- `WHISPER_MODEL`: Whisper model size
  - `tiny` - Fastest, least accurate (~39MB)
  - `base` - Balanced (default, ~139MB)
  - `small` - Better accuracy (~461MB)
  - `medium` - High accuracy (~1.5GB)
  - `large` - Best accuracy (~2.9GB)
  
- `TTS_BACKEND`: Text-to-speech engine
  - `pyttsx3` - Local TTS (default)
  - `silent` - No audio output

Example:
```bash
LLM_BACKEND=transformers WHISPER_MODEL=small python -m uvicorn server:app --host 127.0.0.1 --port 8000
```

### System Instructions

You can customize the AI's behavior using the **System Instructions** textarea in the web interface. This lets you:
- Set the AI's personality and tone
- Define its role (tutor, assistant, expert, etc.)
- Add domain-specific knowledge or constraints
- Control response length and style

Example instructions:
- *"You are a helpful coding assistant. Provide concise, technical answers."*
- *"You are a patient teacher explaining concepts to a 10-year-old."*
- *"You are a creative writing partner. Be imaginative and playful."*

## Project Structure

```
frontend_chatbot/
├── server.py           # FastAPI backend with STT/LLM/TTS
├── index.html          # Voice chat web interface
├── requirements.txt    # Python dependencies
├── instructions.txt    # Original project requirements
└── README.md          # This file
```

## Architecture

### Backend (`server.py`)

**Modular Design:**
- `STTBackend`: Speech-to-text abstraction (Whisper)
- `LLMBackendBase`: Language model abstraction
  - `EchoLLM`: Simple echo for testing
  - `TransformersLLM`: TinyLlama with proper chat templates
- `TTSBackendBase`: Text-to-speech abstraction
  - `Pyttsx3TTS`: Local TTS using pyttsx3

**API Endpoints:**
- `GET /` - Serves the web interface
- `POST /start` - Initialize conversation session with system instructions
- `POST /message` - Send audio, get AI response with audio
- `GET /health` - Health check endpoint

### Frontend (`index.html`)

- Single-page application with vanilla JavaScript
- MediaRecorder API for voice capture
- Base64 audio encoding for HTTP transfer
- Real-time loading indicators
- Conversation history display

## Troubleshooting

### "No module named 'whisper'"
```bash
# Make sure you installed openai-whisper, not whisper
pip uninstall whisper
pip install openai-whisper
```

### Server hangs on /start endpoint
- This usually happens during first run while models download
- Check logs for progress: `tail -f /tmp/uvicorn.log` (if running in background)
- Be patient - TinyLlama is ~2.2GB

### Microphone not working
- Ensure browser has microphone permissions
- Try a different browser (Chrome/Firefox recommended)
- Check system microphone settings

### TTS not producing audio
- Verify `pyttsx3` is installed: `pip list | grep pyttsx3`
- On Linux, ensure `espeak` is installed
- Check browser audio settings
- Try: `LLM_BACKEND=echo` to test without AI delays

### Out of memory errors
- TinyLlama requires ~3-4GB RAM
- Close other applications
- Use smaller Whisper model: `WHISPER_MODEL=tiny`
- Consider using `LLM_BACKEND=echo` on low-memory systems

### Incoherent AI responses
- Ensure you're running the latest code (uses chat templates)
- Try clearing the session and starting fresh
- Adjust system instructions to be more specific

## Performance Tips

- **First Run**: Models download automatically, can take 5-10 minutes
- **Subsequent Runs**: Models cached in `~/.cache/huggingface/`
- **Faster Whisper**: Use `WHISPER_MODEL=tiny` for quicker transcription
- **Better Responses**: Use larger Whisper models for better transcription accuracy
- **GPU Acceleration**: If you have CUDA, PyTorch will automatically use it

## Development

### Running in Development Mode
```bash
source .venv/bin/activate
LLM_BACKEND=transformers python -m uvicorn server:app --host 127.0.0.1 --port 8000 --reload
```

### Running in Background
```bash
source .venv/bin/activate
LLM_BACKEND=transformers nohup python -m uvicorn server:app --host 127.0.0.1 --port 8000 > /tmp/uvicorn.log 2>&1 &
echo $! > /tmp/uvicorn.pid
```

To stop:
```bash
kill $(cat /tmp/uvicorn.pid)
# or
pkill -f uvicorn
```

### Testing API Endpoints

**Start a conversation:**
```bash
curl -X POST http://127.0.0.1:8000/start \
  -H "Content-Type: application/json" \
  -d '{"system_instructions": "You are a helpful assistant."}'
```

**Check health:**
```bash
curl http://127.0.0.1:8000/health
```

## Technology Stack

- **Backend**: FastAPI, Python 3.8+
- **STT**: OpenAI Whisper (base model)
- **LLM**: TinyLlama-1.1B-Chat-v1.0 (via Hugging Face Transformers)
- **TTS**: pyttsx3 (cross-platform)
- **Audio**: pydub + ffmpeg for conversion
- **Frontend**: Vanilla JavaScript, MediaRecorder API

## License

[Add your license here]

## Contributing

Contributions are welcome! Please feel free to submit a Pull Request.

## Credits

- **Whisper**: OpenAI's speech recognition model
- **TinyLlama**: Compact language model by TinyLlama team
- **FastAPI**: Modern Python web framework
- **pyttsx3**: Cross-platform text-to-speech library
