# Offline Speech-to-Speech LLM Pipeline

A mini voice assistant built in Google Colab: speak a question into your phone, and the notebook transcribes it, reasons about it with a local language model, and speaks an answer back — with all three AI models running locally on a free Colab GPU, no APIs.

```
my voice (.m4a) → convert/load audio → visualize → Whisper (speech → text)
→ TinyLlama (text → answer) → SpeechT5 (text → speech) → playback (output.wav)
```

## How it works

**1. Audio loading.** A 15-second question recorded on a phone (`.m4a`) is converted with ffmpeg to 16 kHz mono `.wav` — the standard sample rate for speech models — and loaded with librosa as a NumPy array of raw amplitude samples.

**2. Visualization.** The waveform shows amplitude over time (speech vs. silence). The Mel spectrogram — an 80-band time-frequency image built via STFT, Mel-scale frequency mapping, and log scaling — is what speech models actually "see."

**3. Speech-to-text: Whisper (small).** OpenAI's end-to-end Transformer ASR model. The encoder ingests the log-Mel spectrogram; the decoder generates text tokens autoregressively. Near-perfect zero-shot transcription in ~2.3s on a T4 GPU.

**4. Reasoning: TinyLlama-1.1B-Chat.** The transcript is inserted into an instruction-style prompt template and the model generates a response (200 tokens max, sampling with temperature 0.7) in ~7.4s. Small enough for a free Colab GPU in float16.

**5. Text-to-speech: SpeechT5 + HiFi-GAN.** SpeechT5 maps text tokens to Mel-spectrogram frames (the inverse of Whisper), conditioned on a 512-dim x-vector speaker embedding that defines the voice; the HiFi-GAN vocoder converts the frames into a waveform. The response is synthesized sentence-by-sentence (SpeechT5 garbles long inputs) and saved as `output.wav`.

**6. Playback** directly in Colab: voice in, AI voice out.

## Bonus features

- **Voice cloning:** the same SpeechBrain x-vector encoder that produced the pretrained speaker embeddings is run on my own recording, and the resulting embedding makes the AI answer in a voice resembling mine — a voice identity is just 512 numbers.
- **Interactive interface:** LLM + TTS stages wrapped into reusable functions with a simple loop — type a question, or route a recorded one through Whisper.

## Results

| Stage | Latency |
|---|---|
| Whisper transcription | 2.3s |
| TinyLlama generation | 7.4s |
| SpeechT5 synthesis | 92.3s (for 57s of audio) |
| **Total** | **~102s** |

Key takeaways: TTS dominates latency and runs slower than real time, which is why production voice assistants stream all stages in parallel instead of running them sequentially. Quality is a chain — a single ASR word-error ("Propose" → "proposed") visibly affected the LLM's response. And pacing/smoothness matter as much as word accuracy for how natural the result feels.

## Running it

1. Open `Assignment4_Speech_to_Speech_LLM.ipynb` in Google Colab with a GPU runtime (Runtime → Change runtime type → T4).
2. Put a short voice recording in your Google Drive and update `audio_path` in Step 1.
3. Run all cells top to bottom. The first run downloads ~3 GB of models; inference afterwards takes ~2 minutes.

## Models used

- [openai/whisper](https://github.com/openai/whisper) (small) — speech recognition
- [TinyLlama/TinyLlama-1.1B-Chat-v1.0](https://huggingface.co/TinyLlama/TinyLlama-1.1B-Chat-v1.0) — local LLM
- [microsoft/speecht5_tts](https://huggingface.co/microsoft/speecht5_tts) + [microsoft/speecht5_hifigan](https://huggingface.co/microsoft/speecht5_hifigan) — text-to-speech
- [speechbrain/spkrec-xvect-voxceleb](https://huggingface.co/speechbrain/spkrec-xvect-voxceleb) — speaker embeddings (voice cloning)
- [Matthijs/cmu-arctic-xvectors](https://huggingface.co/datasets/Matthijs/cmu-arctic-xvectors) — pre-computed speaker embeddings

---

*Built for Applied GenAI (Week 4: Speech Generation), University of Chicago MS-ADS.*
