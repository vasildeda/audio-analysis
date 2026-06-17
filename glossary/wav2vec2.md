# wav2vec 2.0

A self-supervised deep learning model from Meta (2020) that learns rich audio representations from raw waveforms without labeled data. Produces 768-dimensional feature vectors that capture acoustic structure — timbre, phonetics, speaker identity — learned from millions of hours of audio.

---

## Intuition

The core idea is borrowed from BERT (the language model): mask random parts of the input and train the model to predict what was hidden, using only the surrounding context.

For audio: a segment of waveform is masked, and the model must predict the correct representation of that segment from the frames around it. To do this well, the model is forced to learn what sounds follow or precede other sounds — building up a deep understanding of acoustic structure without ever being told what words or instruments are present.

The result is a model that, once trained, produces feature vectors that carry far more meaning than hand-crafted features like MFCCs.

---

## Architecture

```
Raw waveform
     │
     ▼
[CNN encoder]        — 7 convolutional layers
     │                 maps raw audio → latent features
     │                 one vector per ~20ms of audio
     ▼
[Quantizer]          — discretizes the CNN output into a finite codebook
     │                 (used only during training for the prediction target)
     ▼
[Transformer]        — 12 or 24 attention layers
     │                 attends across the full sequence
     │                 masked frames must be predicted from context
     ▼
768-dim vectors      — one per frame (~50 per second of audio)
```

The CNN encoder is fast and local. The Transformer is where context across time is built up — it's why wav2vec 2.0 produces better features than frame-by-frame methods: each output vector knows about what came before and after.

---

## Two Model Sizes

| Model | Layers | Params | Notes |
|---|---|---|---|
| Base | 12 Transformer | 95M | Faster, lighter |
| Large | 24 Transformer | 317M | Better quality, heavier |

Both produce 768-dim output vectors per frame.

---

## Python Example

```python
from transformers import Wav2Vec2Processor, Wav2Vec2Model
import torch
import librosa

# Load pre-trained model (downloads ~360MB on first run)
processor = Wav2Vec2Processor.from_pretrained("facebook/wav2vec2-base")
model = Wav2Vec2Model.from_pretrained("facebook/wav2vec2-base")
model.eval()

# Load audio — wav2vec2 expects 16kHz mono
y, sr = librosa.load("audio.wav", sr=16000)

# Preprocess
inputs = processor(y, sampling_rate=16000, return_tensors="pt")

# Extract features
with torch.no_grad():
    outputs = model(**inputs)

# outputs.last_hidden_state: (1, n_frames, 768)
# one 768-dim vector per ~20ms frame
frame_vectors = outputs.last_hidden_state.squeeze(0)   # (n_frames, 768)

# Aggregate to a single fixed-size vector
audio_vector = frame_vectors.mean(dim=0).numpy()       # (768,)
```

---

## Output Characteristics

- **Dimensionality:** 768 per frame (base model)
- **Frame rate:** ~50 frames/second (one per ~20ms)
- **Context:** each frame vector incorporates information from surrounding frames via attention — not just the current window
- **Trained on:** speech (LibriSpeech, etc.) — not general audio or music

---

## Strengths

- Far richer features than MFCCs for tasks involving fine acoustic structure
- Self-supervised — no labels needed for pre-training
- Strong baseline for any audio representation task
- Well-supported in Hugging Face `transformers`

## Limitations

- **Speech-trained** — may not generalize well to instrument timbres, noise, or non-speech audio. Fine-tuning on domain-specific audio can help but requires data and compute.
- **Heavy** — 95M–317M parameters; inference takes tens of milliseconds per second of audio on CPU
- **No clean C++ path** — requires PyTorch or ONNX Runtime at inference. Both are feasible in C++ but add significant binary size and complexity to a VST plugin
- **Context dependency** — output for a given frame depends on surrounding frames via the Transformer. This means you cannot process a single frame in isolation; you need a buffer of context, increasing latency
- **768 dims** — still needs further reduction for use as a compact output vector

---

## Role in This Project

**Exploration only** — not the final inference approach.

Useful as a **quality ceiling benchmark**: run wav2vec 2.0 features through the anchor-based projection and compare against MFCC+mel+chroma features through the same projection. If the quality difference is large, the hand-crafted features are the bottleneck. If small, hand-crafted features are good enough and the simpler C++-portable pipeline wins.

Ruled out for production because:
1. Requires ML runtime in C++ (violates hard constraint — see [CLAUDE.md](../CLAUDE.md))
2. Context-dependent output increases latency beyond a single frame
3. Trained on speech, not instrument audio

Alternatives that achieve similar richness without these constraints: [Anchor_Based_Projection.md](Anchor_Based_Projection.md) with well-chosen anchors and RBF similarity.
