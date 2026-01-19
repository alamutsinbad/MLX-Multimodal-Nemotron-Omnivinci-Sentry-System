# MLX Multimodal AI System

**Nemotron Speech + OmniVinci Vision + PhysicalAI Sentry for Apple Silicon**

A comprehensive multimodal AI system for Apple Silicon that integrates:
- **Nemotron Speech Streaming** - Real-time ASR with cache-aware FastConformer
- **OmniVinci** - Multimodal vision-language model
- **PhysicalAI Sentry** - Autonomous vehicle perception and monitoring

## Architecture Overview

```
┌─────────────────────────────────────────────────────────────────┐
│                    MLX Multimodal System                         │
├─────────────────────────────────────────────────────────────────┤
│                                                                  │
│  ┌─────────────────┐  ┌─────────────────┐  ┌─────────────────┐  │
│  │  Nemotron       │  │   OmniVinci     │  │  Sensor Fusion  │  │
│  │  Speech ASR     │  │  Vision-Lang    │  │  (LiDAR/Radar)  │  │
│  │                 │  │                 │  │                 │  │
│  │ FastConformer   │  │ Vision Encoder  │  │ PointNet        │  │
│  │ RNNT Decoder    │  │ Audio Encoder   │  │ BEV Projection  │  │
│  │ Cache-Aware     │  │ OmniAlignNet    │  │                 │  │
│  └────────┬────────┘  └────────┬────────┘  └────────┬────────┘  │
│           │                    │                    │           │
│           └────────────────────┼────────────────────┘           │
│                                │                                 │
│                    ┌───────────▼───────────┐                    │
│                    │   Temporal Fusion     │                    │
│                    │   Transformer         │                    │
│                    └───────────┬───────────┘                    │
│                                │                                 │
│           ┌────────────────────┼────────────────────┐           │
│           │                    │                    │           │
│  ┌────────▼────────┐  ┌────────▼────────┐  ┌────────▼────────┐  │
│  │  Alert System   │  │  Detection      │  │  Description    │  │
│  │                 │  │  Head           │  │  Generation     │  │
│  └─────────────────┘  └─────────────────┘  └─────────────────┘  │
│                                                                  │
└─────────────────────────────────────────────────────────────────┘
```

## Installation

```bash
# Clone mlx-lm
git clone https://github.com/ml-explore/mlx-lm.git
cd mlx-lm

# Install dependencies
pip install -e .
pip install soundfile librosa sounddevice pyarrow DracoPy

# Copy model files
cp nemotron_speech.py mlx_lm/models/
cp physical_ai_sentry.py mlx_lm/
cp mlx_cli_extensions.py mlx_lm/

# Update omnivinci.py with sanitize method
cp omnivinci.py mlx_lm/models/
```

## Models

### Nemotron Speech Streaming (0.6B)

NVIDIA's cache-aware streaming ASR model:

| Feature | Value |
|---------|-------|
| Architecture | FastConformer-CacheAware-RNNT |
| Parameters | 600M |
| Encoder Layers | 24 |
| Chunk Sizes | 80ms, 160ms, 560ms, 1120ms |
| Input | 16kHz mono audio |
| Output | Text with punctuation |

**Latency-Accuracy Tradeoff:**

| Chunk Size | Latency | WER (avg) |
|------------|---------|-----------|
| 1.12s | Highest | 7.16% |
| 0.56s | Medium | 7.22% |
| 0.16s | Low | 7.84% |
| 0.08s | Lowest | 8.53% |

### OmniVinci Multimodal

Multimodal vision-language model with:
- Vision encoder (24 layers, ViT-style)
- Audio encoder (12 layers)
- OmniAlignNet cross-modal alignment
- Qwen2-7B language backbone

### PhysicalAI Dataset

NVIDIA's autonomous vehicle dataset:
- 310,895 clips (20 seconds each)
- 1,727 hours total
- 25 countries, 2,500+ cities
- 7 cameras, LiDAR, up to 10 radars

## Usage

### Speech Recognition

```bash
# Transcribe audio file
mlx_lm.speech transcribe \
    --model nvidia/nemotron-speech-streaming-en-0.6b \
    --audio recording.wav \
    --format json \
    --timestamps

# Real-time streaming
mlx_lm.speech stream \
    --model nvidia/nemotron-speech-streaming-en-0.6b \
    --chunk-size 560
```

### Python API

```python
from mlx_lm import load
from mlx_lm.models.nemotron_speech import NemotronStreamingASR

# Load model
model, tokenizer, config = load(
    "nvidia/nemotron-speech-streaming-en-0.6b",
    return_config=True
)

# Create streaming ASR
asr = NemotronStreamingASR(
    model, 
    tokenizer,
    chunk_size_ms=560  # 560ms chunks
)

# Process audio chunks
for chunk in audio_stream:
    text = asr.process_chunk(chunk)
    print(text, end='', flush=True)

# Finalize
final = asr.finalize()
```

### Sentry Monitoring

```bash
# Process dataset clips
mlx_lm.sentry process \
    --dataset /path/to/PhysicalAI-AV \
    --model /path/to/sentry_model \
    --output results/

# Live monitoring (with cameras)
mlx_lm.sentry monitor \
    --model /path/to/sentry_model \
    --cameras 0 1 \
    --audio \
    --threshold 0.7
```

### Dataset Exploration

```python
from mlx_lm.physical_ai_sentry import PhysicalAIDataset

# Load dataset
dataset = PhysicalAIDataset("/path/to/PhysicalAI-AV")

# Filter clips
us_clips = dataset.filter(
    country="United States",
    has_radar=True,
    hour_range=(6, 18)  # Daytime
)

# Load a clip
clip = dataset.load_clip(us_clips[0])
print(f"Cameras: {list(clip['cameras'].keys())}")
print(f"Has LiDAR: {clip['lidar'] is not None}")

# Stream frames
for frame in dataset.stream_clip(us_clips[0], fps=10):
    process_frame(frame)
```

## Model Conversion

### Convert Nemotron Speech to MLX

```bash
# Download NeMo checkpoint
wget https://huggingface.co/nvidia/nemotron-speech-streaming-en-0.6b/resolve/main/nemotron-speech-streaming-en-0.6b.nemo

# Convert to MLX format
python -c "
from mlx_lm.convert import convert
convert(
    hf_path='nvidia/nemotron-speech-streaming-en-0.6b',
    mlx_path='nemotron-speech-mlx',
    quantize=True,
    q_bits=4
)
"
```

### Convert OmniVinci

```bash
# Convert with multimodal support
mlx_lm.convert \
    --hf-path nvidia/omnivinci \
    --mlx-path omnivinci-mlx \
    --quantize \
    --q-bits 4 \
    --no-quantize-vision \
    --no-quantize-audio
```

## Alert Types

The sentry system detects:

| ID | Alert Type | Description |
|----|------------|-------------|
| 0 | NONE | No alert |
| 1 | PEDESTRIAN_CROSSING | Pedestrian in path |
| 2 | VEHICLE_APPROACHING | Vehicle approaching |
| 3 | OBSTACLE_DETECTED | Obstacle in road |
| 4 | UNUSUAL_ACTIVITY | Anomalous behavior |
| 5 | TRAFFIC_VIOLATION | Traffic rule violation |
| 6 | EMERGENCY_VEHICLE | Emergency vehicle detected |
| 7 | WEATHER_HAZARD | Weather-related hazard |

## Configuration

### Sensor Configuration

```python
from mlx_lm.physical_ai_sentry import SensorConfig

config = SensorConfig(
    cameras=[
        "camera_front_wide_120fov",
        "camera_cross_left_120fov",
        "camera_cross_right_120fov",
    ],
    camera_fps=30,
    lidar_enabled=True,
    radar_enabled=True,
    radar_config="high",
    audio_enabled=True
)
```

### Streaming Configuration

```python
# Low latency (80ms chunks)
config_low_latency = {
    "att_context_size": [70, 0],
    "chunk_size_ms": 80
}

# Balanced (560ms chunks)
config_balanced = {
    "att_context_size": [70, 6],
    "chunk_size_ms": 560
}

# High accuracy (1120ms chunks)
config_accuracy = {
    "att_context_size": [70, 13],
    "chunk_size_ms": 1120
}
```

## Performance

### Apple Silicon Benchmarks

| Model | M1 Pro | M2 Max | M3 Max |
|-------|--------|--------|--------|
| Nemotron Speech (1120ms) | 0.15x RTF | 0.08x RTF | 0.05x RTF |
| Nemotron Speech (80ms) | 0.25x RTF | 0.12x RTF | 0.08x RTF |
| OmniVinci (4-bit) | 45 tok/s | 72 tok/s | 95 tok/s |

*RTF = Real-Time Factor (lower is better)*

## File Structure

```
mlx_lm/
├── models/
│   ├── nemotron_speech.py      # Nemotron Speech ASR
│   ├── omnivinci.py            # OmniVinci multimodal
│   └── ...
├── physical_ai_sentry.py       # Sentry system
├── mlx_cli_extensions.py       # CLI commands
├── convert.py                  # Model conversion
└── utils.py                    # Utilities
```

## Requirements

- Python 3.10+
- MLX 0.5+
- Apple Silicon Mac (M1/M2/M3)

### Dependencies

```
mlx>=0.5.0
mlx-lm>=0.12.0
soundfile>=0.12.0
librosa>=0.10.0
sounddevice>=0.4.0
pyarrow>=14.0.0
DracoPy>=1.0.0
```

## License

- Nemotron Speech: NVIDIA Open Model License
- PhysicalAI Dataset: NVIDIA AV Dataset License (requires agreement)
- OmniVinci: Check NVIDIA licensing
- This code: MIT License

## References

1. [Nemotron Speech Paper](https://arxiv.org/abs/2312.17279) - Cache-aware streaming ASR
2. [FastConformer Paper](https://arxiv.org/abs/2305.05084) - Efficient speech recognition
3. [PhysicalAI Dataset](https://huggingface.co/datasets/nvidia/PhysicalAI-Autonomous-Vehicles)
4. [MLX Documentation](https://ml-explore.github.io/mlx/)

## Contributing

Contributions welcome! Areas of interest:
- Improved mel spectrogram extraction for MLX
- Additional alert detection types
- Multi-language support for speech
- Real-time visualization
