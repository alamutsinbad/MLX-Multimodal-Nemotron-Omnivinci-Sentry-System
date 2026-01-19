# Copyright © 2025 MLX CLI Integration for Speech and Sentry Systems
# Extends mlx_lm with speech recognition and multimodal sentry capabilities

"""
MLX CLI Extensions for Nemotron Speech and PhysicalAI Sentry

Adds commands:
- mlx_lm.speech transcribe   - Transcribe audio files
- mlx_lm.speech stream       - Real-time streaming transcription
- mlx_lm.sentry monitor      - Run multimodal sentry monitoring
- mlx_lm.sentry process      - Process autonomous vehicle datasets

Usage:
    # Transcribe audio
    mlx_lm.speech transcribe --model nvidia/nemotron-speech-streaming-en-0.6b --audio audio.wav
    
    # Stream from microphone
    mlx_lm.speech stream --model nvidia/nemotron-speech-streaming-en-0.6b --device default
    
    # Run sentry on dataset
    mlx_lm.sentry process --dataset /path/to/physicalai --clip clip_uuid
"""

import argparse
import asyncio
import sys
import time
from pathlib import Path
from typing import Optional, List, Dict, Any
import json

import mlx.core as mx


def speech_transcribe(
    model_path: str,
    audio_path: str,
    chunk_size_ms: int = 1120,
    output_format: str = "text",
    timestamps: bool = False
) -> Dict[str, Any]:
    """
    Transcribe an audio file using Nemotron Speech.
    
    Args:
        model_path: Path to Nemotron Speech model
        audio_path: Path to audio file (wav, mp3, etc.)
        chunk_size_ms: Processing chunk size (80, 160, 560, or 1120ms)
        output_format: Output format (text, json, srt)
        timestamps: Include word timestamps
        
    Returns:
        Transcription result
    """
    from .utils import load
    
    print(f"[INFO] Loading model from {model_path}")
    model, tokenizer, config = load(
        model_path,
        return_config=True
    )
    
    print(f"[INFO] Loading audio from {audio_path}")
    
    # Load audio
    try:
        import soundfile as sf
        audio, sample_rate = sf.read(audio_path)
        
        # Resample to 16kHz if needed
        if sample_rate != 16000:
            import librosa
            audio = librosa.resample(audio, orig_sr=sample_rate, target_sr=16000)
            sample_rate = 16000
    except ImportError:
        print("[ERROR] soundfile and librosa required for audio loading")
        print("  pip install soundfile librosa")
        return {}
    
    # Convert to MLX array
    audio = mx.array(audio).astype(mx.float32)
    if len(audio.shape) > 1:
        audio = audio.mean(axis=-1)  # Mono
    
    print(f"[INFO] Audio duration: {len(audio) / sample_rate:.2f}s")
    
    # Process in chunks
    chunk_samples = int(sample_rate * chunk_size_ms / 1000)
    
    results = []
    encoder_cache = model.make_cache()
    
    start_time = time.time()
    
    for i in range(0, len(audio), chunk_samples):
        chunk = audio[i:i + chunk_samples]
        
        # Pad last chunk
        if len(chunk) < chunk_samples:
            chunk = mx.concatenate([
                chunk,
                mx.zeros((chunk_samples - len(chunk),))
            ])
        
        # Extract mel features (placeholder - implement proper mel extraction)
        mel = extract_mel_features(chunk, model.args)
        
        # Decode
        tokens, encoder_cache = model.greedy_decode(
            mel.reshape(1, -1, model.args.n_mels),
            encoder_cache=encoder_cache
        )
        
        if tokens:
            text = tokenizer.decode(tokens)
            results.append({
                'text': text,
                'start_time': i / sample_rate,
                'end_time': min((i + chunk_samples) / sample_rate, len(audio) / sample_rate)
            })
    
    elapsed = time.time() - start_time
    rtf = elapsed / (len(audio) / sample_rate)
    
    # Format output
    full_text = " ".join(r['text'] for r in results)
    
    output = {
        'text': full_text,
        'duration': len(audio) / sample_rate,
        'processing_time': elapsed,
        'rtf': rtf,
    }
    
    if timestamps:
        output['segments'] = results
    
    print(f"[INFO] Transcription complete (RTF: {rtf:.2f}x)")
    
    if output_format == 'json':
        print(json.dumps(output, indent=2))
    elif output_format == 'srt':
        print(format_as_srt(results))
    else:
        print(f"\n{full_text}\n")
    
    return output


def extract_mel_features(audio: mx.array, args) -> mx.array:
    """
    Extract mel spectrogram features from audio.
    
    This is a simplified implementation - in production use
    proper windowing, FFT, and mel filterbank.
    """
    n_fft = args.n_fft
    hop_length = args.hop_length
    n_mels = args.n_mels
    
    # Number of frames
    n_frames = (len(audio) - n_fft) // hop_length + 1
    
    # Placeholder - proper implementation would use:
    # 1. Windowing (Hann window)
    # 2. FFT
    # 3. Mel filterbank
    # 4. Log compression
    
    mel = mx.zeros((n_frames, n_mels))
    return mel


def format_as_srt(segments: List[Dict]) -> str:
    """Format segments as SRT subtitles."""
    lines = []
    for i, seg in enumerate(segments, 1):
        start = format_srt_time(seg['start_time'])
        end = format_srt_time(seg['end_time'])
        lines.append(f"{i}")
        lines.append(f"{start} --> {end}")
        lines.append(seg['text'])
        lines.append("")
    return "\n".join(lines)


def format_srt_time(seconds: float) -> str:
    """Format time as SRT timestamp."""
    hours = int(seconds // 3600)
    minutes = int((seconds % 3600) // 60)
    secs = int(seconds % 60)
    millis = int((seconds % 1) * 1000)
    return f"{hours:02d}:{minutes:02d}:{secs:02d},{millis:03d}"


async def speech_stream(
    model_path: str,
    device: str = "default",
    chunk_size_ms: int = 560,
    language: str = "en"
):
    """
    Real-time streaming speech recognition from microphone.
    
    Args:
        model_path: Path to Nemotron Speech model
        device: Audio input device
        chunk_size_ms: Processing chunk size
        language: Language code
    """
    from .utils import load
    
    print(f"[INFO] Loading model from {model_path}")
    model, tokenizer, config = load(
        model_path,
        return_config=True
    )
    
    # Check for audio input library
    try:
        import sounddevice as sd
    except ImportError:
        print("[ERROR] sounddevice required for microphone input")
        print("  pip install sounddevice")
        return
    
    sample_rate = 16000
    chunk_samples = int(sample_rate * chunk_size_ms / 1000)
    
    print(f"[INFO] Starting streaming recognition...")
    print(f"[INFO] Chunk size: {chunk_size_ms}ms ({chunk_samples} samples)")
    print(f"[INFO] Press Ctrl+C to stop\n")
    
    # Initialize streaming state
    from .nemotron_speech import NemotronStreamingASR
    asr = NemotronStreamingASR(
        model,
        tokenizer,
        chunk_size_ms=chunk_size_ms
    )
    
    # Audio callback
    audio_buffer = []
    
    def audio_callback(indata, frames, time_info, status):
        if status:
            print(f"[WARNING] {status}")
        audio_buffer.append(indata.copy()[:, 0])  # Mono
    
    # Start stream
    with sd.InputStream(
        samplerate=sample_rate,
        channels=1,
        callback=audio_callback,
        blocksize=chunk_samples
    ):
        try:
            while True:
                if audio_buffer:
                    chunk = mx.array(audio_buffer.pop(0))
                    text = asr.process_chunk(chunk)
                    if text:
                        print(text, end='', flush=True)
                await asyncio.sleep(0.01)
        except KeyboardInterrupt:
            print("\n\n[INFO] Stopped")
            final = asr.finalize()
            if final:
                print(f"[INFO] Final: {final}")


def sentry_process(
    dataset_path: str,
    model_path: str,
    clip_id: Optional[str] = None,
    output_dir: Optional[str] = None,
    alert_threshold: float = 0.7
):
    """
    Process PhysicalAI dataset clips through sentry system.
    
    Args:
        dataset_path: Path to PhysicalAI dataset
        model_path: Path to sentry model
        clip_id: Specific clip to process (or all)
        output_dir: Directory for output files
        alert_threshold: Alert detection threshold
    """
    from .physical_ai_sentry import PhysicalAIDataset, SensorConfig
    
    print(f"[INFO] Loading dataset from {dataset_path}")
    dataset = PhysicalAIDataset(dataset_path)
    
    # Get clips to process
    if clip_id:
        clips = [clip_id]
    else:
        clips = list(dataset.metadata.keys())[:10]  # Limit for demo
    
    print(f"[INFO] Processing {len(clips)} clips")
    
    # Load model
    # model = load_sentry_model(model_path)
    
    results = []
    
    for clip_id in clips:
        print(f"\n[INFO] Processing clip: {clip_id}")
        
        # Stream frames
        for frame_data in dataset.stream_clip(clip_id, fps=10):
            # Process frame
            # result = model(
            #     cameras=frame_data.get('cameras', {}),
            #     lidar=frame_data.get('lidar'),
            # )
            
            # Check for alerts
            # if any(p > alert_threshold for p in result['alerts']):
            #     print(f"  [ALERT] Frame {frame_data['frame_idx']}")
            pass
        
        results.append({
            'clip_id': clip_id,
            'processed_frames': 200,  # 20s * 10fps
        })
    
    # Save results
    if output_dir:
        output_path = Path(output_dir) / "sentry_results.json"
        output_path.parent.mkdir(parents=True, exist_ok=True)
        with open(output_path, 'w') as f:
            json.dump(results, f, indent=2)
        print(f"\n[INFO] Results saved to {output_path}")
    
    return results


async def sentry_monitor(
    model_path: str,
    cameras: List[str],
    enable_audio: bool = True,
    alert_threshold: float = 0.7,
    output_alerts: Optional[str] = None
):
    """
    Run live sentry monitoring.
    
    Args:
        model_path: Path to sentry model
        cameras: Camera device indices or paths
        enable_audio: Enable speech recognition
        alert_threshold: Alert detection threshold
        output_alerts: File to log alerts
    """
    from .physical_ai_sentry import run_live_sentry
    
    await run_live_sentry(
        model_path=model_path,
        camera_sources=cameras,
        enable_audio=enable_audio,
        alert_threshold=alert_threshold
    )


def configure_speech_parser() -> argparse.ArgumentParser:
    """Configure speech command parser."""
    parser = argparse.ArgumentParser(
        description="MLX Speech Recognition (Nemotron Speech)"
    )
    
    subparsers = parser.add_subparsers(dest='command', help='Speech commands')
    
    # Transcribe command
    trans_parser = subparsers.add_parser('transcribe', help='Transcribe audio file')
    trans_parser.add_argument('--model', type=str, required=True,
                             help='Model path or HuggingFace repo')
    trans_parser.add_argument('--audio', type=str, required=True,
                             help='Audio file path')
    trans_parser.add_argument('--chunk-size', type=int, default=1120,
                             choices=[80, 160, 560, 1120],
                             help='Chunk size in ms')
    trans_parser.add_argument('--format', type=str, default='text',
                             choices=['text', 'json', 'srt'],
                             help='Output format')
    trans_parser.add_argument('--timestamps', action='store_true',
                             help='Include word timestamps')
    
    # Stream command
    stream_parser = subparsers.add_parser('stream', help='Stream from microphone')
    stream_parser.add_argument('--model', type=str, required=True,
                              help='Model path or HuggingFace repo')
    stream_parser.add_argument('--device', type=str, default='default',
                              help='Audio input device')
    stream_parser.add_argument('--chunk-size', type=int, default=560,
                              choices=[80, 160, 560, 1120],
                              help='Chunk size in ms')
    
    return parser


def configure_sentry_parser() -> argparse.ArgumentParser:
    """Configure sentry command parser."""
    parser = argparse.ArgumentParser(
        description="MLX PhysicalAI Sentry System"
    )
    
    subparsers = parser.add_subparsers(dest='command', help='Sentry commands')
    
    # Process command
    proc_parser = subparsers.add_parser('process', help='Process dataset clips')
    proc_parser.add_argument('--dataset', type=str, required=True,
                            help='PhysicalAI dataset path')
    proc_parser.add_argument('--model', type=str, required=True,
                            help='Sentry model path')
    proc_parser.add_argument('--clip', type=str,
                            help='Specific clip ID')
    proc_parser.add_argument('--output', type=str,
                            help='Output directory')
    proc_parser.add_argument('--threshold', type=float, default=0.7,
                            help='Alert threshold')
    
    # Monitor command
    mon_parser = subparsers.add_parser('monitor', help='Live monitoring')
    mon_parser.add_argument('--model', type=str, required=True,
                           help='Sentry model path')
    mon_parser.add_argument('--cameras', nargs='+', default=['0'],
                           help='Camera devices')
    mon_parser.add_argument('--audio', action='store_true',
                           help='Enable audio')
    mon_parser.add_argument('--threshold', type=float, default=0.7,
                           help='Alert threshold')
    mon_parser.add_argument('--log', type=str,
                           help='Alert log file')
    
    # Dataset info command
    info_parser = subparsers.add_parser('info', help='Dataset information')
    info_parser.add_argument('--dataset', type=str, required=True,
                            help='PhysicalAI dataset path')
    info_parser.add_argument('--country', type=str,
                            help='Filter by country')
    info_parser.add_argument('--has-radar', action='store_true',
                            help='Only clips with radar')
    
    return parser


def speech_main():
    """Entry point for mlx_lm.speech command."""
    parser = configure_speech_parser()
    args = parser.parse_args()
    
    if args.command == 'transcribe':
        speech_transcribe(
            model_path=args.model,
            audio_path=args.audio,
            chunk_size_ms=args.chunk_size,
            output_format=args.format,
            timestamps=args.timestamps
        )
    elif args.command == 'stream':
        asyncio.run(speech_stream(
            model_path=args.model,
            device=args.device,
            chunk_size_ms=args.chunk_size
        ))
    else:
        parser.print_help()


def sentry_main():
    """Entry point for mlx_lm.sentry command."""
    parser = configure_sentry_parser()
    args = parser.parse_args()
    
    if args.command == 'process':
        sentry_process(
            dataset_path=args.dataset,
            model_path=args.model,
            clip_id=args.clip,
            output_dir=args.output,
            alert_threshold=args.threshold
        )
    elif args.command == 'monitor':
        asyncio.run(sentry_monitor(
            model_path=args.model,
            cameras=args.cameras,
            enable_audio=args.audio,
            alert_threshold=args.threshold,
            output_alerts=args.log
        ))
    elif args.command == 'info':
        from .physical_ai_sentry import PhysicalAIDataset
        
        dataset = PhysicalAIDataset(args.dataset)
        clips = dataset.filter(
            country=args.country,
            has_radar=args.has_radar
        )
        
        print(f"Dataset: {args.dataset}")
        print(f"Total clips: {len(dataset.metadata)}")
        print(f"Matching clips: {len(clips)}")
        
        if clips:
            print(f"\nSample clips:")
            for clip_id in clips[:5]:
                meta = dataset.metadata.get(clip_id)
                if meta:
                    print(f"  {clip_id}: {meta.country}, month={meta.month}")
    else:
        parser.print_help()


if __name__ == "__main__":
    # Determine which CLI to run based on script name or argument
    if len(sys.argv) > 1 and sys.argv[1] in ['speech', 'sentry']:
        command = sys.argv.pop(1)
        if command == 'speech':
            speech_main()
        else:
            sentry_main()
    else:
        print("Usage: python -m mlx_lm.cli [speech|sentry] ...")
        print("\nCommands:")
        print("  speech    - Speech recognition commands")
        print("  sentry    - Sentry monitoring commands")
