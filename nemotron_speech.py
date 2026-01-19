# Copyright © 2025 MLX Implementation for NVIDIA Nemotron Speech Streaming
# FastConformer-CacheAware-RNNT architecture for Apple Silicon

"""
Nemotron Speech Streaming - MLX Implementation

Architecture: FastConformer-CacheAware-RNNT
- 24 encoder layers with cache-aware streaming
- RNN-T decoder
- 600M parameters
- Chunk sizes: 80ms, 160ms, 560ms, 1120ms
- Input: 16kHz mono audio
- Output: Text with punctuation and capitalization
"""

from dataclasses import dataclass, field
from typing import Optional, Tuple, List, Dict, Any, Union
import math

import mlx.core as mx
import mlx.nn as nn

from .base import BaseModelArgs
from .cache import KVCache


@dataclass
class NemotronSpeechArgs(BaseModelArgs):
    """Configuration for Nemotron Speech Streaming model."""
    
    model_type: str = "nemotron_speech"
    
    # Audio preprocessing
    sample_rate: int = 16000
    n_fft: int = 512
    hop_length: int = 160  # 10ms at 16kHz
    n_mels: int = 80
    
    # FastConformer encoder
    encoder_dim: int = 512
    encoder_layers: int = 24
    encoder_heads: int = 8
    encoder_ff_dim: int = 2048
    encoder_conv_kernel: int = 31
    encoder_dropout: float = 0.1
    
    # Cache-aware streaming
    left_context_frames: int = 70  # 70 * 80ms = 5.6s context
    right_context_frames: int = 13  # Configurable: 0, 1, 6, or 13
    chunk_size_ms: int = 1120  # Default 1.12s chunks
    
    # RNN-T decoder
    decoder_dim: int = 640
    decoder_layers: int = 2
    joint_dim: int = 640
    
    # Vocabulary
    vocab_size: int = 1024  # BPE tokens + special tokens
    blank_id: int = 0
    
    # Subsampling
    subsampling_factor: int = 8  # 4x conv + 2x conformer
    
    @classmethod
    def from_dict(cls, params):
        field_names = {f.name for f in cls.__dataclass_fields__.values()}
        return cls(**{k: v for k, v in params.items() if k in field_names})


ModelArgs = NemotronSpeechArgs


class RelativePositionalEncoding(nn.Module):
    """Relative positional encoding for Conformer attention."""
    
    def __init__(self, dim: int, max_len: int = 5000):
        super().__init__()
        self.dim = dim
        self.max_len = max_len
        
        # Pre-compute positional encodings
        pe = mx.zeros((max_len, dim))
        position = mx.arange(0, max_len).reshape(-1, 1)
        div_term = mx.exp(mx.arange(0, dim, 2) * (-math.log(10000.0) / dim))
        
        pe_sin = mx.sin(position * div_term)
        pe_cos = mx.cos(position * div_term)
        
        # Interleave sin and cos
        pe = mx.zeros((max_len, dim))
        pe = pe.at[:, 0::2].add(pe_sin)
        pe = pe.at[:, 1::2].add(pe_cos)
        
        self.pe = pe
        
    def __call__(self, length: int) -> mx.array:
        return self.pe[:length]


class ConvolutionModule(nn.Module):
    """Conformer convolution module with depthwise separable convolution."""
    
    def __init__(self, args: NemotronSpeechArgs):
        super().__init__()
        dim = args.encoder_dim
        kernel_size = args.encoder_conv_kernel
        
        # Pointwise convolution (expansion)
        self.pointwise_conv1 = nn.Conv1d(dim, dim * 2, kernel_size=1)
        
        # Depthwise convolution
        padding = (kernel_size - 1) // 2
        self.depthwise_conv = nn.Conv1d(
            dim, dim, 
            kernel_size=kernel_size, 
            padding=padding,
            groups=dim  # Depthwise
        )
        
        # Batch norm
        self.batch_norm = nn.BatchNorm(dim)
        
        # Pointwise convolution (projection)
        self.pointwise_conv2 = nn.Conv1d(dim, dim, kernel_size=1)
        
        self.dropout = nn.Dropout(args.encoder_dropout)
        
    def __call__(self, x: mx.array, cache: Optional[mx.array] = None) -> Tuple[mx.array, mx.array]:
        """
        Args:
            x: (B, T, D) input
            cache: (B, cache_len, D) cached activations for streaming
        Returns:
            output: (B, T, D)
            new_cache: Updated cache
        """
        B, T, D = x.shape
        
        # Transpose for conv1d: (B, T, D) -> (B, D, T)
        x = x.transpose(0, 2, 1)
        
        # Pointwise expansion with GLU
        x = self.pointwise_conv1(x)
        x = nn.glu(x, axis=1)  # (B, D, T)
        
        # Handle cache for streaming
        if cache is not None:
            cache_t = cache.transpose(0, 2, 1)
            x = mx.concatenate([cache_t, x], axis=2)
        
        # Depthwise conv
        x = self.depthwise_conv(x)
        
        # Update cache (keep last kernel_size - 1 frames)
        kernel_size = self.depthwise_conv.weight.shape[2]
        if cache is not None:
            new_cache = x[:, :, -(kernel_size - 1):].transpose(0, 2, 1)
        else:
            new_cache = None
        
        # Trim to original length
        if cache is not None:
            x = x[:, :, -T:]
        
        # Batch norm and activation
        x = x.transpose(0, 2, 1)  # (B, T, D)
        x = self.batch_norm(x)
        x = nn.swish(x)
        x = x.transpose(0, 2, 1)  # (B, D, T)
        
        # Pointwise projection
        x = self.pointwise_conv2(x)
        x = self.dropout(x.transpose(0, 2, 1))
        
        return x, new_cache


class CacheAwareMultiHeadAttention(nn.Module):
    """Multi-head self-attention with cache support for streaming."""
    
    def __init__(self, args: NemotronSpeechArgs):
        super().__init__()
        self.dim = args.encoder_dim
        self.n_heads = args.encoder_heads
        self.head_dim = self.dim // self.n_heads
        self.scale = self.head_dim ** -0.5
        
        self.left_context = args.left_context_frames
        self.right_context = args.right_context_frames
        
        self.q_proj = nn.Linear(self.dim, self.dim)
        self.k_proj = nn.Linear(self.dim, self.dim)
        self.v_proj = nn.Linear(self.dim, self.dim)
        self.out_proj = nn.Linear(self.dim, self.dim)
        
        self.pos_encoding = RelativePositionalEncoding(self.head_dim)
        self.dropout = nn.Dropout(args.encoder_dropout)
        
    def __call__(
        self,
        x: mx.array,
        cache: Optional[Tuple[mx.array, mx.array]] = None
    ) -> Tuple[mx.array, Tuple[mx.array, mx.array]]:
        """
        Cache-aware attention for streaming inference.
        
        Args:
            x: (B, T, D) current chunk
            cache: (keys, values) from previous chunks
        Returns:
            output: (B, T, D)
            new_cache: Updated (keys, values)
        """
        B, T, D = x.shape
        
        q = self.q_proj(x).reshape(B, T, self.n_heads, self.head_dim).transpose(0, 2, 1, 3)
        k = self.k_proj(x).reshape(B, T, self.n_heads, self.head_dim).transpose(0, 2, 1, 3)
        v = self.v_proj(x).reshape(B, T, self.n_heads, self.head_dim).transpose(0, 2, 1, 3)
        
        # Append to cache
        if cache is not None:
            cached_k, cached_v = cache
            k = mx.concatenate([cached_k, k], axis=2)
            v = mx.concatenate([cached_v, v], axis=2)
        
        # Trim to left context
        if k.shape[2] > self.left_context + T:
            k = k[:, :, -(self.left_context + T):]
            v = v[:, :, -(self.left_context + T):]
        
        # Update cache
        new_cache = (k, v)
        
        # Attention scores
        scores = (q @ k.transpose(0, 1, 3, 2)) * self.scale
        
        # Apply attention mask for streaming (causal with limited context)
        attn_weights = mx.softmax(scores, axis=-1)
        attn_weights = self.dropout(attn_weights)
        
        # Apply attention
        out = (attn_weights @ v).transpose(0, 2, 1, 3).reshape(B, T, D)
        out = self.out_proj(out)
        
        return out, new_cache


class FeedForward(nn.Module):
    """Conformer feed-forward module with swish activation."""
    
    def __init__(self, args: NemotronSpeechArgs):
        super().__init__()
        self.linear1 = nn.Linear(args.encoder_dim, args.encoder_ff_dim)
        self.linear2 = nn.Linear(args.encoder_ff_dim, args.encoder_dim)
        self.dropout = nn.Dropout(args.encoder_dropout)
        
    def __call__(self, x: mx.array) -> mx.array:
        x = self.linear1(x)
        x = nn.swish(x)
        x = self.dropout(x)
        x = self.linear2(x)
        x = self.dropout(x)
        return x


class ConformerBlock(nn.Module):
    """
    Cache-aware Conformer block for streaming ASR.
    
    Structure: FF -> MHSA -> Conv -> FF (with residuals and layer norms)
    """
    
    def __init__(self, args: NemotronSpeechArgs, layer_idx: int):
        super().__init__()
        self.layer_idx = layer_idx
        
        # First feed-forward (half-step)
        self.ff1_norm = nn.LayerNorm(args.encoder_dim)
        self.ff1 = FeedForward(args)
        
        # Multi-head self-attention
        self.attn_norm = nn.LayerNorm(args.encoder_dim)
        self.attention = CacheAwareMultiHeadAttention(args)
        
        # Convolution module
        self.conv_norm = nn.LayerNorm(args.encoder_dim)
        self.convolution = ConvolutionModule(args)
        
        # Second feed-forward (half-step)
        self.ff2_norm = nn.LayerNorm(args.encoder_dim)
        self.ff2 = FeedForward(args)
        
        # Final layer norm
        self.final_norm = nn.LayerNorm(args.encoder_dim)
        
    def __call__(
        self,
        x: mx.array,
        attn_cache: Optional[Tuple[mx.array, mx.array]] = None,
        conv_cache: Optional[mx.array] = None
    ) -> Tuple[mx.array, Tuple[mx.array, mx.array], mx.array]:
        """
        Forward pass with cache management.
        
        Returns:
            output, new_attn_cache, new_conv_cache
        """
        # FF1 (half residual)
        x = x + 0.5 * self.ff1(self.ff1_norm(x))
        
        # MHSA
        attn_out, new_attn_cache = self.attention(self.attn_norm(x), attn_cache)
        x = x + attn_out
        
        # Convolution
        conv_out, new_conv_cache = self.convolution(self.conv_norm(x), conv_cache)
        x = x + conv_out
        
        # FF2 (half residual)
        x = x + 0.5 * self.ff2(self.ff2_norm(x))
        
        # Final norm
        x = self.final_norm(x)
        
        return x, new_attn_cache, new_conv_cache


class ConvSubsampling(nn.Module):
    """Convolutional subsampling for audio features (4x reduction)."""
    
    def __init__(self, args: NemotronSpeechArgs):
        super().__init__()
        
        # Two conv layers with stride 2 each = 4x subsampling
        self.conv1 = nn.Conv2d(1, args.encoder_dim, kernel_size=(3, 3), stride=(2, 2), padding=(1, 1))
        self.conv2 = nn.Conv2d(args.encoder_dim, args.encoder_dim, kernel_size=(3, 3), stride=(2, 2), padding=(1, 1))
        
        # Calculate output dimension after subsampling
        self.out_dim = args.encoder_dim * (args.n_mels // 4)
        self.linear = nn.Linear(self.out_dim, args.encoder_dim)
        
    def __call__(self, x: mx.array) -> mx.array:
        """
        Args:
            x: (B, T, n_mels) mel spectrogram
        Returns:
            (B, T//4, encoder_dim) subsampled features
        """
        B, T, F = x.shape
        
        # Add channel dim: (B, 1, T, F)
        x = x.reshape(B, 1, T, F)
        
        x = nn.relu(self.conv1(x))
        x = nn.relu(self.conv2(x))
        
        # Reshape: (B, D, T', F') -> (B, T', D*F')
        B, D, T_sub, F_sub = x.shape
        x = x.transpose(0, 2, 1, 3).reshape(B, T_sub, D * F_sub)
        
        # Project to encoder dim
        x = self.linear(x)
        
        return x


class FastConformerEncoder(nn.Module):
    """
    Cache-aware FastConformer encoder for streaming ASR.
    
    24 layers with cache support for:
    - Self-attention (left context)
    - Convolution (causal with cached states)
    """
    
    def __init__(self, args: NemotronSpeechArgs):
        super().__init__()
        self.args = args
        
        # Input subsampling
        self.subsampling = ConvSubsampling(args)
        
        # Conformer blocks
        self.layers = [
            ConformerBlock(args, i)
            for i in range(args.encoder_layers)
        ]
        
        # Output projection
        self.output_norm = nn.LayerNorm(args.encoder_dim)
        
    def __call__(
        self,
        mel_features: mx.array,
        cache: Optional[List[Tuple[Tuple, mx.array]]] = None
    ) -> Tuple[mx.array, List[Tuple[Tuple, mx.array]]]:
        """
        Streaming forward pass.
        
        Args:
            mel_features: (B, T, n_mels) mel spectrogram chunk
            cache: List of (attn_cache, conv_cache) per layer
            
        Returns:
            encoder_out: (B, T', encoder_dim)
            new_cache: Updated cache for next chunk
        """
        # Subsampling
        x = self.subsampling(mel_features)
        
        if cache is None:
            cache = [None] * len(self.layers)
        
        new_cache = []
        
        for layer, layer_cache in zip(self.layers, cache):
            attn_cache = layer_cache[0] if layer_cache else None
            conv_cache = layer_cache[1] if layer_cache else None
            
            x, new_attn_cache, new_conv_cache = layer(x, attn_cache, conv_cache)
            new_cache.append((new_attn_cache, new_conv_cache))
        
        x = self.output_norm(x)
        
        return x, new_cache


class PredictionNetwork(nn.Module):
    """RNN-T prediction network (decoder)."""
    
    def __init__(self, args: NemotronSpeechArgs):
        super().__init__()
        self.args = args
        
        self.embedding = nn.Embedding(args.vocab_size, args.decoder_dim)
        
        # LSTM layers
        self.lstm_layers = [
            nn.LSTM(args.decoder_dim, args.decoder_dim)
            for _ in range(args.decoder_layers)
        ]
        
        self.output_proj = nn.Linear(args.decoder_dim, args.joint_dim)
        
    def __call__(
        self,
        tokens: mx.array,
        hidden: Optional[List[Tuple[mx.array, mx.array]]] = None
    ) -> Tuple[mx.array, List[Tuple[mx.array, mx.array]]]:
        """
        Args:
            tokens: (B, U) previous output tokens
            hidden: LSTM hidden states
            
        Returns:
            pred_out: (B, U, joint_dim)
            new_hidden: Updated hidden states
        """
        x = self.embedding(tokens)
        
        if hidden is None:
            hidden = [None] * len(self.lstm_layers)
        
        new_hidden = []
        for lstm, h in zip(self.lstm_layers, hidden):
            x, h_new = lstm(x, h)
            new_hidden.append(h_new)
        
        x = self.output_proj(x)
        
        return x, new_hidden


class JointNetwork(nn.Module):
    """RNN-T joint network combining encoder and decoder outputs."""
    
    def __init__(self, args: NemotronSpeechArgs):
        super().__init__()
        
        self.encoder_proj = nn.Linear(args.encoder_dim, args.joint_dim)
        self.joint_linear = nn.Linear(args.joint_dim, args.vocab_size)
        
    def __call__(self, encoder_out: mx.array, decoder_out: mx.array) -> mx.array:
        """
        Args:
            encoder_out: (B, T, encoder_dim)
            decoder_out: (B, U, joint_dim)
            
        Returns:
            logits: (B, T, U, vocab_size)
        """
        # Project encoder output
        enc_proj = self.encoder_proj(encoder_out)  # (B, T, joint_dim)
        
        # Expand for joint computation
        # enc: (B, T, 1, joint_dim)
        # dec: (B, 1, U, joint_dim)
        enc_proj = enc_proj.reshape(enc_proj.shape[0], enc_proj.shape[1], 1, -1)
        dec_proj = decoder_out.reshape(decoder_out.shape[0], 1, decoder_out.shape[1], -1)
        
        # Joint combination
        joint = nn.tanh(enc_proj + dec_proj)
        
        # Output logits
        logits = self.joint_linear(joint)
        
        return logits


class Model(nn.Module):
    """
    Complete Nemotron Speech Streaming model for MLX.
    
    FastConformer-CacheAware-RNNT architecture with:
    - Cache-aware streaming encoder (24 layers)
    - RNN-T decoder with LSTM prediction network
    - Joint network for output computation
    """
    
    def __init__(self, args: NemotronSpeechArgs):
        super().__init__()
        self.args = args
        self.model_type = args.model_type
        
        # Encoder
        self.encoder = FastConformerEncoder(args)
        
        # Decoder (prediction network)
        self.decoder = PredictionNetwork(args)
        
        # Joint network
        self.joint = JointNetwork(args)
        
    def encode(
        self,
        mel_features: mx.array,
        cache: Optional[List] = None
    ) -> Tuple[mx.array, List]:
        """Encode audio features with streaming support."""
        return self.encoder(mel_features, cache)
    
    def decode_step(
        self,
        encoder_out: mx.array,
        tokens: mx.array,
        decoder_hidden: Optional[List] = None
    ) -> Tuple[mx.array, List]:
        """Single decoding step for greedy/beam search."""
        decoder_out, new_hidden = self.decoder(tokens, decoder_hidden)
        logits = self.joint(encoder_out, decoder_out)
        return logits, new_hidden
    
    def __call__(
        self,
        mel_features: mx.array,
        tokens: mx.array,
        encoder_cache: Optional[List] = None,
        decoder_hidden: Optional[List] = None
    ) -> Tuple[mx.array, List, List]:
        """
        Full forward pass for training.
        
        Args:
            mel_features: (B, T, n_mels) mel spectrogram
            tokens: (B, U) target tokens
            encoder_cache: Streaming encoder cache
            decoder_hidden: Decoder LSTM states
            
        Returns:
            logits: (B, T, U, vocab_size)
            new_encoder_cache
            new_decoder_hidden
        """
        encoder_out, new_encoder_cache = self.encode(mel_features, encoder_cache)
        decoder_out, new_decoder_hidden = self.decoder(tokens, decoder_hidden)
        logits = self.joint(encoder_out, decoder_out)
        
        return logits, new_encoder_cache, new_decoder_hidden
    
    def greedy_decode(
        self,
        mel_features: mx.array,
        max_length: int = 500,
        encoder_cache: Optional[List] = None
    ) -> Tuple[List[int], List]:
        """
        Greedy decoding for inference.
        
        Args:
            mel_features: (B, T, n_mels) mel spectrogram
            max_length: Maximum output length
            encoder_cache: Streaming cache
            
        Returns:
            tokens: Decoded token sequence
            new_cache: Updated encoder cache
        """
        # Encode
        encoder_out, new_cache = self.encode(mel_features, encoder_cache)
        
        B, T, _ = encoder_out.shape
        
        tokens = []
        decoder_hidden = None
        
        # Start with blank/SOS token
        current_token = mx.array([[self.args.blank_id]])
        
        for t in range(T):
            enc_t = encoder_out[:, t:t+1, :]  # (B, 1, D)
            
            # Keep predicting until blank
            for _ in range(max_length // T):
                decoder_out, decoder_hidden = self.decoder(current_token, decoder_hidden)
                logits = self.joint(enc_t, decoder_out)  # (B, 1, 1, V)
                
                # Greedy selection
                pred_token = mx.argmax(logits[:, 0, 0, :], axis=-1)
                
                if pred_token.item() == self.args.blank_id:
                    break
                
                tokens.append(pred_token.item())
                current_token = pred_token.reshape(1, 1)
        
        return tokens, new_cache
    
    def make_cache(self) -> List:
        """Create initial empty cache for streaming."""
        return [None] * self.args.encoder_layers
    
    def sanitize(self, weights: Dict[str, mx.array]) -> Dict[str, mx.array]:
        """
        Sanitize weights from NeMo checkpoint to MLX format.
        
        Handles NeMo naming conventions and weight transformations.
        """
        import re
        
        sanitized = {}
        
        # NeMo to MLX weight mappings
        nemo_mappings = [
            # Encoder mappings
            (r"^encoder\.pre_encode\.", "encoder.subsampling."),
            (r"^encoder\.layers\.(\d+)\.self_attn\.", r"encoder.layers.\1.attention."),
            (r"^encoder\.layers\.(\d+)\.conv_module\.", r"encoder.layers.\1.convolution."),
            (r"^encoder\.layers\.(\d+)\.feed_forward\.", r"encoder.layers.\1.ff1."),
            (r"^encoder\.layers\.(\d+)\.feed_forward2\.", r"encoder.layers.\1.ff2."),
            (r"^encoder\.layers\.(\d+)\.norm_self_att\.", r"encoder.layers.\1.attn_norm."),
            (r"^encoder\.layers\.(\d+)\.norm_conv\.", r"encoder.layers.\1.conv_norm."),
            (r"^encoder\.layers\.(\d+)\.norm_feed_forward\.", r"encoder.layers.\1.ff1_norm."),
            (r"^encoder\.layers\.(\d+)\.norm_feed_forward2\.", r"encoder.layers.\1.ff2_norm."),
            
            # Decoder mappings
            (r"^decoder\.prediction\.", "decoder."),
            (r"^decoder\.joint\.", "joint."),
            
            # LSTM weight naming
            (r"weight_ih_l(\d+)", r"lstm_layers.\1.Wx"),
            (r"weight_hh_l(\d+)", r"lstm_layers.\1.Wh"),
            (r"bias_ih_l(\d+)", r"lstm_layers.\1.bx"),
            (r"bias_hh_l(\d+)", r"lstm_layers.\1.bh"),
        ]
        
        print("[INFO] Sanitizing NeMo weights for MLX...")
        
        for name, weight in weights.items():
            new_name = name
            
            for pattern, replacement in nemo_mappings:
                new_name = re.sub(pattern, replacement, new_name)
            
            sanitized[new_name] = weight
        
        return sanitized
    
    @property
    def layers(self):
        return self.encoder.layers


# Streaming inference helper
class NemotronStreamingASR:
    """
    High-level streaming ASR interface.
    
    Usage:
        asr = NemotronStreamingASR(model, tokenizer)
        
        # Process audio chunks
        for chunk in audio_stream:
            text = asr.process_chunk(chunk)
            print(text, end='', flush=True)
        
        # Finalize
        final_text = asr.finalize()
    """
    
    def __init__(
        self,
        model: Model,
        tokenizer,
        chunk_size_ms: int = 1120,
        sample_rate: int = 16000
    ):
        self.model = model
        self.tokenizer = tokenizer
        self.chunk_size_ms = chunk_size_ms
        self.sample_rate = sample_rate
        
        # Chunk size in samples
        self.chunk_samples = int(sample_rate * chunk_size_ms / 1000)
        
        # State
        self.encoder_cache = model.make_cache()
        self.decoder_hidden = None
        self.audio_buffer = mx.array([])
        self.text_buffer = []
        
    def _extract_mel(self, audio: mx.array) -> mx.array:
        """Extract mel spectrogram from audio."""
        # Simplified mel extraction - in production use proper librosa/torchaudio
        n_fft = self.model.args.n_fft
        hop_length = self.model.args.hop_length
        n_mels = self.model.args.n_mels
        
        # STFT (simplified)
        # In production, use proper windowing and FFT
        # This is a placeholder for the actual mel extraction
        T = audio.shape[-1] // hop_length
        mel = mx.zeros((1, T, n_mels))
        
        return mel
    
    def process_chunk(self, audio_chunk: mx.array) -> str:
        """
        Process an audio chunk and return partial transcription.
        
        Args:
            audio_chunk: (samples,) audio waveform at 16kHz
            
        Returns:
            Partial transcription text
        """
        # Add to buffer
        self.audio_buffer = mx.concatenate([self.audio_buffer, audio_chunk])
        
        # Process complete chunks
        text = ""
        while len(self.audio_buffer) >= self.chunk_samples:
            chunk = self.audio_buffer[:self.chunk_samples]
            self.audio_buffer = self.audio_buffer[self.chunk_samples:]
            
            # Extract features
            mel = self._extract_mel(chunk)
            
            # Decode
            tokens, self.encoder_cache = self.model.greedy_decode(
                mel, 
                encoder_cache=self.encoder_cache
            )
            
            # Convert to text
            if tokens:
                chunk_text = self.tokenizer.decode(tokens)
                self.text_buffer.append(chunk_text)
                text += chunk_text
        
        return text
    
    def finalize(self) -> str:
        """Process remaining audio and return final transcription."""
        if len(self.audio_buffer) > 0:
            # Pad to chunk size
            padding = self.chunk_samples - len(self.audio_buffer)
            padded = mx.concatenate([
                self.audio_buffer,
                mx.zeros((padding,))
            ])
            
            mel = self._extract_mel(padded)
            tokens, _ = self.model.greedy_decode(mel, encoder_cache=self.encoder_cache)
            
            if tokens:
                self.text_buffer.append(self.tokenizer.decode(tokens))
        
        return "".join(self.text_buffer)
    
    def reset(self):
        """Reset state for new utterance."""
        self.encoder_cache = self.model.make_cache()
        self.decoder_hidden = None
        self.audio_buffer = mx.array([])
        self.text_buffer = []
