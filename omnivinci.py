# Copyright © 2025 Implementation based on NVIDIA OmniVinci
# MLX implementation following Apple MLX conventions

from dataclasses import dataclass
from typing import Optional, Tuple, List, Dict
import re

import mlx.core as mx
import mlx.nn as nn

from .base import BaseModelArgs, create_attention_mask, scaled_dot_product_attention
from .cache import KVCache


@dataclass
class OmniVinciModelArgs(BaseModelArgs):
    """Configuration for OmniVinci model."""

    model_type: str = "omnivinci"
    
    # LLM backbone parameters (Qwen2-based defaults)
    hidden_size: int = 3584
    head_dim: int = 128
    num_hidden_layers: int = 28
    intermediate_size: int = 18944
    num_attention_heads: int = 28
    num_key_value_heads: int = 4
    rope_theta: float = 1000000.0
    vocab_size: int = 151661
    layer_norm_eps: float = 1e-06
    rms_norm_eps: float = 1e-06
    attention_bias: bool = True
    layer_norm_bias: bool = False
    tie_word_embeddings: bool = False
    
    # Vision encoder parameters
    vision_hidden_size: int = 1024
    vision_num_layers: int = 24
    vision_num_heads: int = 16
    vision_patch_size: int = 14
    vision_image_size: int = 336
    num_vision_tokens: int = 576  # (336/14)^2
    
    # Audio encoder parameters
    audio_hidden_size: int = 1024
    audio_num_layers: int = 12
    audio_num_heads: int = 16
    audio_encoder_dim: int = 768
    audio_sampling_rate: int = 16000
    num_audio_tokens: int = 1000  # Max audio tokens per chunk
    
    # OmniAlignNet parameters
    omni_align_hidden_dim: int = 2048
    omni_align_num_layers: int = 2
    
    # Temporal Embedding Grouping parameters
    temporal_group_size: int = 8
    max_temporal_groups: int = 64
    
    # Constrained Rotary Time Embedding parameters
    time_embedding_dim: int = 128
    max_time_position: int = 3600
    
    # Projection dimensions
    vision_projection_dim: int = 3584
    audio_projection_dim: int = 3584

    @classmethod
    def from_dict(cls, params):
        # Get field names from dataclass
        field_names = {f.name for f in cls.__dataclass_fields__.values()}
        return cls(
            **{
                k: v
                for k, v in params.items()
                if k in field_names
            }
        )


ModelArgs = OmniVinciModelArgs


class VisionEncoder(nn.Module):
    """Vision encoder using ViT-style architecture."""
    
    def __init__(self, args: OmniVinciModelArgs):
        super().__init__()
        self.args = args
        
        # Patch embedding
        self.patch_embedding = nn.Conv2d(
            in_channels=3,
            out_channels=args.vision_hidden_size,
            kernel_size=args.vision_patch_size,
            stride=args.vision_patch_size,
            bias=True
        )
        
        # Position embedding
        num_patches = (args.vision_image_size // args.vision_patch_size) ** 2
        self.position_embedding = nn.Embedding(num_patches, args.vision_hidden_size)    
        
        # Transformer blocks
        self.layers = [
            VisionTransformerBlock(args)
            for _ in range(args.vision_num_layers)
        ]
        
        self.norm = nn.LayerNorm(args.vision_hidden_size, eps=args.layer_norm_eps)
        
    def __call__(self, images: mx.array) -> mx.array:
        """
        Args:
            images: (B, C, H, W) tensor of images
        Returns:
            (B, num_patches, hidden_size) tensor of vision features
        """
        B = images.shape[0]
        
        # Patch embedding
        x = self.patch_embedding(images)
        x = x.reshape(B, self.args.vision_hidden_size, -1)
        x = x.transpose(0, 2, 1)
        
        # Add position embedding
        positions = mx.arange(x.shape[1])
        x = x + self.position_embedding(positions)
        
        # Apply transformer blocks
        for layer in self.layers:
            x = layer(x)
            
        return self.norm(x)


class VisionTransformerBlock(nn.Module):
    """Transformer block for vision encoder."""
    
    def __init__(self, args: OmniVinciModelArgs):
        super().__init__()
        self.args = args
        
        self.attention = nn.MultiHeadAttention(
            args.vision_hidden_size,
            args.vision_num_heads,
            bias=True
        )
        self.mlp = nn.Sequential(
            nn.Linear(args.vision_hidden_size, args.vision_hidden_size * 4),
            nn.GELU(),
            nn.Linear(args.vision_hidden_size * 4, args.vision_hidden_size)
        )
        self.norm1 = nn.LayerNorm(args.vision_hidden_size, eps=args.layer_norm_eps)
        self.norm2 = nn.LayerNorm(args.vision_hidden_size, eps=args.layer_norm_eps)
        
    def __call__(self, x: mx.array) -> mx.array:
        x = x + self.attention(self.norm1(x), self.norm1(x), self.norm1(x))
        x = x + self.mlp(self.norm2(x))
        return x


class AudioEncoder(nn.Module):
    """Audio encoder using transformer architecture."""
    
    def __init__(self, args: OmniVinciModelArgs):
        super().__init__()
        self.args = args
        
        # Audio feature extraction
        self.feature_extractor = nn.Sequential(
            nn.Conv1d(1, args.audio_encoder_dim // 4, kernel_size=10, stride=5),
            nn.GELU(),
            nn.Conv1d(args.audio_encoder_dim // 4, args.audio_encoder_dim // 2, kernel_size=8, stride=4),
            nn.GELU(),
            nn.Conv1d(args.audio_encoder_dim // 2, args.audio_encoder_dim, kernel_size=4, stride=2),
            nn.GELU()
        )
        
        # Projection to hidden size
        self.projection = nn.Linear(args.audio_encoder_dim, args.audio_hidden_size)
        
        # Position embedding
        self.position_embedding = nn.Embedding(args.num_audio_tokens, args.audio_hidden_size)
        
        # Transformer blocks
        self.layers = [
            AudioTransformerBlock(args)
            for _ in range(args.audio_num_layers)
        ]
        
        self.norm = nn.LayerNorm(args.audio_hidden_size, eps=args.layer_norm_eps)
        
    def __call__(self, audio: mx.array) -> mx.array:
        B = audio.shape[0]
        
        # Extract features
        audio = audio.reshape(B, 1, -1)
        x = self.feature_extractor(audio)
        x = x.transpose(0, 2, 1)
        
        # Project to hidden size
        x = self.projection(x)
        
        # Add position embedding
        seq_len = min(x.shape[1], self.args.num_audio_tokens)
        x = x[:, :seq_len, :]
        positions = mx.arange(seq_len)
        x = x + self.position_embedding(positions)
        
        # Apply transformer blocks
        for layer in self.layers:
            x = layer(x)
            
        return self.norm(x)


class AudioTransformerBlock(nn.Module):
    """Transformer block for audio encoder."""
    
    def __init__(self, args: OmniVinciModelArgs):
        super().__init__()
        self.args = args
        
        self.attention = nn.MultiHeadAttention(
            args.audio_hidden_size,
            args.audio_num_heads,
            bias=True
        )
        self.mlp = nn.Sequential(
            nn.Linear(args.audio_hidden_size, args.audio_hidden_size * 4),
            nn.GELU(),
            nn.Linear(args.audio_hidden_size * 4, args.audio_hidden_size)
        )
        self.norm1 = nn.LayerNorm(args.audio_hidden_size, eps=args.layer_norm_eps)
        self.norm2 = nn.LayerNorm(args.audio_hidden_size, eps=args.layer_norm_eps)
        
    def __call__(self, x: mx.array) -> mx.array:
        x = x + self.attention(self.norm1(x), self.norm1(x), self.norm1(x))
        x = x + self.mlp(self.norm2(x))
        return x


class OmniAlignNet(nn.Module):
    """
    OmniAlignNet: Aligns vision and audio embeddings in a shared omni-modal space.
    """
    
    def __init__(self, args: OmniVinciModelArgs):
        super().__init__()
        self.args = args
        
        self.vision_proj = nn.Linear(args.vision_hidden_size, args.omni_align_hidden_dim)
        self.audio_proj = nn.Linear(args.audio_hidden_size, args.omni_align_hidden_dim)
        
        self.alignment_layers = [
            CrossModalAlignmentLayer(args)
            for _ in range(args.omni_align_num_layers)
        ]
        
        self.norm = nn.LayerNorm(args.omni_align_hidden_dim, eps=args.layer_norm_eps)
        
    def __call__(
        self,
        vision_features: mx.array,
        audio_features: mx.array
    ) -> Tuple[mx.array, mx.array]:
        vision_emb = self.vision_proj(vision_features)
        audio_emb = self.audio_proj(audio_features)
        
        for layer in self.alignment_layers:
            vision_emb, audio_emb = layer(vision_emb, audio_emb)
        
        vision_emb = self.norm(vision_emb)
        audio_emb = self.norm(audio_emb)
        
        return vision_emb, audio_emb


class CrossModalAlignmentLayer(nn.Module):
    """Cross-modal attention layer for aligning vision and audio."""
    
    def __init__(self, args: OmniVinciModelArgs):
        super().__init__()
        self.args = args
        dim = args.omni_align_hidden_dim
        
        self.vision_cross_attn = nn.MultiHeadAttention(dim, 8, bias=True)
        self.vision_norm = nn.LayerNorm(dim, eps=args.layer_norm_eps)
        
        self.audio_cross_attn = nn.MultiHeadAttention(dim, 8, bias=True)
        self.audio_norm = nn.LayerNorm(dim, eps=args.layer_norm_eps)
        
        self.vision_mlp = nn.Sequential(
            nn.Linear(dim, dim * 4),
            nn.GELU(),
            nn.Linear(dim * 4, dim)
        )
        self.audio_mlp = nn.Sequential(
            nn.Linear(dim, dim * 4),
            nn.GELU(),
            nn.Linear(dim * 4, dim)
        )
        
        self.vision_mlp_norm = nn.LayerNorm(dim, eps=args.layer_norm_eps)
        self.audio_mlp_norm = nn.LayerNorm(dim, eps=args.layer_norm_eps)
        
    def __call__(
        self,
        vision_emb: mx.array,
        audio_emb: mx.array
    ) -> Tuple[mx.array, mx.array]:
        vision_out = self.vision_cross_attn(
            self.vision_norm(vision_emb),
            self.vision_norm(audio_emb),
            self.vision_norm(audio_emb)
        )
        vision_emb = vision_emb + vision_out
        vision_emb = vision_emb + self.vision_mlp(self.vision_mlp_norm(vision_emb))
        
        audio_out = self.audio_cross_attn(
            self.audio_norm(audio_emb),
            self.audio_norm(vision_emb),
            self.audio_norm(vision_emb)
        )
        audio_emb = audio_emb + audio_out
        audio_emb = audio_emb + self.audio_mlp(self.audio_mlp_norm(audio_emb))
        
        return vision_emb, audio_emb


class TemporalEmbeddingGrouping(nn.Module):
    """Temporal Embedding Grouping for vision and audio."""
    
    def __init__(self, args: OmniVinciModelArgs):
        super().__init__()
        self.args = args
        self.group_size = args.temporal_group_size
        
    def __call__(
        self,
        vision_emb: mx.array,
        audio_emb: mx.array,
        vision_timestamps: Optional[mx.array] = None,
        audio_timestamps: Optional[mx.array] = None
    ) -> mx.array:
        return mx.concatenate([vision_emb, audio_emb], axis=1)


class ConstrainedRotaryTimeEmbedding(nn.Module):
    """Constrained Rotary Time Embedding."""
    
    def __init__(self, args: OmniVinciModelArgs):
        super().__init__()
        self.args = args
        self.dim = args.time_embedding_dim
        
        inv_freq = 1.0 / (10000 ** (mx.arange(0, self.dim, 2).astype(mx.float32) / self.dim))
        self.inv_freq = inv_freq
        
    def __call__(self, embeddings: mx.array, timestamps: mx.array) -> mx.array:
        return embeddings


class Attention(nn.Module):
    """Standard multi-head attention for LLM backbone."""
    
    def __init__(self, args: OmniVinciModelArgs, layer_idx: int):
        super().__init__()
        self.args = args
        self.layer_idx = layer_idx

        dim = args.hidden_size
        self.n_heads = n_heads = args.num_attention_heads
        self.n_kv_heads = n_kv_heads = args.num_key_value_heads
        self.head_dim = head_dim = args.head_dim
        
        if (head_dim * n_heads) != dim:
            raise ValueError(
                f"hidden_size must be divisible by num_heads (got `hidden_size`: {dim}"
                f" and `num_heads`: {n_heads})."
            )
        self.scale = head_dim**-0.5

        attention_bias = args.attention_bias

        self.q_proj = nn.Linear(dim, n_heads * head_dim, bias=attention_bias)
        self.k_proj = nn.Linear(dim, n_kv_heads * head_dim, bias=attention_bias)
        self.v_proj = nn.Linear(dim, n_kv_heads * head_dim, bias=attention_bias)
        self.o_proj = nn.Linear(n_heads * head_dim, dim, bias=False)

        self.rope = nn.RoPE(head_dim, traditional=True, base=args.rope_theta)

    def __call__(
        self,
        x: mx.array,
        mask: Optional[mx.array] = None,
        cache: Optional[Tuple[mx.array, mx.array]] = None,
    ) -> mx.array:
        B, L, D = x.shape

        queries, keys, values = self.q_proj(x), self.k_proj(x), self.v_proj(x)

        queries = queries.reshape(B, L, self.n_heads, -1).transpose(0, 2, 1, 3)
        keys = keys.reshape(B, L, self.n_kv_heads, -1).transpose(0, 2, 1, 3)
        values = values.reshape(B, L, self.n_kv_heads, -1).transpose(0, 2, 1, 3)

        if cache is None:
            queries = self.rope(queries)
            keys = self.rope(keys)
        else:
            queries = self.rope(queries, offset=cache.offset)
            keys = self.rope(keys, offset=cache.offset)

        if cache is not None:
            keys, values = cache.update_and_fetch(keys, values)

        output = scaled_dot_product_attention(
            queries,
            keys,
            values,
            cache=cache,
            scale=self.scale,
            mask=mask,
        )
        output = output.transpose(0, 2, 1, 3).reshape(B, L, -1)
        return self.o_proj(output)


class MLP(nn.Module):
    """Feed-forward network for transformer blocks."""
    
    def __init__(self, dim, hidden_dim):
        super().__init__()
        self.gate_proj = nn.Linear(dim, hidden_dim, bias=False)
        self.up_proj = nn.Linear(dim, hidden_dim, bias=False)
        self.down_proj = nn.Linear(hidden_dim, dim, bias=False)

    def __call__(self, x):
        return self.down_proj(nn.silu(self.gate_proj(x)) * self.up_proj(x))


class TransformerBlock(nn.Module):
    """Transformer block for LLM backbone."""
    
    def __init__(self, args: OmniVinciModelArgs, layer_idx: int):
        super().__init__()
        self.hidden_size = args.hidden_size
        self.n_heads = args.num_attention_heads

        self.self_attn = Attention(args, layer_idx)
        self.mlp = MLP(args.hidden_size, args.intermediate_size)
        self.input_layernorm = nn.RMSNorm(args.hidden_size, eps=args.rms_norm_eps)
        self.post_attention_layernorm = nn.RMSNorm(args.hidden_size, eps=args.rms_norm_eps)

    def __call__(
        self,
        x: mx.array,
        mask: Optional[mx.array] = None,
        cache: Optional[Tuple[mx.array, mx.array]] = None,
    ) -> mx.array:
        h = self.input_layernorm(x)
        attn_h = self.self_attn(h, mask, cache)
        h = x + attn_h
        
        mlp_h = self.mlp(self.post_attention_layernorm(h))
        return h + mlp_h


class OmniVinciModel(nn.Module):
    """Main OmniVinci model combining all components."""
    
    def __init__(self, args: OmniVinciModelArgs):
        super().__init__()
        self.args = args
        self.vocab_size = args.vocab_size
        self.num_hidden_layers = args.num_hidden_layers
        
        # Modality encoders
        self.vision_encoder = VisionEncoder(args)
        self.audio_encoder = AudioEncoder(args)
        
        # OmniAlignNet for cross-modal alignment
        self.omni_align_net = OmniAlignNet(args)
        
        # Temporal grouping
        self.temporal_grouping = TemporalEmbeddingGrouping(args)
        
        # Constrained rotary time embedding
        self.time_embedding = ConstrainedRotaryTimeEmbedding(args)
        
        # Projection to LLM dimension
        self.vision_projection = nn.Linear(
            args.omni_align_hidden_dim,
            args.vision_projection_dim
        )
        self.audio_projection = nn.Linear(
            args.omni_align_hidden_dim,
            args.audio_projection_dim
        )
        
        # Text embeddings
        self.embed_tokens = nn.Embedding(args.vocab_size, args.hidden_size)
        
        # LLM backbone layers
        self.layers = [
            TransformerBlock(args=args, layer_idx=i)
            for i in range(args.num_hidden_layers)
        ]
        
        self.norm = nn.RMSNorm(args.hidden_size, eps=args.rms_norm_eps)

    def encode_vision(self, images: mx.array) -> mx.array:
        return self.vision_encoder(images)
    
    def encode_audio(self, audio: mx.array) -> mx.array:
        return self.audio_encoder(audio)
    
    def align_modalities(
        self,
        vision_features: Optional[mx.array] = None,
        audio_features: Optional[mx.array] = None,
        vision_timestamps: Optional[mx.array] = None,
        audio_timestamps: Optional[mx.array] = None
    ) -> mx.array:
        if vision_features is None and audio_features is None:
            raise ValueError("At least one of vision or audio features must be provided")
        
        if vision_features is None:
            B, A, _ = audio_features.shape
            vision_features = mx.zeros((B, 1, self.args.vision_hidden_size))
        if audio_features is None:
            B, V, _ = vision_features.shape
            audio_features = mx.zeros((B, 1, self.args.audio_hidden_size))
        
        vision_aligned, audio_aligned = self.omni_align_net(
            vision_features, audio_features
        )
        
        grouped_emb = self.temporal_grouping(
            vision_aligned,
            audio_aligned,
            vision_timestamps,
            audio_timestamps
        )
        
        return grouped_emb

    def __call__(
        self,
        input_ids: Optional[mx.array] = None,
        vision_inputs: Optional[mx.array] = None,
        audio_inputs: Optional[mx.array] = None,
        vision_timestamps: Optional[mx.array] = None,
        audio_timestamps: Optional[mx.array] = None,
        cache=None,
    ):
        embeddings_list = []
        
        if vision_inputs is not None or audio_inputs is not None:
            vision_features = None
            audio_features = None
            
            if vision_inputs is not None:
                vision_features = self.encode_vision(vision_inputs)
            if audio_inputs is not None:
                audio_features = self.encode_audio(audio_inputs)
            
            multimodal_emb = self.align_modalities(
                vision_features,
                audio_features,
                vision_timestamps,
                audio_timestamps
            )
            
            multimodal_emb = self.vision_projection(multimodal_emb)
            embeddings_list.append(multimodal_emb)
        
        if input_ids is not None:
            text_emb = self.embed_tokens(input_ids)
            embeddings_list.append(text_emb)
        
        if not embeddings_list:
            raise ValueError("No inputs provided")
        
        h = mx.concatenate(embeddings_list, axis=1)

        if cache is None:
            cache = [None] * len(self.layers)

        mask = create_attention_mask(h, cache[0])

        for layer, c in zip(self.layers, cache):
            h = layer(h, mask, c)

        return self.norm(h)


class Model(nn.Module):
    """Complete OmniVinci model with language modeling head."""
    
    def __init__(self, args: OmniVinciModelArgs):
        super().__init__()
        self.model_type = args.model_type
        self.model = OmniVinciModel(args)
        self.args = args

        if not args.tie_word_embeddings:
            self.lm_head = nn.Linear(args.hidden_size, args.vocab_size, bias=False)
        else:
            self.lm_head = None

    def __call__(
        self,
        input_ids: Optional[mx.array] = None,
        vision_inputs: Optional[mx.array] = None,
        audio_inputs: Optional[mx.array] = None,
        vision_timestamps: Optional[mx.array] = None,
        audio_timestamps: Optional[mx.array] = None,
        cache=None,
    ):
        out = self.model(
            input_ids=input_ids,
            vision_inputs=vision_inputs,
            audio_inputs=audio_inputs,
            vision_timestamps=vision_timestamps,
            audio_timestamps=audio_timestamps,
            cache=cache
        )
    
        if self.lm_head is not None:
            return self.lm_head(out)
        else:
            return self.model.embed_tokens.as_linear(out)

    def sanitize(self, weights: Dict[str, mx.array]) -> Dict[str, mx.array]:
        """
        Sanitize and remap weight names from HuggingFace/NVIDIA format to MLX format.
        
        This handles:
        1. Weight name remapping between HF and MLX conventions
        2. NVIDIA OmniVinci specific naming patterns
        3. Various multimodal encoder prefixes
        """
        sanitized = {}
        
        # Track what we find
        found_components = {
            'llm_backbone': False,
            'vision_encoder': False,
            'audio_encoder': False,
            'omni_align': False,
            'vision_projection': False,
            'audio_projection': False,
            'lm_head': False,
            'embed_tokens': False,
        }
        
        # NVIDIA OmniVinci weight name mappings
        nvidia_mappings = [
            # Vision encoder - NVIDIA specific
            (r"^vision_tower\.vision_model\.", "model.vision_encoder."),
            (r"^vision_tower\.vision_tower\.", "model.vision_encoder."),
            (r"^vision_tower\.", "model.vision_encoder."),
            (r"^vision_model\.", "model.vision_encoder."),
            (r"^image_encoder\.", "model.vision_encoder."),
            (r"^visual\.", "model.vision_encoder."),
            (r"^vit\.", "model.vision_encoder."),
            (r"^siglip\.", "model.vision_encoder."),
            (r"^clip_vision_model\.", "model.vision_encoder."),
            
            # Audio encoder - NVIDIA specific
            (r"^audio_tower\.audio_model\.", "model.audio_encoder."),
            (r"^audio_tower\.", "model.audio_encoder."),
            (r"^audio_model\.", "model.audio_encoder."),
            (r"^speech_encoder\.", "model.audio_encoder."),
            (r"^whisper\.encoder\.", "model.audio_encoder."),
            (r"^whisper\.", "model.audio_encoder."),
            
            # Projector/connector mappings
            (r"^mm_projector\.", "model.vision_projection."),
            (r"^multi_modal_projector\.linear_1\.", "model.vision_projection."),
            (r"^multi_modal_projector\.linear_2\.", "model.audio_projection."),
            (r"^multi_modal_projector\.", "model.vision_projection."),
            (r"^vision_proj\.", "model.vision_projection."),
            (r"^audio_proj\.", "model.audio_projection."),
            (r"^connector\.", "model.vision_projection."),
            
            # OmniAlign mappings
            (r"^omni_align_net\.", "model.omni_align_net."),
            (r"^omni_align\.", "model.omni_align_net."),
            (r"^cross_modal_align\.", "model.omni_align_net."),
            (r"^alignment_network\.", "model.omni_align_net."),
            
            # LLM backbone - strip common wrappers
            (r"^language_model\.model\.", "model."),
            (r"^language_model\.", ""),
            (r"^llm\.model\.", "model."),
            (r"^llm\.", ""),
            (r"^qwen2\.", ""),
            (r"^transformer\.", "model."),
            (r"^base_model\.model\.", "model."),
            (r"^base_model\.", ""),
        ]
        
        print("[INFO] Sanitizing weights...")
        
        for name, weight in weights.items():
            new_name = name
            
            # Apply NVIDIA/HF to MLX mappings
            for pattern, replacement in nvidia_mappings:
                if re.match(pattern, new_name):
                    new_name = re.sub(pattern, replacement, new_name)
                    break
            
            # Track found components
            if "model.layers" in new_name:
                found_components['llm_backbone'] = True
            if "model.vision_encoder" in new_name:
                found_components['vision_encoder'] = True
            if "model.audio_encoder" in new_name:
                found_components['audio_encoder'] = True
            if "model.omni_align" in new_name:
                found_components['omni_align'] = True
            if "model.vision_projection" in new_name or "vision_projection" in new_name:
                found_components['vision_projection'] = True
            if "model.audio_projection" in new_name or "audio_projection" in new_name:
                found_components['audio_projection'] = True
            if "lm_head" in new_name:
                found_components['lm_head'] = True
            if "embed_tokens" in new_name:
                found_components['embed_tokens'] = True
                
            sanitized[new_name] = weight
        
        # Report findings
        print("[INFO] Weight components found after sanitization:")
        for component, found in found_components.items():
            status = "✓" if found else "✗"
            print(f"  {status} {component}")
        
        # Warn about missing multimodal components
        if not found_components['vision_encoder']:
            print("[WARNING] No vision encoder weights found!")
            print("  The model may need separate vision tower weights.")
            print("  Use --vision-tower <path> if weights are in a separate directory.")
        
        if not found_components['audio_encoder']:
            print("[WARNING] No audio encoder weights found!")
            print("  The model may need separate audio tower weights.")
            print("  Use --audio-tower <path> if weights are in a separate directory.")
        
        if not found_components['omni_align']:
            print("[WARNING] No OmniAlign weights found - using random initialization.")
            
        return sanitized

    def make_cache(self):
        """Create KV cache for generation."""
        return [KVCache() for _ in range(self.args.num_hidden_layers)]

    @property
    def layers(self):
        return self.model.layers
    
    def encode_vision(self, images: mx.array) -> mx.array:
        """Convenience method to encode vision."""
        return self.model.encode_vision(images)
    
    def encode_audio(self, audio: mx.array) -> mx.array:
        """Convenience method to encode audio."""
        return self.model.encode_audio(audio)
