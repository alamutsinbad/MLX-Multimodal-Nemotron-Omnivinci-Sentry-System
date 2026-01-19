# Copyright © 2023-2024 Apple Inc.

import argparse
import glob
import json
import re
from pathlib import Path
from typing import Callable, Dict, List, Optional, Union

import mlx.core as mx
import mlx.nn as nn
from mlx.utils import tree_map_with_path

from .utils import (
    dequantize_model,
    load,
    quantize_model,
    save,
    upload_to_hub,
    is_multimodal_model,
    load_config,
    _download,
    _discover_weight_files,
    _remap_weight_names,
    _load_pytorch_weights,
)


def mixed_quant_predicate_builder(
    recipe: str, model: nn.Module, group_size: int = 64
) -> Callable[[str, nn.Module, dict], Union[bool, dict]]:
    high_bits = 6

    if recipe == "mixed_2_6":
        low_bits = 2
    elif recipe == "mixed_3_4":
        low_bits = 3
        high_bits = 4
    elif recipe == "mixed_3_6":
        low_bits = 3
    elif recipe == "mixed_4_6":
        low_bits = 4
    else:
        raise ValueError(f"Invalid quant recipe {recipe}")

    down_keys = [k for k, _ in model.named_modules() if "down_proj" in k]
    if len(down_keys) == 0:
        raise ValueError("Model does not have expected keys for mixed quant.")

    # Look for the layer index location in the path:
    for layer_location, k in enumerate(down_keys[0].split(".")):
        if k.isdigit():
            break
    num_layers = len(model.layers)

    def mixed_quant_predicate(
        path: str,
        module: nn.Module,
    ) -> Union[bool, dict]:
        """Implements mixed quantization predicates."""
        index = (
            int(path.split(".")[layer_location])
            if len(path.split(".")) > layer_location
            else 0
        )
        use_more_bits = (
            index < num_layers // 8
            or index >= 7 * num_layers // 8
            or (index - num_layers // 8) % 3 == 2
        )
        if (
            "v_proj" in path or "v_a_proj" in path or "v_b_proj" in path
        ) and use_more_bits:
            return {"group_size": group_size, "bits": high_bits}
        if "down_proj" in path and use_more_bits:
            return {"group_size": group_size, "bits": high_bits}
        if "lm_head" in path:
            return {"group_size": group_size, "bits": high_bits}

        return {"group_size": group_size, "bits": low_bits}

    return mixed_quant_predicate


def multimodal_quant_predicate_builder(
    base_predicate: Optional[Callable] = None,
    group_size: int = 64,
    bits: int = 4,
    quantize_vision: bool = True,
    quantize_audio: bool = True,
    vision_bits: Optional[int] = None,
    audio_bits: Optional[int] = None,
) -> Callable[[str, nn.Module], Union[bool, dict]]:
    """
    Build a quantization predicate for multimodal models.

    Allows separate control over quantization of vision/audio encoders vs LLM backbone.
    """

    def multimodal_predicate(path: str, module: nn.Module) -> Union[bool, dict]:
        # Check if this is a vision encoder layer
        is_vision = any(x in path for x in ["vision_encoder", "vision_tower", "image_encoder", "visual"])
        # Check if this is an audio encoder layer
        is_audio = any(x in path for x in ["audio_encoder", "audio_tower", "speech_encoder", "whisper"])
        # Check if this is a projector layer
        is_projector = any(x in path for x in ["projection", "projector", "omni_align", "connector"])

        if is_vision:
            if not quantize_vision or vision_bits is None:
                return False
            return {"group_size": group_size, "bits": vision_bits}

        if is_audio:
            if not quantize_audio or audio_bits is None:
                return False
            return {"group_size": group_size, "bits": audio_bits}

        if is_projector:
            # Usually keep projectors at higher precision
            return {"group_size": group_size, "bits": max(bits, 6)}

        # For LLM backbone, use base predicate or default
        if base_predicate is not None:
            return base_predicate(path, module)

        return {"group_size": group_size, "bits": bits}

    return multimodal_predicate


def inspect_weights(model_path: Path) -> Dict[str, any]:
    """
    Inspect all weight files in a model directory and report what's available.
    
    Returns a dict with information about discovered weights.
    """
    discovered = _discover_weight_files(model_path)
    
    all_weights = {}
    weight_info = {
        'files': discovered,
        'total_params': 0,
        'categories': {
            'llm_backbone': [],
            'vision_encoder': [],
            'audio_encoder': [],
            'projector': [],
            'omni_align': [],
            'embeddings': [],
            'other': []
        }
    }
    
    # Load all weights
    all_files = (
        discovered['main'] + 
        discovered['vision'] + 
        discovered['audio'] + 
        discovered['projector'] + 
        discovered['other']
    )
    
    for wf in all_files:
        try:
            if str(wf).endswith('.safetensors'):
                weights = mx.load(str(wf))
            else:
                weights = _load_pytorch_weights(str(wf))
            all_weights.update(weights)
        except Exception as e:
            print(f"[WARNING] Could not load {wf}: {e}")
    
    # Categorize weights
    for name in all_weights.keys():
        weight_info['total_params'] += 1
        
        if any(x in name for x in ['vision_encoder', 'vision_tower', 'vision_model', 'visual', 'vit', 'clip']):
            weight_info['categories']['vision_encoder'].append(name)
        elif any(x in name for x in ['audio_encoder', 'audio_tower', 'audio_model', 'whisper', 'speech']):
            weight_info['categories']['audio_encoder'].append(name)
        elif any(x in name for x in ['projection', 'projector', 'connector', 'mm_proj']):
            weight_info['categories']['projector'].append(name)
        elif any(x in name for x in ['omni_align', 'cross_modal', 'alignment']):
            weight_info['categories']['omni_align'].append(name)
        elif any(x in name for x in ['embed_tokens', 'wte', 'word_embedding']):
            weight_info['categories']['embeddings'].append(name)
        elif any(x in name for x in ['layers.', 'blocks.', 'h.', 'transformer.']):
            weight_info['categories']['llm_backbone'].append(name)
        else:
            weight_info['categories']['other'].append(name)
    
    return weight_info


QUANT_RECIPES = ["mixed_2_6", "mixed_3_4", "mixed_3_6", "mixed_4_6"]
MODEL_CONVERSION_DTYPES = ["float16", "bfloat16", "float32"]


def convert(
    hf_path: str,
    mlx_path: str = "mlx_model",
    quantize: bool = False,
    q_group_size: int = 64,
    q_bits: int = 4,
    q_mode: str = "affine",
    dtype: Optional[str] = None,
    upload_repo: str = None,
    revision: Optional[str] = None,
    dequantize: bool = False,
    quant_predicate: Optional[
        Union[Callable[[str, nn.Module, dict], Union[bool, dict]], str]
    ] = None,
    trust_remote_code: bool = False,
    vision_tower_path: Optional[str] = None,
    audio_tower_path: Optional[str] = None,
    projector_path: Optional[str] = None,
    quantize_vision: bool = True,
    quantize_audio: bool = True,
    vision_bits: Optional[int] = None,
    audio_bits: Optional[int] = None,
    inspect_only: bool = False,
):
    """
    Convert a HuggingFace model to MLX format.
    
    Args:
        hf_path: Path to HuggingFace model (local or hub)
        mlx_path: Output path for MLX model
        quantize: Whether to quantize the model
        q_group_size: Quantization group size
        q_bits: Quantization bits
        q_mode: Quantization mode
        dtype: Data type for non-quantized params
        upload_repo: HuggingFace repo to upload to
        revision: Model revision
        dequantize: Whether to dequantize
        quant_predicate: Custom quantization predicate
        trust_remote_code: Trust remote code for tokenizer
        vision_tower_path: Path to separate vision tower
        audio_tower_path: Path to separate audio tower
        projector_path: Path to separate projector
        quantize_vision: Whether to quantize vision encoder
        quantize_audio: Whether to quantize audio encoder
        vision_bits: Bits for vision encoder
        audio_bits: Bits for audio encoder
        inspect_only: Only inspect weights, don't convert
    """
    if isinstance(mlx_path, str):
        mlx_path = Path(mlx_path)

    # Download/locate the model
    model_path = _download(hf_path, revision=revision)
    
    print(f"[INFO] Model path: {model_path}")
    
    # Inspect weights first
    print("\n[INFO] Inspecting weight files...")
    weight_info = inspect_weights(model_path)
    
    print(f"\n[INFO] Weight file discovery:")
    for category, files in weight_info['files'].items():
        if files:
            print(f"  {category}: {[f.name for f in files]}")
    
    print(f"\n[INFO] Weight categories found ({weight_info['total_params']} total parameters):")
    for category, weights in weight_info['categories'].items():
        if weights:
            print(f"  {category}: {len(weights)} parameters")
            # Show first few for debugging
            if len(weights) <= 5:
                for w in weights:
                    print(f"    - {w}")
            else:
                for w in weights[:3]:
                    print(f"    - {w}")
                print(f"    ... and {len(weights) - 3} more")
    
    if inspect_only:
        print("\n[INFO] Inspection complete (--inspect-only mode)")
        return
    
    # Check if output path exists
    if mlx_path.exists():
        raise ValueError(
            f"Cannot save to the path {mlx_path} as it already exists."
            " Please delete the file/directory or specify a new path to save to."
        )

    print("\n[INFO] Loading model...")
    model, tokenizer, config = load(
        hf_path,
        revision=revision,
        return_config=True,
        tokenizer_config={"trust_remote_code": trust_remote_code},
        lazy=True,
        vision_tower_path=vision_tower_path,
        audio_tower_path=audio_tower_path,
        projector_path=projector_path,
    )
    
    multimodal = is_multimodal_model(config)
    if multimodal:
        print("[INFO] Detected multimodal model")
        if vision_tower_path:
            print(f"[INFO] Vision tower: {vision_tower_path}")
        if audio_tower_path:
            print(f"[INFO] Audio tower: {audio_tower_path}")
        if projector_path:
            print(f"[INFO] Projector: {projector_path}")

    if isinstance(quant_predicate, str):
        quant_predicate = mixed_quant_predicate_builder(
            quant_predicate, model, q_group_size
        )

    # Wrap or create multimodal quant predicate if this is a multimodal model
    if multimodal:
        if quant_predicate is not None:
            base_predicate = quant_predicate
            quant_predicate = multimodal_quant_predicate_builder(
                base_predicate=base_predicate,
                group_size=q_group_size,
                bits=q_bits,
                quantize_vision=quantize_vision,
                quantize_audio=quantize_audio,
                vision_bits=vision_bits,
                audio_bits=audio_bits,
            )
        elif quantize:
            # Create default multimodal predicate
            quant_predicate = multimodal_quant_predicate_builder(
                base_predicate=None,
                group_size=q_group_size,
                bits=q_bits,
                quantize_vision=quantize_vision,
                quantize_audio=quantize_audio,
                vision_bits=vision_bits,
                audio_bits=audio_bits,
            )

    if dtype is None:
        dtype = config.get("torch_dtype", None)
    if dtype in MODEL_CONVERSION_DTYPES:
        print(f"[INFO] Using dtype: {dtype}")
        dtype = getattr(mx, dtype)
        cast_predicate = getattr(model, "cast_predicate", lambda _: True)

        def set_dtype(k, v):
            if cast_predicate(k) and mx.issubdtype(v.dtype, mx.floating):
                return v.astype(dtype)
            else:
                return v

        model.update(tree_map_with_path(set_dtype, model.parameters()))

    if quantize and dequantize:
        raise ValueError("Choose either quantize or dequantize, not both.")

    if quantize:
        print("[INFO] Quantizing")
        if multimodal:
            print(f"[INFO] Quantize vision encoder: {quantize_vision}")
            print(f"[INFO] Quantize audio encoder: {quantize_audio}")
            if vision_bits:
                print(f"[INFO] Vision encoder bits: {vision_bits}")
            if audio_bits:
                print(f"[INFO] Audio encoder bits: {audio_bits}")

        model, config = quantize_model(
            model,
            config,
            q_group_size,
            q_bits,
            mode=q_mode,
            quant_predicate=quant_predicate,
        )

    if dequantize:
        print("[INFO] Dequantizing")
        config.pop("quantization", None)
        config.pop("quantization_config", None)
        model = dequantize_model(model)

    if multimodal:
        config["is_multimodal"] = True
        if vision_tower_path:
            config["vision_tower_source"] = str(vision_tower_path)
        if audio_tower_path:
            config["audio_tower_source"] = str(audio_tower_path)

    print(f"\n[INFO] Saving to {mlx_path}...")
    save(
        mlx_path,
        hf_path,
        model,
        tokenizer,
        config,
    )

    if upload_repo is not None:
        upload_to_hub(mlx_path, upload_repo)
    
    print("\n[INFO] Conversion complete!")


def configure_parser() -> argparse.ArgumentParser:
    """
    Configures and returns the argument parser for the script.
    """
    parser = argparse.ArgumentParser(
        description="Convert Hugging Face model to MLX format"
    )

    parser.add_argument(
        "--hf-path",
        "--model",
        type=str,
        help="Path to the model. This can be a local path or a Hugging Face Hub model identifier.",
    )
    parser.add_argument(
        "--mlx-path", type=str, default="mlx_model", help="Path to save the MLX model."
    )
    parser.add_argument(
        "-q", "--quantize", help="Generate a quantized model.", action="store_true"
    )
    parser.add_argument(
        "--q-group-size",
        help="Group size for quantization.",
        type=int,
        default=None,
    )
    parser.add_argument(
        "--q-bits",
        help="Bits per weight for quantization.",
        type=int,
        default=None,
    )
    parser.add_argument(
        "--q-mode",
        help="The quantization mode.",
        type=str,
        default="affine",
        choices=["affine", "mxfp4", "nvfp4", "mxfp8"],
    )
    parser.add_argument(
        "--quant-predicate",
        help=f"Mixed-bit quantization recipe.",
        choices=QUANT_RECIPES,
        type=str,
        required=False,
    )
    parser.add_argument(
        "--dtype",
        help="Type to save the non-quantized parameters.",
        type=str,
        choices=MODEL_CONVERSION_DTYPES,
        default=None,
    )
    parser.add_argument(
        "--upload-repo",
        help="The Hugging Face repo to upload the model to.",
        type=str,
        default=None,
    )
    parser.add_argument(
        "-d",
        "--dequantize",
        help="Dequantize a quantized model.",
        action="store_true",
        default=False,
    )
    parser.add_argument(
        "--trust-remote-code",
        help="Trust remote code when loading tokenizer.",
        action="store_true",
        default=False,
    )
    parser.add_argument(
        "--inspect-only",
        help="Only inspect weight files without converting.",
        action="store_true",
        default=False,
    )
    
    # Multimodal options
    multimodal_group = parser.add_argument_group("Multimodal Options")

    multimodal_group.add_argument(
        "--vision-tower",
        type=str,
        default=None,
        help="Path to separate vision tower weights (for multimodal models).",
    )
    multimodal_group.add_argument(
        "--audio-tower",
        type=str,
        default=None,
        help="Path to separate audio tower weights (for multimodal models).",
    )
    multimodal_group.add_argument(
        "--projector-path",
        type=str,
        default=None,
        help="Path to separate projector weights (for multimodal models).",
    )
    multimodal_group.add_argument(
        "--no-quantize-vision",
        action="store_true",
        default=False,
        help="Don't quantize the vision encoder.",
    )
    multimodal_group.add_argument(
        "--no-quantize-audio",
        action="store_true",
        default=False,
        help="Don't quantize the audio encoder.",
    )
    multimodal_group.add_argument(
        "--vision-bits",
        type=int,
        default=None,
        help="Bits for vision encoder quantization (default: same as --q-bits).",
    )
    multimodal_group.add_argument(
        "--audio-bits",
        type=int,
        default=None,
        help="Bits for audio encoder quantization (default: same as --q-bits).",
    )
    return parser


def main():
    parser = configure_parser()
    args = parser.parse_args()
    
    kwargs = {
        "hf_path": args.hf_path,
        "mlx_path": args.mlx_path,
        "quantize": args.quantize,
        "q_group_size": args.q_group_size or 64,
        "q_bits": args.q_bits or 4,
        "q_mode": args.q_mode,
        "dtype": args.dtype,
        "upload_repo": args.upload_repo,
        "dequantize": args.dequantize,
        "quant_predicate": args.quant_predicate,
        "trust_remote_code": args.trust_remote_code,
        "inspect_only": args.inspect_only,
        # Multimodal options
        "vision_tower_path": args.vision_tower,
        "audio_tower_path": args.audio_tower,
        "projector_path": args.projector_path,
        "quantize_vision": not args.no_quantize_vision,
        "quantize_audio": not args.no_quantize_audio,
        "vision_bits": args.vision_bits,
        "audio_bits": args.audio_bits,
    }
    
    convert(**kwargs)


if __name__ == "__main__":
    print(
        "Calling `python -m mlx_lm.convert ...` directly is deprecated."
        " Use `mlx_lm.convert ...` or `python -m mlx_lm convert ...` instead."
    )
    main()
