# Copyright © 2023-2024 Apple Inc.

import copy
import glob
import importlib
import inspect
import json
import os
import re
import resource
import shutil
from pathlib import Path
from textwrap import dedent
import logging
from typing import (
    Any,
    Callable,
    Dict,
    List,
    Optional,
    Tuple,
    Type,
    Union,
)

import mlx.core as mx
import mlx.nn as nn

if os.getenv("MLXLM_USE_MODELSCOPE", "False").lower() == "true":
    try:
        from modelscope import snapshot_download
    except ImportError:
        raise ImportError("Run `pip install modelscope` to use ModelScope.")
else:
    from huggingface_hub import snapshot_download

# For large models with lots of files
resource.setrlimit(resource.RLIMIT_NOFILE, (2048, 4096))

from mlx.utils import tree_flatten, tree_map, tree_reduce, tree_unflatten

# Local imports
from .tokenizer_utils import TokenizerWrapper
from .tokenizer_utils import load as _load_tokenizer

# Constants
MODEL_REMAPPING = {
    "mistral": "llama",
    "llava": "mistral3",
    "phi-msft": "phixtral",
    "falcon_mamba": "mamba",
    "kimi_k2": "deepseek_v3",
    "qwen2_5_vl": "qwen2_vl",
    "minimax_m2": "minimax",
    "iquestcoder": "llama",
    "omnivinci_mlx": "omnivinci",
}

MULTIMODAL_MODEL_TYPES = {
   "omnivinci",
   "llava",
   "qwen2_vl",
   "qwen2_5_vl",
}

MAX_FILE_SIZE_GB = 5


def _get_classes(config: dict):
    """
    Retrieve the model and model args classes based on the configuration.

    Args:
        config (dict): The model configuration.

    Returns:
        A tuple containing the Model class and the ModelArgs class.
    """
    model_type = config["model_type"]
    model_type = MODEL_REMAPPING.get(model_type, model_type)
    
    try:
        arch = importlib.import_module(f"mlx_lm.models.{model_type}")
    except ImportError:
        msg = f"Model type {model_type} not supported."
        raise ValueError(msg)

    return arch.Model, arch.ModelArgs


def get_total_parameters(model):
    leaf_modules = tree_flatten(
        model.leaf_modules(), is_leaf=lambda m: isinstance(m, nn.Module)
    )

    def nparams(m):
        if hasattr(m, "bits"):
            n = 0 if not hasattr(m, "bias") else m.bias.size
            return n + m.weight.size * 32 // m.bits
        return sum(v.size for _, v in tree_flatten(m.parameters()))

    return sum(nparams(m) for _, m in leaf_modules)


def quantize_model(
    model: nn.Module,
    config: dict,
    q_group_size: int,
    q_bits: int,
    mode: str = "affine",
    quant_predicate: Optional[Callable[[str, nn.Module], Union[bool, dict]]] = None,
) -> Tuple[nn.Module, dict]:
    """
    Applies quantization to the model.

    Args:
        model (nn.Module): The model to be quantized.
        config (dict): Model configuration.
        q_group_size (int): Group size for quantization.
        q_bits (int): Bits per weight for quantization.

    Returns:
        Tuple[nn.Module, dict]: The quantized model and updated config.
    """
    quantized_config = copy.deepcopy(config)

    nn.quantize(
        model, q_group_size, q_bits, class_predicate=quant_predicate, mode=mode
    )
    quantized_config["quantization"] = {
        "group_size": q_group_size,
        "bits": q_bits,
        "mode": mode,
    }

    return model, quantized_config


def dequantize_model(model: nn.Module) -> nn.Module:
    """
    Dequantize a quantized model.

    Args:
        model (nn.Module): The quantized model.

    Returns:
        nn.Module: The dequantized model.
    """
    de_quantize_layers = []
    for name, module in model.named_modules():
        if isinstance(module, nn.QuantizedLinear):
            bias = "bias" in [name for name, _ in module.named_parameters()]
            de_quantize_layers.append((name, bias))

    for name, bias in de_quantize_layers:
        layers = name.split(".")
        parent = model
        for layer_name in layers[:-1]:
            parent = getattr(parent, layer_name)

        module = getattr(parent, layers[-1])
        out_dims, in_dims = module.weight.shape
        in_dims *= 32 // module.bits
        new_layer = nn.Linear(in_dims, out_dims, bias=bias)
        new_layer.weight = module.dequantized_weight()
        if bias:
            new_layer.bias = module.bias
        setattr(parent, layers[-1], new_layer)
    return model


def hf_repo_to_path(hf_repo):
    return Path(snapshot_download(hf_repo, local_files_only=True))


def load_config(model_path: Path) -> dict:
    with open(model_path / "config.json", "r") as f:
        config = json.load(f)

    generation_config_file = model_path / "generation_config.json"
    if generation_config_file.exists():
        generation_config = {}
        try:
            with open(generation_config_file, "r") as f:
                generation_config = json.load(f)
        except json.JSONDecodeError:
            pass

        if eos_token_id := generation_config.get("eos_token_id", False):
            config["eos_token_id"] = eos_token_id

    return config


def is_multimodal_model(config: dict) -> bool:
    """Check if the model is a multimodal model based on config.

    Args:
        config (dict): The model configuration.

    Returns:
        bool: True if the model supports multimodal inputs.
    """
    model_type = config.get("model_type", "")

    # Check explicit model type
    if model_type in MULTIMODAL_MODEL_TYPES:
        return True

    # Check for multimodal config keys
    multimodal_keys = [
        "vision_config",
        "audio_config",
        "vision_tower",
        "audio_tower",
        "mm_projector",
        "vision_hidden_size",
        "audio_hidden_size",
        "is_multimodal",
    ]

    return any(key in config for key in multimodal_keys)


def _load_pytorch_weights(path: str) -> Dict[str, mx.array]:
    """Load weights from a PyTorch .bin file."""
    import torch
    
    weights = torch.load(path, map_location="cpu")
    return {k: mx.array(v.numpy()) for k, v in weights.items()}


def _discover_weight_files(model_path: Path) -> Dict[str, List[Path]]:
    """
    Discover all weight files in the model directory and categorize them.
    
    Returns a dict with keys: 'main', 'vision', 'audio', 'projector', 'other'
    """
    weight_files = {
        'main': [],
        'vision': [],
        'audio': [],
        'projector': [],
        'other': []
    }
    
    # Find all safetensors and bin files
    all_safetensors = list(model_path.glob("*.safetensors"))
    all_bins = list(model_path.glob("*.bin"))
    all_files = all_safetensors + all_bins
    
    # Patterns to categorize files
    vision_patterns = ['vision', 'visual', 'image', 'vit', 'clip', 'siglip']
    audio_patterns = ['audio', 'speech', 'whisper', 'wav2vec']
    projector_patterns = ['projector', 'connector', 'adapter', 'mm_proj', 'align']
    main_patterns = ['model-', 'model_', 'pytorch_model', 'consolidated']
    
    for f in all_files:
        fname = f.name.lower()
        
        if any(p in fname for p in vision_patterns):
            weight_files['vision'].append(f)
        elif any(p in fname for p in audio_patterns):
            weight_files['audio'].append(f)
        elif any(p in fname for p in projector_patterns):
            weight_files['projector'].append(f)
        elif any(p in fname for p in main_patterns) or fname.startswith('model'):
            weight_files['main'].append(f)
        else:
            weight_files['other'].append(f)
    
    return weight_files


def _remap_weight_names(weights: Dict[str, mx.array], config: dict) -> Dict[str, mx.array]:
    """
    Remap weight names from HuggingFace format to MLX format.
    
    This handles various naming conventions from different model architectures.
    """
    remapped = {}
    
    # Weight name mapping patterns (HF pattern -> MLX pattern)
    # These are applied in order
    name_mappings = [
        # Vision encoder mappings (various HF conventions)
        (r"^vision_tower\.", "model.vision_encoder."),
        (r"^vision_model\.", "model.vision_encoder."),
        (r"^image_encoder\.", "model.vision_encoder."),
        (r"^visual\.", "model.vision_encoder."),
        (r"^vit\.", "model.vision_encoder."),
        (r"^clip_vision_model\.", "model.vision_encoder."),
        (r"^siglip\.", "model.vision_encoder."),
        
        # Audio encoder mappings
        (r"^audio_tower\.", "model.audio_encoder."),
        (r"^audio_model\.", "model.audio_encoder."),
        (r"^speech_encoder\.", "model.audio_encoder."),
        (r"^whisper\.", "model.audio_encoder."),
        (r"^wav2vec\.", "model.audio_encoder."),
        
        # Projector/connector mappings
        (r"^mm_projector\.", "model.vision_projection."),
        (r"^multi_modal_projector\.", "model.vision_projection."),
        (r"^vision_proj\.", "model.vision_projection."),
        (r"^audio_proj\.", "model.audio_projection."),
        (r"^connector\.", "model.vision_projection."),
        
        # OmniAlign mappings
        (r"^omni_align\.", "model.omni_align_net."),
        (r"^cross_modal_align\.", "model.omni_align_net."),
        (r"^alignment_net\.", "model.omni_align_net."),
        
        # LLM backbone - strip common prefixes
        (r"^language_model\.", ""),
        (r"^llm\.", ""),
        (r"^transformer\.", "model."),
        (r"^base_model\.", ""),
        
        # Qwen2 specific mappings
        (r"^qwen2\.", ""),
        
        # NVIDIA OmniVinci specific (if weights have specific prefixes)
        (r"^omnivinci\.", ""),
    ]
    
    for name, weight in weights.items():
        new_name = name
        
        # Apply mappings
        for pattern, replacement in name_mappings:
            if re.match(pattern, new_name):
                new_name = re.sub(pattern, replacement, new_name)
                break
        
        remapped[new_name] = weight
    
    return remapped


def load_multimodal_weights(
    model_path: Path,
    config: dict,
    vision_tower_path: Optional[Path] = None,
    audio_tower_path: Optional[Path] = None,
    projector_path: Optional[Path] = None,
) -> Dict[str, mx.array]:
    """Load weights for multimodal models, including optional towers.

    This function:
    1. Auto-discovers all weight files in the model directory
    2. Loads weights from all discovered files
    3. Remaps weight names to MLX conventions
    4. Handles separate tower paths if provided
    
    Returns a mapping of parameter names to arrays containing all loaded
    weights from the main model and any separate vision/audio/projector
    tower files.
    """
    weights = {}
    
    # Discover all weight files in the model directory
    discovered = _discover_weight_files(model_path)
    
    print(f"[INFO] Discovered weight files:")
    print(f"  - Main: {[f.name for f in discovered['main']]}")
    print(f"  - Vision: {[f.name for f in discovered['vision']]}")
    print(f"  - Audio: {[f.name for f in discovered['audio']]}")
    print(f"  - Projector: {[f.name for f in discovered['projector']]}")
    print(f"  - Other: {[f.name for f in discovered['other']]}")
    
    # Load ALL discovered weight files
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
                file_weights = mx.load(str(wf))
            else:
                file_weights = _load_pytorch_weights(str(wf))
            
            print(f"[INFO] Loaded {len(file_weights)} weights from {wf.name}")
            weights.update(file_weights)
        except Exception as e:
            print(f"[WARNING] Failed to load {wf}: {e}")

    # Load vision tower weights if separate path provided
    if vision_tower_path and Path(vision_tower_path).exists():
        vision_path = Path(vision_tower_path)
        vision_files = list(vision_path.glob("*.safetensors")) + list(vision_path.glob("*.bin"))
        
        for vf in vision_files:
            try:
                if str(vf).endswith('.safetensors'):
                    vision_weights = mx.load(str(vf))
                else:
                    vision_weights = _load_pytorch_weights(str(vf))
                
                for k, v in vision_weights.items():
                    if not k.startswith("model.vision"):
                        k = f"model.vision_encoder.{k}"
                    weights[k] = v
                print(f"[INFO] Loaded vision tower from {vf}")
            except Exception as e:
                print(f"[WARNING] Failed to load vision weights from {vf}: {e}")

    # Load audio tower weights if separate path provided
    if audio_tower_path and Path(audio_tower_path).exists():
        audio_path = Path(audio_tower_path)
        audio_files = list(audio_path.glob("*.safetensors")) + list(audio_path.glob("*.bin"))
        
        for af in audio_files:
            try:
                if str(af).endswith('.safetensors'):
                    audio_weights = mx.load(str(af))
                else:
                    audio_weights = _load_pytorch_weights(str(af))
                
                for k, v in audio_weights.items():
                    if not k.startswith("model.audio"):
                        k = f"model.audio_encoder.{k}"
                    weights[k] = v
                print(f"[INFO] Loaded audio tower from {af}")
            except Exception as e:
                print(f"[WARNING] Failed to load audio weights from {af}: {e}")

    # Load projector weights if separate path provided
    if projector_path and Path(projector_path).exists():
        proj_path = Path(projector_path)
        proj_files = list(proj_path.glob("*.safetensors")) + list(proj_path.glob("*.bin"))
        
        for pf in proj_files:
            try:
                if str(pf).endswith('.safetensors'):
                    proj_weights = mx.load(str(pf))
                else:
                    proj_weights = _load_pytorch_weights(str(pf))
                
                weights.update(proj_weights)
                print(f"[INFO] Loaded projector from {pf}")
            except Exception as e:
                print(f"[WARNING] Failed to load projector weights from {pf}: {e}")

    # Remap weight names to MLX conventions
    weights = _remap_weight_names(weights, config)
    
    # Log weight categories found
    categories = {
        'llm_backbone': 0,
        'vision_encoder': 0,
        'audio_encoder': 0,
        'projector': 0,
        'omni_align': 0,
        'other': 0
    }
    
    for name in weights.keys():
        if 'vision_encoder' in name or 'vision_tower' in name:
            categories['vision_encoder'] += 1
        elif 'audio_encoder' in name or 'audio_tower' in name:
            categories['audio_encoder'] += 1
        elif 'projection' in name or 'projector' in name:
            categories['projector'] += 1
        elif 'omni_align' in name:
            categories['omni_align'] += 1
        elif 'model.layers' in name or 'embed_tokens' in name or 'lm_head' in name:
            categories['llm_backbone'] += 1
        else:
            categories['other'] += 1
    
    print(f"[INFO] Weight categories after remapping:")
    for cat, count in categories.items():
        print(f"  - {cat}: {count}")

    return weights


def load_model(
    model_path: Path,
    lazy: bool = False,
    strict: bool = True,
    model_config: Optional[Dict[str, Any]] = None,
    vision_tower_path: Optional[Path] = None,
    audio_tower_path: Optional[Path] = None,
    projector_path: Optional[Path] = None,
    get_model_classes: Callable[[dict], Tuple[Type[nn.Module], Type]] = _get_classes,
) -> Tuple[nn.Module, dict]:
    """
    Load and initialize the model from a given path.

    Args:
        model_path (Path): The path to load the model from.
        lazy (bool): If False eval the model parameters to make sure they are
            loaded in memory before returning, otherwise they will be loaded
            when needed. Default: ``False``
        strict (bool): Whether or not to raise an exception if weights don't
            match. Default: ``True``
        model_config (dict, optional): Optional configuration parameters for the
            model. Defaults to an empty dictionary.
        get_model_classes (Callable[[dict], Tuple[Type[nn.Module], Type]], optional):
            A function that returns the model class and model args class given a config.
            Defaults to the ``_get_classes`` function.

    Returns:
        Tuple[nn.Module, dict[str, Any]]: The loaded and initialized model and config.

    Raises:
        FileNotFoundError: If the weight files (.safetensors) are not found.
        ValueError: If the model class or args class are not found or cannot be instantiated.
    """
    config = load_config(model_path)
    if model_config is not None:
        config.update(model_config)

    multimodal = is_multimodal_model(config)

    if multimodal:
        print("[INFO] Loading multimodal model weights...")
        # Use multimodal weight loading
        weights = load_multimodal_weights(
            model_path,
            config,
            vision_tower_path=vision_tower_path,
            audio_tower_path=audio_tower_path,
            projector_path=projector_path,
        )

        if not weights and strict:
            logging.error(f"No weights found in {model_path}")
            raise FileNotFoundError(f"No weights found in {model_path}")
        
    else:
        weight_files = glob.glob(str(model_path / "model*.safetensors"))

        if not weight_files and strict:
            logging.error(f"No safetensors found in {model_path}")
            raise FileNotFoundError(f"No safetensors found in {model_path}")

        weights = {}
        for wf in weight_files:
            weights.update(mx.load(wf))

    model_class, model_args_class = get_model_classes(config=config)

    model_args = model_args_class.from_dict(config)
    model = model_class(model_args)

    if hasattr(model, "sanitize"):
        weights = model.sanitize(weights)

    def _quantize(quantization):
        def class_predicate(p, m):
            # Handle custom per layer quantizations
            if p in config.get("quantization", {}):
                return config["quantization"][p]
            if not hasattr(m, "to_quantized"):
                return False
            return f"{p}.scales" in weights

        nn.quantize(
            model,
            group_size=quantization["group_size"],
            bits=quantization["bits"],
            mode=quantization.get("mode", "affine"),
            class_predicate=class_predicate,
        )

    if (quantization := config.get("quantization", None)) is not None:
        _quantize(quantization)

    elif quantization_config := config.get("quantization_config", False):
        # Handle legacy quantization config
        quant_method = quantization_config.get("quant_method", "")
        if quant_method == "bitnet":
            from .models.bitlinear_layers import bitnet_quantize
            model = bitnet_quantize(model, quantization_config)
        elif quant_method == "mxfp4":
            quantization = {"group_size": 32, "bits": 4, "mode": "mxfp4"}
            config["quantization"] = quantization
            config["quantization_config"] = quantization
            _quantize(quantization)
        elif quant_method == "compressed-tensors":
            quantization = {"group_size": 32, "bits": 4, "mode": "affine"}
            config["quantization"] = quantization
            config["quantization_config"] = quantization
            _quantize(quantization)

    model.load_weights(list(weights.items()), strict=strict)

    if not lazy:
        mx.eval(model.parameters())

    model.eval()
    return model, config


def load_tokenizer(model_path, tokenizer_config_extra=None, eos_token_ids=None):
    """Load a huggingface tokenizer and try to infer the type of streaming
    detokenizer to use.
    """
    model_path = _download(
        model_path,
        allow_patterns=[
            "*.json",
            "*.py",
            "tokenizer.model",
            "*.tiktoken",
            "tiktoken.model",
            "*.txt",
            "*.jsonl",
            "*.jinja",
        ],
    )

    return _load_tokenizer(model_path, tokenizer_config_extra, return_tokenizer=True, eos_token_ids=eos_token_ids)


def _download(
    model_path: str,
    allow_patterns: Optional[List[str]] = None,
    revision: Optional[str] = None,
):
    """Download model from HuggingFace Hub or return local path."""
    model_path = Path(model_path)
    if model_path.exists():
        return model_path

    # Download from HuggingFace
    allow_patterns = allow_patterns or [
        "*.safetensors",
        "*.json",
        "*.py",
        "tokenizer.model",
        "*.tiktoken",
        "tiktoken.model",
        "*.txt",
        "*.jsonl",
        "*.jinja",
        "*.bin",  # Include pytorch bin files
    ]

    return Path(
        snapshot_download(
            str(model_path),
            allow_patterns=allow_patterns,
            revision=revision,
        )
    )


def load(
    path_or_hf_repo: str,
    tokenizer_config: Optional[Dict[str, Any]] = None,
    model_config: Optional[Dict[str, Any]] = None,
    adapter_path: Optional[str] = None,
    vision_tower_path: Optional[str] = None,
    audio_tower_path: Optional[str] = None,
    projector_path: Optional[str] = None,
    lazy: bool = False,
    return_config: bool = False,
    revision: Optional[str] = None,
) -> Union[
    Tuple[nn.Module, TokenizerWrapper],
    Tuple[nn.Module, TokenizerWrapper, Dict[str, Any]],
]:
    """
    Load the model and tokenizer from a given path or a huggingface repository.

    Args:
        path_or_hf_repo (Path): The path or the huggingface repository to load the model from.
        tokenizer_config (dict, optional): Configuration parameters specifically for the tokenizer.
        model_config(dict, optional): Configuration parameters specifically for the model.
        adapter_path (str, optional): Path to the LoRA adapters.
        vision_tower_path (str, optional): Path to separate vision tower weights.
        audio_tower_path (str, optional): Path to separate audio tower weights.
        projector_path (str, optional): Path to separate projector weights.
        lazy (bool): If ``False`` eval the model parameters to make sure they are
            loaded in memory before returning.
        return_config (bool): If ``True`` return the model config as the last item.
        revision (str, optional): A revision id which can be a branch name, a tag, or a commit hash.
        
    Returns:
        Union[Tuple[nn.Module, TokenizerWrapper], Tuple[nn.Module, TokenizerWrapper, Dict[str, Any]]]:
            A tuple containing the loaded model, tokenizer and, if requested, the model config.
    """
    model_path = _download(path_or_hf_repo, revision=revision)

    # Load tokenizer
    tokenizer = _load_tokenizer(
        model_path,
        tokenizer_config,
        return_tokenizer=True,
    )

    # Convert tower paths to Path objects if provided
    vis_path = Path(vision_tower_path) if vision_tower_path else None
    aud_path = Path(audio_tower_path) if audio_tower_path else None
    proj_path = Path(projector_path) if projector_path else None

    # Load model
    model, config = load_model(
        model_path,
        lazy=lazy,
        model_config=model_config,
        vision_tower_path=vis_path,
        audio_tower_path=aud_path,
        projector_path=proj_path,
    )

    # Load adapters if specified
    if adapter_path is not None:
        from .tuner.utils import load_adapters
        model = load_adapters(model, adapter_path)

    if return_config:
        return model, tokenizer, config
    return model, tokenizer


def make_shards(weights: dict, max_file_size_gb: int = MAX_FILE_SIZE_GB) -> list:
    """
    Splits the weights into smaller shards.

    Args:
        weights (dict): Model weights.
        max_file_size_gb (int): Maximum size of each shard in gigabytes.

    Returns:
        list: List of weight shards.
    """
    max_file_size_bytes = max_file_size_gb << 30
    shards = []
    shard, shard_size = {}, 0
    for k, v in weights.items():
        if shard_size + v.nbytes > max_file_size_bytes:
            shards.append(shard)
            shard, shard_size = {}, 0
        shard[k] = v
        shard_size += v.nbytes
    shards.append(shard)
    return shards


def save_model(
    save_path: Union[str, Path],
    model: nn.Module,
    *,
    donate_model: bool = False,
) -> None:
    """Save model weights and metadata index into specified directory."""
    if isinstance(save_path, str):
        save_path = Path(save_path)
    save_path.mkdir(parents=True, exist_ok=True)

    weights = dict(tree_flatten(model.parameters()))
    shards = make_shards(weights)

    shards_count = len(shards)
    shard_file_format = (
        "model-{:05d}-of-{:05d}.safetensors"
        if shards_count > 1
        else "model.safetensors"
    )

    total_size = sum(v.nbytes for v in weights.values())
    index_data = {"metadata": {"total_size": total_size}, "weight_map": {}}

    for i, shard in enumerate(shards):
        shard_name = shard_file_format.format(i + 1, shards_count)
        mx.save_safetensors(str(save_path / shard_name), shard, metadata={"format": "mlx"})

        for weight_name in shard.keys():
            index_data["weight_map"][weight_name] = shard_name

        if donate_model:
            for key in shard:
                weights.pop(key)
            mx.metal.clear_cache()

    index_data["weight_map"] = dict(sorted(index_data["weight_map"].items()))

    with open(save_path / "model.safetensors.index.json", "w") as f:
        json.dump(
            index_data,
            f,
            indent=4,
        )


def save(
    save_path: Union[str, Path],
    hf_path: Union[str, Path, None],
    model: nn.Module,
    tokenizer: TokenizerWrapper,
    config: dict,
) -> None:
    """
    Save model weights, tokenizer, and config to the specified path.
    
    Args:
        save_path: Directory to save the model to
        hf_path: Original HuggingFace model path (for model card)
        model: The model to save
        tokenizer: The tokenizer to save
        config: Model configuration dict
    """
    if isinstance(save_path, str):
        save_path = Path(save_path)
    
    save_path.mkdir(parents=True, exist_ok=True)
    
    # Save model weights
    save_model(save_path, model, donate_model=True)
    
    # Save config
    with open(save_path / "config.json", "w") as f:
        json.dump(config, f, indent=2)
    
    # Save tokenizer
    tokenizer.save_pretrained(save_path)
    
    # Create model card
    create_model_card(save_path, hf_path)
    
    print(f"[INFO] Model saved to {save_path}")


def create_model_card(path: Union[str, Path], hf_path: Union[str, Path, None]):
    """Create a model card for the saved model."""
    from huggingface_hub import ModelCard, ModelCardData

    if hf_path is None:
        card = ModelCard.from_template(ModelCardData(language="en"))
    else:
        try:
            card = ModelCard.load(str(hf_path))
        except:
            card = ModelCard.from_template(ModelCardData(language="en"))
    
    card.data.library_name = "mlx"
    card.data.pipeline_tag = "text-generation"
    if card.data.tags is None:
        card.data.tags = ["mlx"]
    elif "mlx" not in card.data.tags:
        card.data.tags += ["mlx"]
    if hf_path is not None:
        card.data.base_model = str(hf_path)
    card.text = ""
    card.save(os.path.join(path, "README.md"))


def upload_to_hub(path: str, upload_repo: str):
    """
    Uploads the model to Hugging Face hub.

    Args:
        path (str): Local path to the model.
        upload_repo (str): Name of the HF repo to upload to.
    """
    from huggingface_hub import HfApi, ModelCard, logging

    from . import __version__

    logging.set_verbosity_info()
    card_path = Path(path) / "README.md"
    card = ModelCard.load(card_path)

    hf_path = card.data.base_model

    if hf_path is not None:
        provenance = f"""
        This model [{upload_repo}](https://huggingface.co/{upload_repo}) was
        converted to MLX format from [{hf_path}](https://huggingface.co/{hf_path})
        using mlx-lm version **{__version__}**.
        """
    else:
        provenance = ""

    card.text = dedent(
        f"""
        # {upload_repo}
        {provenance}
        ## Use with mlx

        ```bash
        pip install mlx-lm
        ```

        ```python
        from mlx_lm import load, generate

        model, tokenizer = load("{upload_repo}")

        prompt = "hello"

        if tokenizer.chat_template is not None:
            messages = [{{"role": "user", "content": prompt}}]
            prompt = tokenizer.apply_chat_template(
                messages, add_generation_prompt=True, return_dict=False,
            )

        response = generate(model, tokenizer, prompt=prompt, verbose=True)
        ```
        """
    )
    card.save(card_path)

    api = HfApi()
    api.create_repo(repo_id=upload_repo, exist_ok=True)
    api.upload_large_folder(
        folder_path=path,
        repo_id=upload_repo,
        repo_type="model",
    )
    print(f"Upload successful, go to https://huggingface.co/{upload_repo} for details.")
