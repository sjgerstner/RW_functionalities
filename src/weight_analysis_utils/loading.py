import gc
from os.path import exists
import pickle

from torch import load
from torch.cuda import empty_cache

import einops
from transformer_lens.model_bridge import TransformerBridge

def load_model(
    model_name: str,
    processing_kwargs: dict[str,bool]|None=None,
    **load_kwargs,
):
    model = TransformerBridge.boot_transformers(model_name, **load_kwargs)
    if processing_kwargs is not None:
        model.enable_compatibility_mode(**processing_kwargs)
    return model

def load_model_legacy(
    model_name,
    processing=True,
    **kwargs,
    ):
    from transformer_lens import HookedTransformer, HookedEncoderDecoder
    if model_name.startswith("bert") or not processing:
        model = HookedTransformer.from_pretrained_no_processing(
            model_name, **kwargs,
        )
    elif model_name.startswith("t5"):
        model = HookedEncoderDecoder.from_pretrained(
            model_name, **kwargs,
        )
    else:
        model = HookedTransformer.from_pretrained(
            model_name,
            **kwargs,
        )
    return model

def load_model_data(
    model_name,
    refactor_glu=True, device='cuda:0',
    processing=True,
    **kwargs
):
    """kwargs go to TransformerBridge.boot_transformers (e.g. revision=...).
    processing=False skips enable_compatibility_mode (raw HF weights)."""
    processing_kwargs = {} if processing else None
    model_kwargs = kwargs.copy()
    model_kwargs["device"] = 'cpu'
    if processing and refactor_glu and not model_name.startswith("t5"):
        processing_kwargs["refactor_glu"]=True #needs a TransformerLens build that supports it
    # try:
    model = load_model(
        model_name,
        #local_files_only=True,
        processing_kwargs=processing_kwargs,
        **model_kwargs
    )
    # except Exception as e:
    #     print(
    #         f"Need to fetch remote files for model {model_name}. Ignored the following error: {e}"
    #     )
    #     model = load_model(model_name, local_files_only=False, processing_kwargs=processing_kwargs, **model_kwargs)

    out_dict = {}
    if hasattr(model, "W_gate") and model.W_gate is not None:
        out_dict["W_gate"] = model.W_gate.detach().to(device)
    out_dict["W_in"] = model.W_in.detach().to(device)
    out_dict["W_out"] = model.W_out.detach().to(device)
    #ensure shape: layer neuron model_dim
    for key,value in out_dict.items():
        if value.shape[1]==model.cfg.d_model:
            out_dict[key] = einops.rearrange(value, 'l d n -> l n d')
            assert out_dict[key].shape[2]==model.cfg.d_model, f"tensor {key} has a weird shape: {value.shape}"

    out_dict["d_model"] = model.cfg.d_model
    out_dict["d_mlp"] = model.cfg.d_mlp

    del model
    gc.collect()
    empty_cache()

    return out_dict

def load_data_if_exists(path):
    data_file = f"{path}/data.pt"
    if exists(data_file):
        data = load(
            data_file, map_location='cpu',
            #weights_only=False,
        )
    elif exists(f"{path}/data.pickle"):
        with open(f"{path}/data.pickle", 'rb') as f:
            data = pickle.load(f)
    else:
        data={}
    return data

def _step(revision_name):
    """Training step in an OLMo revision name like 'step1000-tokens4B'; inf if none."""
    try:
        return int(revision_name.split('step')[1].split('-')[0])
    except (IndexError, ValueError):
        return float('inf')

def get_revisions(model_name):
    """All HF Hub revisions (tags and branches) of the model, sorted by training step.
    (Copied from the old TransformerLens fork, branch adhakimi-main.)"""
    from huggingface_hub import HfApi
    refs = HfApi().list_repo_refs(model_name)
    return sorted((ref.name for ref in refs.tags + refs.branches), key=_step)

def legacy_checkpoint_list():
    """OLMo checkpoint revision names, to be passed to load_model_data as revision=..."""
    return {
        model_name: get_revisions(model_name)
        for model_name in ('allenai/OLMo-1B-hf', 'allenai/OLMo-7B-0424-hf')
    }
