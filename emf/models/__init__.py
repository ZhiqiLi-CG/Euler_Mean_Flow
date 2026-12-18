from .ema import EMA
from .dit_u import Uncond_DiT_U_models
from .dit_u_aux import Uncond_DiT_U_Aux_models
from .dit_u_meanflow import Uncond_DiT_U_Ori_models
from .dit_u_cond import Cond_DiT_U_models
from .jit_x1 import Uncond_JiT_DFM_models, Uncond_JiT_FM_models

# family name used in the configs -> {architecture name -> constructor}
MODEL_FAMILIES = {
    "dit_emf": Uncond_DiT_U_models,            # Euler Mean Flow, u-prediction (Eq. 11)
    "dit_emf_aux": Uncond_DiT_U_Aux_models,    # EMF with an auxiliary u_{t->t} branch (Fig. 3)
    "dit_meanflow": Uncond_DiT_U_Ori_models,   # MeanFlow baseline (JVP)
    "dit_emf_cond": Cond_DiT_U_models,         # class-conditional EMF with CFG (Algorithm 1)
    "jit_emf_x1": Uncond_JiT_DFM_models,       # pixel-space EMF, x1-prediction (Eq. 18)
    "jit_meanflow_x1": Uncond_JiT_FM_models,   # pixel-space MeanFlow baseline (JVP), x1-prediction
}


def build_model(family, name, **kwargs):
    return MODEL_FAMILIES[family][name](**kwargs)


__all__ = ["EMA", "MODEL_FAMILIES", "build_model"]
