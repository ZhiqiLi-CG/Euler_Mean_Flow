from .fm_u import FM_U
from .dfm_x1 import DFM_X1

TRAINERS = {
    "latent_uncond": FM_U,
    "pixel_x1": DFM_X1,
}

__all__ = ["FM_U", "DFM_X1", "TRAINERS"]
