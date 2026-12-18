from .fm_u import FM_U
from .fm_u_cond import FM_U_Cond
from .dfm_x1 import DFM_X1, FM_X1

TRAINERS = {
    "latent_uncond": FM_U,
    "latent_cond": FM_U_Cond,
    "pixel_x1": DFM_X1,
    "pixel_x1_continuous": FM_X1,
}

__all__ = ["FM_U", "FM_U_Cond", "DFM_X1", "FM_X1", "TRAINERS"]
