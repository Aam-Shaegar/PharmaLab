import random

import numpy as np
import torch


def set_global_seed(seed: int, deterministic: bool = True) -> None:
    if type(seed) is not int or not 0 <= seed < 2**32:
        raise ValueError("Seed должен быть целым числом в диапазоне uint32")
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.backends.mps.is_available():
        torch.mps.manual_seed(seed)
    torch.use_deterministic_algorithms(deterministic)
    torch.set_num_threads(4)
