import os


def set_determinism() -> None:
    """Settings that make the same input give the same score every time, without making the
    scoring slow. Call it once, before the model is loaded and before the first GPU work.

    - CUBLAS_WORKSPACE_CONFIG: needed by cuBLAS for deterministic results; read when cuBLAS
      starts, so it is set before any GPU work;
    - torch.use_deterministic_algorithms(True, warn_only=True): deterministic versions of the
      operations; an operation without one only gives a warning instead of a crash;
    - cudnn.benchmark = False: cuDNN does not try algorithms and keep the fastest one (the choice
      may differ between runs; in mode "full" every new length would start a new search);
    - cudnn.deterministic = True: only deterministic cuDNN algorithms;
    - TF32 off: full float32 as in the authors' evaluation, so a score does not depend on
      whether the GPU uses TF32;
    - torch.manual_seed(0): inference has no randomness (Freq_aug=False, dropout off in eval
      mode), but a fixed seed costs nothing.
    """
    # imported only here: torch is needed only where a model is loaded
    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    import torch

    torch.use_deterministic_algorithms(True, warn_only=True)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.manual_seed(0)
