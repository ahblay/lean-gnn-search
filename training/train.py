import torch, torch.nn as nn
import numpy as np

import sys



def read_embeddings(path: str, device: str | torch.device = "cpu", mmap: bool = False) -> torch.Tensor:
    """
    Load a .npy file containing a dense fp16 matrix as a torch.float16 tensor.

    Args:
        path:   Path to the .npy file.
        device: Target torch device (e.g. "cpu", "cuda").
        mmap:   If True, memory-map the file instead of reading it all into RAM
                (useful for very large matrices; data is copied when moved to the tensor).

    Returns:
        A torch.float16 tensor on the requested device.
    """
    arr = np.load(path, mmap_mode="r" if mmap else None, allow_pickle=False)

    if arr.dtype != np.float16:
        raise ValueError(f"Expected float16 array, got {arr.dtype}")
    if arr.ndim != 2:
        raise ValueError(f"Expected a 2D matrix, got shape {arr.shape}")

    # Memory-mapped arrays are read-only, so copy to avoid torch's non-writable warning.
    # Also normalizes byte order and non-contiguous (e.g. Fortran-ordered) layouts.
    arr = np.ascontiguousarray(arr, dtype=np.dtype("float16").newbyteorder("="))
    if mmap:
        arr = arr.copy()

    return torch.from_numpy(arr).to(device)



def main() -> None:
    if len(sys.argv) < 2:
        print(f"Usage: python {sys.argv[0]} <path.npy>")
        sys.exit(1)

    path = sys.argv[1]

    try:
        W = read_embeddings(path)
    except Exception as e:
        print(f"Error: failed to load {path}: {e}")
        sys.exit(1)

    print(f"Shape: {tuple(W.shape)}")
    print(f"Dtype: {W.dtype}")
    print(f"Size:  {W.numel() * W.element_size() / 1024**2:.2f} MiB")


if __name__ == "__main__":
    main()