"""CPU settings shared by the workers and the tests."""
import torch


def configure_cpu():
    """Turn oneDNN off and cap the threads.

    On ARM CPUs oneDNN makes one-token steps about 10x slower, probably by repacking
    the weight matrices on every call. Plain PyTorch kernels give the same tokens.
    """
    torch.backends.mkldnn.set_flags(False)
    torch.set_num_threads(min(4, torch.get_num_threads()))
