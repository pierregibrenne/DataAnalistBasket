"""Explicit device selection; no silent fallback or fabricated output."""
def resolve_device(device):
    import torch
    available={"cpu":True,"cuda":torch.cuda.is_available(),"mps":torch.backends.mps.is_available()}
    if device=="auto":
        return next(d for d in ("cuda","mps","cpu") if available[d])
    if not available.get(device,False):
        raise RuntimeError(f"Device {device} unavailable. Retry with --device cpu.")
    return device
