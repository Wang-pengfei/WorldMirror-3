"""Delta3R model variants."""


def canonical_variant(name):
    """Older checkpoint metadata used a training-run suffix."""
    return "delta3r" if name == "delta3r_balance" else name
