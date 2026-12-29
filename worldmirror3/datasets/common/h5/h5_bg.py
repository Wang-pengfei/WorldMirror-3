"""Random background compositing for OmniObject3D.

The object is rendered against a near-white background. Varying the fill
helps the model generalize to real, cluttered scenes.

The backdrop is replaced with a random solid fill, using the depth map as the
object mask (background := depth<=0, the packer marks sky/empty as 0). The colour
is drawn ONCE PER SAMPLE by `sample_object_background` and SHARED by every view
of that sample, so the multi-view group stays photometrically consistent (a
per-view colour would make the same backdrop look like a different surface across
views). Fill modes, chosen uniformly per sample:
    black / white / gray / random-solid-colour.

`apply_object_background` is called right after RGB decode, while `img` and
`depth` still share resolution (before crop/resize). It returns the composited
RGB (uint8, HxWx3) and is a no-op if the mask is degenerate (all or no
background) so it can't blank a full frame.
"""
import numpy as np

_BG_MODES = ("black", "white", "gray", "color")


def sample_object_background(rng, modes=_BG_MODES):
    """Draw ONE background colour, to be shared by all views of a sample.

    Call once per `_fetch_views` (before the per-view loop) and pass the result
    to `apply_object_background` for every view.

    rng : np.random.Generator
    Returns a uint8 RGB triple.
    """
    mode = modes[int(rng.integers(len(modes)))]
    if mode == "black":
        c = (0, 0, 0)
    elif mode == "white":
        c = (255, 255, 255)
    elif mode == "gray":
        g = int(rng.integers(64, 192))          # a random neutral grey
        c = (g, g, g)
    else:  # color
        c = tuple(int(v) for v in rng.integers(0, 256, size=3))
    return np.array(c, np.uint8)


def apply_object_background(img, depth, bg_color):
    """Composite the solid `bg_color` onto `img` where `depth<=0`.

    img      : HxWx3 uint8 RGB
    depth    : HxW float (background/invalid == <=0, mirrors the packer convention)
    bg_color : uint8 RGB triple from `sample_object_background`
    """
    if img is None or depth is None or bg_color is None:
        return img
    if img.ndim != 3 or img.shape[2] != 3:
        return img
    h, w = img.shape[:2]
    if depth.shape[:2] != (h, w):
        return img
    bg = depth <= 0
    frac = float(bg.mean())
    # degenerate: no background to replace, or the whole frame is "background"
    # (a bad depth slice) -> don't touch it, would blank the object.
    if frac < 0.01 or frac > 0.995:
        return img

    out = img.copy()
    out[bg] = np.asarray(bg_color, np.uint8)
    return out
