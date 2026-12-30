"""Panoramic sampling and view helpers."""

# Cubemap "polar" faces: looking straight up (sky) or straight down (ground).
# Holo360D/PanoCARLA use "up"/"down"; TartanGround uses "top"/"bottom".
# The icosahedral (face21) groups have NO polar face names (front / ico_XX), so
# ``polar_face_weights`` is a no-op there — every weight stays 1.0.
_POLAR_FACE_NAMES = frozenset({"up", "down", "top", "bottom"})


def polar_face_weights(face_names, polar_prob, n_faces=None, eps=1e-6):
    """Per-face sampling weights that down-weight polar (up/down/top/bottom) faces.

    Panoramic cubemap datasets (PanoCARLA, Holo360D, TartanGround) split each
    frame into 6 cube faces. The two polar faces almost always show only sky or
    only ground, which are near-useless for geometry — so when a sampler picks a
    SUBSET of faces we want to draw them far less often. This returns a float
    weight per face: ``1.0`` for side faces, ``polar_prob`` for polar faces.

    Args:
        face_names: list[str] of face labels for the group (e.g.
            ``["front","back","right","left","up","down"]``). Non-cubemap groups
            (icosahedral face21: ``front`` / ``ico_XX``) contain no polar names,
            so all weights come back 1.0 (no-op).
        polar_prob: relative weight of a polar face vs. a side face (1.0).
            ``>=1.0`` or ``None`` disables down-weighting (all-ones).
        n_faces: face count; defaults to ``len(face_names)``.
        eps: floor applied to every weight so weighted draws WITHOUT replacement
            always have ``>= size`` positive-probability faces even when
            ``polar_prob == 0`` (a hard 0 would make ``rng.choice(replace=False)``
            raise once the requested subset exceeds the side-face count).

    Returns:
        ``np.ndarray[float64]`` of length ``n_faces``.
    """
    import numpy as np

    if n_faces is None:
        n_faces = len(face_names) if face_names else 0
    w = np.ones(int(n_faces), dtype=np.float64)
    if not face_names or polar_prob is None or polar_prob >= 1.0:
        return w
    polar_prob = max(float(polar_prob), float(eps))
    for i in range(min(int(n_faces), len(face_names))):
        nm = str(face_names[i]).strip().lower()
        if nm in _POLAR_FACE_NAMES:
            w[i] = polar_prob
    return w


def copy_view(view):
    """Make padded views independent of subsequent array mutations."""
    import numpy as np

    return {k: (v.copy() if isinstance(v, np.ndarray) else v) for k, v in view.items()}
