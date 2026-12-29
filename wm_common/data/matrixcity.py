"""MatrixCity A4 walks adapted from dataset_viz's training repeat policy."""
from functools import lru_cache

import numpy as np

from .storage.handles import open_readonly


def infer_aerial_grid_loops(positions, forwards):
    """Recover MatrixCity aerial grid passes from pose direction and altitude."""
    positions = np.asarray(positions, dtype=np.float32)
    forwards = np.asarray(forwards, dtype=np.float32)
    groups = {}
    for row, (position, forward) in enumerate(zip(positions, forwards)):
        key = tuple(np.round(np.r_[forward, position[2]], 3).tolist())
        groups.setdefault(key, []).append(row)
    loops = []
    for key, source_rows in groups.items():
        if len(source_rows) < 2:
            continue
        source_rows = np.asarray(source_rows, dtype=np.int64)
        xy = np.round(positions[source_rows, :2], 3)
        xs = np.unique(xy[:, 0])
        ys = np.unique(xy[:, 1])
        dxs = np.diff(xs)
        dys = np.diff(ys)
        dxs = dxs[dxs > 1e-3]
        dys = dys[dys > 1e-3]
        step_x = float(np.min(dxs)) if len(dxs) else 1.0
        step_y = float(np.min(dys)) if len(dys) else 1.0
        # Quantize with the native grid spacing. searchsorted would incorrectly
        # collapse missing grid columns/rows and create false adjacency.
        grid_r = np.rint((xy[:, 0] - xs.min()) / step_x).astype(np.int64)
        grid_c = np.rint((xy[:, 1] - ys.min()) / step_y).astype(np.int64)
        # Duplicate coordinates are multiple passes over the same grid point.
        # Split them into loop layers in stable source order.
        occurrence = {}
        layers = []
        for row, r, c in zip(source_rows, grid_r, grid_c):
            coord = (int(r), int(c))
            layer = occurrence.get(coord, 0)
            occurrence[coord] = layer + 1
            while len(layers) <= layer:
                layers.append(([], [], []))
            for column, value in zip(layers[layer], (row, r, c)):
                column.append(int(value))
        for layer, (rows, rr, cc) in enumerate(layers):
            if len(rows) < 2:
                continue
            # A pose/altitude group may still contain several spatially
            # disconnected cropped strips. Treat each 8-neighbor connected
            # component as an independent grid loop; otherwise the reported
            # loop size is inflated while a walk remains trapped in a 3-5-node
            # component.
            rows = np.asarray(rows, dtype=np.int64)
            rr = np.asarray(rr, dtype=np.int64)
            cc = np.asarray(cc, dtype=np.int64)
            coord_to_indices = {}
            for i, coord in enumerate(zip(rr.tolist(), cc.tolist())):
                coord_to_indices.setdefault(tuple(coord), []).append(i)
            unseen = set(coord_to_indices)
            component_id = 0
            while unseen:
                seed = unseen.pop()
                stack = [seed]
                component_coords = [seed]
                while stack:
                    current = stack.pop()
                    for dr in (-1, 0, 1):
                        for dc in (-1, 0, 1):
                            if not (dr or dc):
                                continue
                            neighbor = (current[0] + dr, current[1] + dc)
                            if neighbor in unseen:
                                unseen.remove(neighbor)
                                stack.append(neighbor)
                                component_coords.append(neighbor)
                component_indices = [
                    index
                    for coord in component_coords
                    for index in coord_to_indices[coord]
                ]
                if len(component_indices) >= 2:
                    indices = np.asarray(component_indices, dtype=np.int64)
                    loops.append(dict(
                        rows=rows[indices],
                        grid_r=rr[indices],
                        grid_c=cc[indices],
                        key=key, layer=layer, component=component_id,
                    ))
                component_id += 1
    return loops


def infer_street_position_topology(positions, forwards, tolerance=0.01):
    """Recover MatrixCity street positions and their five viewpoint rows."""
    positions = np.asarray(positions, dtype=np.float32)
    forwards = np.asarray(forwards, dtype=np.float32)
    groups = {}
    for row, position in enumerate(positions):
        key = tuple(np.round(position / float(tolerance)).astype(np.int64).tolist())
        groups.setdefault(key, []).append(row)
    position_rows, position_xyz, position_forwards = [], [], []
    for rows in groups.values():
        rows = np.asarray(rows, dtype=np.int64)
        unique_rows = []
        for row in rows:
            fw = forwards[row]
            if not any(np.dot(fw, forwards[old]) > 0.999 for old in unique_rows):
                unique_rows.append(int(row))
        position_rows.append(np.asarray(unique_rows, dtype=np.int64))
        position_xyz.append(positions[rows].mean(axis=0))
        position_forwards.append(forwards[unique_rows])
    return dict(
        position_rows=position_rows,
        positions=np.asarray(position_xyz, dtype=np.float32),
        forwards=position_forwards,
    )


@lru_cache(maxsize=16)
def topology(path, domain):
    """Cache only pose-derived arrays for immutable scenes, never open H5 handles."""
    with open_readonly(path) as file:
        poses = file["poses"][:].astype(np.float32)
    positions, forwards = poses[:, :3, 3], poses[:, :3, 2]
    if domain == "aerial":
        loops = infer_aerial_grid_loops(positions, forwards)
        return [_grid(loop) for loop in loops if len(loop["rows"]) >= 64]
    if domain != "street":
        raise ValueError(f"Unknown MatrixCity domain {domain}")
    street = infer_street_position_topology(positions, forwards)
    if len(street["positions"]) < 64:
        return None
    xy = street["positions"][:, :2].astype(np.float64)
    # Same distance threshold and neighbor order as the production walk.
    dist = np.linalg.norm(xy[:, None] - xy[None, :], axis=-1)
    nearest = np.where(dist > 1e-6, dist, np.inf).min(axis=1)
    radius = np.median(nearest[np.isfinite(nearest)]) * 1.5 + 1e-6
    adjacency = [np.flatnonzero((row > 1e-6) & (row <= radius)).tolist() for row in dist]
    valid = [i for i, neighbors in enumerate(adjacency) if neighbors]
    if not valid:
        return None
    vectors = []
    for fw in street["forwards"]:
        v = fw.astype(np.float64)
        vectors.append(v / np.maximum(np.linalg.norm(v, axis=1, keepdims=True), 1e-8))
    return xy, adjacency, valid, street["position_rows"], vectors


def _grid(loop):
    points = list(zip(loop["grid_r"].tolist(), loop["grid_c"].tolist()))
    lookup = {point: i for i, point in enumerate(points)}
    adjacency = [[lookup[(r + dr, c + dc)] for dr in (-1, 0, 1) for dc in (-1, 0, 1)
                  if (dr or dc) and (r + dr, c + dc) in lookup] for r, c in points]
    return loop["rows"], adjacency


def walk(path, domain, count, rng):
    graph = topology(path, domain)
    if not graph:
        raise ValueError(f"No eligible MatrixCity {domain} trajectory in {path}")
    if domain == "aerial":
        rows, adjacency = graph[int(rng.integers(len(graph)))]
        current = int(rng.integers(len(rows)))
    else:
        xy, adjacency, valid, rows, vectors = graph
        current = valid[int(rng.integers(len(valid)))]
        horizontal = [i for i, v in enumerate(vectors[current]) if abs(v[2]) < 0.5]
        slots = horizontal or list(range(len(rows[current])))
        direction = vectors[current][slots[int(rng.integers(len(slots)))]]
    previous = None
    result = []
    for _ in range(count):
        if domain == "street":
            # Camera slot order can change at intersections. Follow the physical direction.
            row = rows[current][np.argmax(vectors[current] @ direction)]
        else:
            row = rows[current]
        result.append(int(row))
        choices = [node for node in adjacency[current] if node != previous]
        if domain == "aerial":
            choices = choices or adjacency[current]
            nxt = choices[int(rng.integers(len(choices)))]
        elif not choices:
            nxt = previous
        elif previous is None or len(choices) == 1:
            nxt = choices[int(rng.integers(len(choices)))]
        else:
            incoming = xy[current] - xy[previous]
            incoming /= max(np.linalg.norm(incoming), 1e-8)
            dots = []
            for node in choices:
                step = xy[node] - xy[current]
                step /= max(np.linalg.norm(step), 1e-8)
                dots.append(float(np.dot(incoming, step)))
            nxt = choices.pop(int(np.argmax(dots)))
            if rng.random() < 0.5:
                nxt = choices[int(rng.integers(len(choices)))]
        previous, current = current, nxt
    return result
