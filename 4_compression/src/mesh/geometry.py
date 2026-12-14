"""Pure NumPy mesh geometry used by the neural compression pipeline."""

from __future__ import annotations

import math

import numpy as np
from scipy.spatial import cKDTree

# Barycentric samples used to compare a face patch with the original surface.
BARY = np.array([[1 / 3, 1 / 3, 1 / 3], [0.6, 0.2, 0.2], [0.2, 0.6, 0.2], [0.2, 0.2, 0.6]])
LAMBDA_NORMAL = 0.05


def face_normals_areas(V: np.ndarray, F: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Returns unit face normals and triangle areas."""
    c = np.cross(V[F[:, 1]] - V[F[:, 0]], V[F[:, 2]] - V[F[:, 0]])
    length = np.linalg.norm(c, axis=1)
    return c / np.maximum(length, 1e-20)[:, None], 0.5 * length


def edge_topology(F: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Builds unique edges and half-edge/face lookup tables.

    Returns:
        E: (n_edges, 2) sorted endpoint indices.
        inv: (3 * n_faces,) edge index for every half-edge.
        cnt: (n_edges,) number of incident faces (1 for boundary edges).
        hf: (3 * n_faces,) face index for every half-edge.
        ff: (n_edges,) one face index incident to every unique edge.
    """
    he = np.sort(np.concatenate([F[:, [0, 1]], F[:, [1, 2]], F[:, [2, 0]]]), axis=1)
    E, first, inv, cnt = np.unique(he, axis=0, return_index=True, return_inverse=True, return_counts=True)
    hf = np.tile(np.arange(len(F)), 3)
    return E, inv.reshape(-1), cnt, hf, hf[first]


def vertex_quadrics(V: np.ndarray, F: np.ndarray) -> np.ndarray:
    """Accumulates per-vertex 4x4 QEM quadrics (with boundary-plane terms)."""
    n, a = face_normals_areas(V, F)
    p = np.concatenate([n, -np.sum(n * V[F[:, 0]], axis=1, keepdims=True)], axis=1)
    K = a[:, None, None] * p[:, :, None] * p[:, None, :]
    Q = np.zeros((len(V), 4, 4))
    for k in range(3):
        np.add.at(Q, F[:, k], K)

    E, _, cnt, _, ff = edge_topology(F)
    boundary = np.where(cnt == 1)[0]
    if len(boundary):
        d = V[E[boundary, 1]] - V[E[boundary, 0]]
        m = np.cross(d, n[ff[boundary]])
        m /= np.maximum(np.linalg.norm(m, axis=1, keepdims=True), 1e-20)
        q = np.concatenate([m, -np.sum(m * V[E[boundary, 0]], axis=1, keepdims=True)], axis=1)
        Kb = 10.0 * np.sum(d * d, axis=1)[:, None, None] * q[:, :, None] * q[:, None, :]
        np.add.at(Q, E[boundary, 0], Kb)
        np.add.at(Q, E[boundary, 1], Kb)
    return Q


def placements(V: np.ndarray, Q: np.ndarray, E: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Returns the best collapse position and QEM cost for every edge."""
    Qe = Q[E[:, 0]] + Q[E[:, 1]]
    A, b = Qe[:, :3, :3], Qe[:, :3, 3]
    p0, p1 = V[E[:, 0]], V[E[:, 1]]
    mid = 0.5 * (p0 + p1)

    trace = np.trace(A, axis1=1, axis2=2)
    invertible = np.abs(np.linalg.det(A)) > 1e-6 * np.maximum(trace, 1e-30) ** 3
    optimal = mid.copy()
    if invertible.any():
        optimal[invertible] = np.linalg.solve(A[invertible], -b[invertible][:, :, None])[:, :, 0]
    too_far = np.linalg.norm(optimal - mid, axis=1) > np.linalg.norm(p1 - p0, axis=1)
    optimal[too_far] = mid[too_far]

    candidates = np.stack([optimal, mid, p0, p1], axis=1)
    homogeneous = np.concatenate([candidates, np.ones(candidates.shape[:2] + (1,))], axis=2)
    cost = np.einsum("eci,eij,ecj->ec", homogeneous, Qe, homogeneous)
    best = np.argmin(cost, axis=1)
    rows = np.arange(len(E))
    return candidates[rows, best], np.maximum(cost[rows, best], 0.0)


def graph_features(V: np.ndarray, F: np.ndarray, Q: np.ndarray) -> dict[str, np.ndarray | object]:
    """Computes per-vertex (13D) and per-edge (5D) features plus QEM placements."""
    n, a = face_normals_areas(V, F)
    E, inv, cnt, hf, ff = edge_topology(F)
    nv = len(V)

    vertex_normals = np.zeros((nv, 3))
    vertex_area = np.zeros(nv)
    angle_sum = np.zeros(nv)
    for k in range(3):
        i, j, opposite = F[:, k], F[:, (k + 1) % 3], F[:, (k + 2) % 3]
        u, w = V[j] - V[i], V[opposite] - V[i]
        cos = np.sum(u * w, 1) / np.maximum(np.linalg.norm(u, axis=1) * np.linalg.norm(w, axis=1), 1e-20)
        np.add.at(angle_sum, i, np.arccos(np.clip(cos, -1, 1)))
        np.add.at(vertex_normals, i, n * a[:, None])
        np.add.at(vertex_area, i, a / 3)
    vertex_normals /= np.maximum(np.linalg.norm(vertex_normals, axis=1, keepdims=True), 1e-20)

    dihedral = np.zeros(len(E))
    angle = np.arccos(np.clip(np.sum(n[hf] * n[ff[inv]], axis=1), -1, 1)) / np.pi
    np.maximum.at(dihedral, inv, angle)
    boundary = (cnt == 1).astype(float)
    length = np.linalg.norm(V[E[:, 1]] - V[E[:, 0]], axis=1)

    valence = np.zeros(nv)
    sum_length = np.zeros(nv)
    sum_dihedral = np.zeros(nv)
    max_dihedral = np.zeros(nv)
    vertex_boundary = np.zeros(nv)
    for k in range(2):
        i = E[:, k]
        np.add.at(valence, i, 1)
        np.add.at(sum_length, i, length)
        np.add.at(sum_dihedral, i, dihedral)
        np.maximum.at(max_dihedral, i, dihedral)
        np.maximum.at(vertex_boundary, i, boundary)
    valence = np.maximum(valence, 1)

    defect = np.clip(
        (np.where(vertex_boundary > 0, np.pi, 2 * np.pi) - angle_sum) / np.pi,
        -2,
        2,
    )
    X = np.column_stack(
        [
            V,
            vertex_normals,
            defect,
            sum_dihedral / valence,
            max_dihedral,
            valence / 6.0,
            np.log(sum_length / valence + 1e-6) / 5,
            np.log(vertex_area + 1e-8) / 10,
            vertex_boundary,
        ]
    )

    position, cost = placements(V, Q, E)
    log_q = np.log10(cost + 1e-10)
    Xe = np.column_stack(
        [
            np.log(length + 1e-6) / 5,
            dihedral,
            boundary,
            np.sum(vertex_normals[E[:, 0]] * vertex_normals[E[:, 1]], 1),
            log_q / 10,
        ]
    )
    return {
        "X": X.astype(np.float32),
        "E": E,
        "Xe": Xe.astype(np.float32),
        "logq": log_q.astype(np.float32),
        "pos": position,
    }


def vertex_faces(F: np.ndarray, nv: int) -> list[list[int]]:
    """Returns the list of face indices incident to every vertex."""
    vf: list[list[int]] = [[] for _ in range(nv)]
    for fi, face in enumerate(F.tolist()):
        for v in face:
            vf[v].append(fi)
    return vf


def collapse_round(
    V: np.ndarray,
    F: np.ndarray,
    Q: np.ndarray,
    E: np.ndarray,
    pos: np.ndarray,
    scores: np.ndarray,
    max_collapses: int,
    need_faces: int,
    strict: bool = True,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, int]:
    """Collapses an independent set of edges, lowest score first.

    Face-flip protection is always enabled.  ``strict`` additionally enforces
    the link condition, which keeps the mesh manifold for well-formed inputs.
    """
    vf = vertex_faces(F, len(V))
    face_list = F.tolist()
    locked = np.zeros(len(V), bool)
    remap = np.arange(len(V))
    V, Q = V.copy(), Q.copy()
    done = removed = 0

    for edge in np.argsort(scores, kind="stable"):
        if done >= max_collapses or removed >= need_faces:
            break
        u, v = int(E[edge, 0]), int(E[edge, 1])
        if locked[u] or locked[v]:
            continue

        fu, fv = set(vf[u]), set(vf[v])
        shared = fu & fv
        keep = list(fu ^ fv)
        if not keep:
            continue

        nu = {x for f in fu for x in face_list[f]} - {u, v}
        nv = {x for f in fv for x in face_list[f]} - {u, v}
        if strict:
            opposite = {x for f in shared for x in face_list[f]} - {u, v}
            if (nu & nv) != opposite:
                continue

        tri = F[keep]
        old = V[tri]
        new = old.copy()
        new[(tri == u) | (tri == v)] = pos[edge]
        cross_old = np.cross(old[:, 1] - old[:, 0], old[:, 2] - old[:, 0])
        cross_new = np.cross(new[:, 1] - new[:, 0], new[:, 2] - new[:, 0])
        norm_old = np.linalg.norm(cross_old, axis=1)
        norm_new = np.linalg.norm(cross_new, axis=1)
        if np.any((norm_old > 1e-12) & (np.sum(cross_old * cross_new, 1) <= 0.5 * norm_old * norm_new)):
            continue

        V[u] = pos[edge]
        Q[u] = Q[u] + Q[v]
        remap[v] = u
        locked[list(nu | nv | {u, v})] = True
        done += 1
        removed += len(shared)

    F2 = remap[F]
    good = (F2[:, 0] != F2[:, 1]) & (F2[:, 1] != F2[:, 2]) & (F2[:, 2] != F2[:, 0])
    F2 = F2[good]
    _, idx = np.unique(np.sort(F2, axis=1), axis=0, return_index=True)
    F2 = F2[np.sort(idx)]

    used = np.unique(F2)
    new_id = -np.ones(len(V), int)
    new_id[used] = np.arange(len(used))
    return V[used], new_id[F2], Q[used], done


def target_face_count(
    current_faces: int,
    keep: float,
    max_faces: int | None = None,
    min_faces: int = 4,
) -> int:
    """Resolves the absolute face target for a requested keep ratio."""
    target = min(keep * current_faces, max_faces if max_faces is not None else current_faces)
    return int(max(min(min_faces, current_faces), target))


def simplify(
    V: np.ndarray,
    F: np.ndarray,
    target_faces: int,
    score_fn=None,
    batch_frac: float = 0.08,
) -> tuple[np.ndarray, np.ndarray]:
    """Simplifies a mesh down to ``target_faces`` using QEM or a learned scorer."""
    V, F = np.array(V, float), np.array(F, int)
    Q = vertex_quadrics(V, F)
    strict = True
    target_faces = max(4, int(target_faces))

    while len(F) > target_faces:
        if score_fn is None:
            E = edge_topology(F)[0]
            pos, cost = placements(V, Q, E)
            scores = cost
        else:
            graph = graph_features(V, F, Q)
            E, pos = graph["E"], graph["pos"]
            scores = score_fn(graph)

        need = len(F) - target_faces
        k = max(1, int(math.ceil(min(need, batch_frac * len(F)) / 2)))
        V2, F2, Q2, done = collapse_round(V, F, Q, E, pos, scores, k, need, strict)
        if done == 0 or len(F2) < 4:
            if strict:
                strict = False  # last resort for non-manifold meshes
                continue
            break
        V, F, Q = V2, F2, Q2
        strict = True
    return V, F


def point_triangles(P: np.ndarray, T: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Squared point-to-triangle distance and nearest triangle index.

    Args:
        P: (p, 3) query points.
        T: (t, 3, 3) triangle corners.
    """
    a, b, c = T[:, 0], T[:, 1], T[:, 2]
    n = np.cross(b - a, c - a)
    n_sq = np.sum(n * n, axis=1)

    inside = np.ones((len(P), len(T)), bool)
    d_edge = np.full((len(P), len(T)), np.inf)
    for s, t in ((a, b), (b, c), (c, a)):
        d = t - s
        w = P[:, None, :] - s[None]
        inside &= np.einsum("pti,ti->pt", w, np.cross(n, d)) >= 0
        h = np.clip(np.einsum("pti,ti->pt", w, d) / np.maximum(np.sum(d * d, 1), 1e-20), 0, 1)
        r = w - h[..., None] * d[None]
        d_edge = np.minimum(d_edge, np.sum(r * r, axis=2))

    plane = np.einsum("pti,ti->pt", P[:, None, :] - a[None], n) ** 2 / np.maximum(n_sq, 1e-30)
    distances = np.where(inside & (n_sq > 1e-24), plane, d_edge)
    nearest = np.argmin(distances, axis=1)
    return distances[np.arange(len(P)), nearest], nearest


def patch_error(
    T: np.ndarray,
    P: np.ndarray,
    N: np.ndarray,
    tree: cKDTree,
    rng: np.random.Generator,
) -> tuple[float, float]:
    """Local symmetric surface error around a face patch."""
    del rng
    n = np.cross(T[:, 1] - T[:, 0], T[:, 2] - T[:, 0])
    area = np.linalg.norm(n, axis=1)
    n = n / np.maximum(area, 1e-20)[:, None]

    samples = np.einsum("bk,tkj->tbj", BARY, T).reshape(-1, 3)
    weights = np.repeat(area, len(BARY))
    forward = np.sum(tree.query(samples)[0] ** 2 * weights) / max(weights.sum(), 1e-20)
    if len(P) == 0:
        return forward, 0.5 * area.sum()

    d2, nearest = point_triangles(P, T)
    angle = np.arccos(np.clip(np.sum(N * n[nearest], axis=1), -1, 1))
    return forward + d2.mean() + LAMBDA_NORMAL * np.mean(angle**2), 0.5 * area.sum()


def edge_labels(
    V: np.ndarray,
    F: np.ndarray,
    graph: dict[str, np.ndarray | object],
    pts: np.ndarray,
    nrm: np.ndarray,
    tree: cKDTree,
    n_labels: int,
    seed: int = 0,
) -> tuple[np.ndarray, np.ndarray]:
    """Labels sampled edges with the log error increase relative to the original mesh."""
    rng = np.random.default_rng(seed)
    _, areas = face_normals_areas(V, F)
    total = max(areas.sum(), 1e-12)

    cdf = np.cumsum(areas) / total
    sample_faces = np.minimum(np.searchsorted(cdf, rng.random(60000)), len(F) - 1)
    sample_faces = np.concatenate([sample_faces, np.arange(len(F))])
    r1, r2 = np.sqrt(rng.random(len(sample_faces))), rng.random(len(sample_faces))
    samples = (
        (1 - r1)[:, None] * V[F[sample_faces, 0]]
        + (r1 * (1 - r2))[:, None] * V[F[sample_faces, 1]]
        + (r1 * r2)[:, None] * V[F[sample_faces, 2]]
    )

    subset = rng.choice(len(pts), min(30000, len(pts)), replace=False)
    owner = sample_faces[cKDTree(samples).query(pts[subset])[1]]
    order = np.argsort(owner)
    starts = np.searchsorted(owner[order], np.arange(len(F) + 1))
    face_pts = [subset[order[starts[f] : starts[f + 1]]] for f in range(len(F))]

    vf = vertex_faces(F, len(V))
    E = graph["E"]
    position = graph["pos"]
    chosen = rng.choice(len(E), min(n_labels, len(E)), replace=False)
    ids, targets = [], []

    for edge in chosen:
        u, v = E[edge]
        old = sorted(set(vf[u]) | set(vf[v]))
        keep = sorted(set(vf[u]) ^ set(vf[v]))
        if not keep:
            continue

        patch_points = np.concatenate([face_pts[f] for f in old])
        if len(patch_points) > 192:
            patch_points = rng.choice(patch_points, 192, replace=False)
        T0 = V[F[old]]
        tri = F[keep]
        T1 = V[tri].copy()
        T1[(tri == u) | (tri == v)] = position[edge]

        e0, a0 = patch_error(T0, pts[patch_points], nrm[patch_points], tree, rng)
        e1, _ = patch_error(T1, pts[patch_points], nrm[patch_points], tree, rng)
        ids.append(edge)
        targets.append(np.log10(a0 / total * max(e1 - e0, 0.0) + 1e-10))

    return np.array(ids, int), np.array(targets, np.float32)


def surface_error(
    V: np.ndarray,
    F: np.ndarray,
    pts: np.ndarray,
    nrm: np.ndarray,
    tree: cKDTree,
    chunk: int = 400,
) -> tuple[float, float]:
    """Returns (symmetric squared Chamfer, angular RMSE in degrees) on fixed samples."""
    T = V[F]
    n, a = face_normals_areas(V, F)
    d2 = np.empty(len(pts))
    idx = np.empty(len(pts), int)
    for start in range(0, len(pts), chunk):
        d2[start : start + chunk], idx[start : start + chunk] = point_triangles(pts[start : start + chunk], T)

    rng = np.random.default_rng(3)
    fid = rng.choice(len(F), len(pts), p=a / a.sum())
    r1, r2 = np.sqrt(rng.random(len(pts))), rng.random(len(pts))
    samples = (1 - r1)[:, None] * T[fid, 0] + (r1 * (1 - r2))[:, None] * T[fid, 1] + (r1 * r2)[:, None] * T[fid, 2]
    angle = np.degrees(np.arccos(np.clip(np.sum(nrm * n[idx], axis=1), -1, 1)))
    return d2.mean() + np.mean(tree.query(samples)[0] ** 2), np.sqrt(np.mean(angle**2))


def roughness(V: np.ndarray, F: np.ndarray) -> float:
    """Mean angle between adjacent faces in degrees; grows when the mesh crumples."""
    n, _ = face_normals_areas(V, F)
    E, inv, _, hf, ff = edge_topology(F)
    other = hf != ff[inv]
    if not other.any():
        return 0.0
    return float(np.degrees(np.arccos(np.clip(np.sum(n[hf[other]] * n[ff[inv[other]]], axis=1), -1, 1))).mean())
