"""Pure-Python automatic joint suggestion from world-space body face descriptors.

No Qt or pythonocc imports are required; callers pass a list of body records
with world-space face descriptors in meters (as produced by
``core.feature_descriptors.describe_face``).

Heuristics:
- Coaxial cylinders (axes parallel within ~1.5 deg, axis lines collinear within
  model-scaled tolerance, radii within ~5% or small clearance, axial overlap > 0):
  classified as ``REVOLUTE`` by default, or ``CYLINDRICAL`` when the axial
  overlap is long relative to the radius (``overlap / radius > 4.0``) and no
  opposing coplanar plane contact between the same two bodies constrains motion
  along that axis.
- Concentric spheres (centers within tolerance, radii close): ``SPHERICAL``.
- Coplanar opposing planes in contact (antiparallel normals, plane gap within
  tolerance, overlapping bounds / nearby centroids): candidate ``PLANAR``
  with lower confidence.
"""

from __future__ import annotations

import math
from typing import Dict, Iterable, List, Optional, Sequence, Tuple

import numpy as np


def _unit(v: Sequence[float]) -> Optional[np.ndarray]:
    arr = np.asarray(v, dtype=float)
    if arr.shape != (3,) or not np.isfinite(arr).all():
        return None
    n = float(np.linalg.norm(arr))
    if n < 1e-12:
        return None
    return arr / n


def _body_bbox(body_entry: dict) -> Optional[Tuple[np.ndarray, np.ndarray]]:
    bmin = body_entry.get("bbox_min")
    bmax = body_entry.get("bbox_max")
    if bmin is not None and bmax is not None:
        return np.asarray(bmin, dtype=float), np.asarray(bmax, dtype=float)

    pts = []
    for f in body_entry.get("faces", ()):
        if "bbox_min_meters" in f and "bbox_max_meters" in f:
            pts.append(np.asarray(f["bbox_min_meters"], dtype=float))
            pts.append(np.asarray(f["bbox_max_meters"], dtype=float))
        elif "center_meters" in f:
            c = np.asarray(f["center_meters"], dtype=float)
            r = float(f.get("radius_meters", 0.0))
            area = float(f.get("area_m2", 0.0))
            pad = max(r, math.sqrt(max(area, 0.0)) * 0.5)
            pts.append(c - pad)
            pts.append(c + pad)
    if not pts:
        return None
    arr = np.vstack(pts)
    return arr.min(axis=0), arr.max(axis=0)


def _bboxes_overlap(
    min1: np.ndarray, max1: np.ndarray, min2: np.ndarray, max2: np.ndarray, margin: float
) -> bool:
    return bool(np.all(max1 + margin >= min2) and np.all(max2 + margin >= min1))


def _cylinder_interval_on_axis(face: dict, axis_u: np.ndarray) -> Tuple[float, float]:
    """Return ``(t_min, t_max)`` projection of a cylinder face onto unit axis ``axis_u``."""
    loc = np.asarray(face.get("axis_location_meters", face["center_meters"]), dtype=float)
    d = _unit(face["axis_direction"])
    if d is None:
        d = axis_u

    extent = face.get("axis_extent_meters")
    if extent is not None and len(extent) == 2:
        p1 = loc + float(extent[0]) * d
        p2 = loc + float(extent[1]) * d
        t1 = float(np.dot(p1, axis_u))
        t2 = float(np.dot(p2, axis_u))
        return (min(t1, t2), max(t1, t2))

    if "bbox_min_meters" in face and "bbox_max_meters" in face:
        bmin = np.asarray(face["bbox_min_meters"], dtype=float)
        bmax = np.asarray(face["bbox_max_meters"], dtype=float)
        # Fast min/max dot of an axis-aligned box with axis_u
        t_lo = float(np.dot(np.where(axis_u >= 0.0, bmin, bmax), axis_u))
        t_hi = float(np.dot(np.where(axis_u >= 0.0, bmax, bmin), axis_u))
        return (t_lo, t_hi)

    center = np.asarray(face["center_meters"], dtype=float)
    t_c = float(np.dot(center, axis_u))
    length = face.get("length_meters")
    if length is None:
        r = float(face.get("radius_meters", 0.0))
        area = float(face.get("area_m2", 0.0))
        if r > 1e-12 and area > 0.0:
            length = area / (2.0 * math.pi * r)
        else:
            length = 0.0
    half = 0.5 * max(float(length), 0.0)
    return (t_c - half, t_c + half)


def _canonical_axis_key(point: np.ndarray, direction: np.ndarray, pos_step: float) -> Tuple:
    """Quantize an undirected 3D line ``(point, direction)`` for deduplication."""
    u = direction.copy()
    # Canonical sign: largest-magnitude component positive
    idx = int(np.argmax(np.abs(u)))
    if u[idx] < 0.0:
        u = -u
    # Foot of perpendicular from origin to the line
    foot = point - float(np.dot(point, u)) * u
    q_dir = tuple(int(round(float(x) * 20.0)) for x in u)
    step = max(pos_step, 1e-4)
    q_foot = tuple(int(round(float(x) / step)) for x in foot)
    return (q_dir, q_foot)


def _canonical_point_key(point: np.ndarray, pos_step: float) -> Tuple:
    step = max(pos_step, 1e-4)
    return tuple(int(round(float(x) / step)) for x in point)


def suggest_joints(
    bodies_data: Sequence[dict],
    min_confidence: float = 0.3,
    body_ids: Optional[Iterable[int]] = None,
) -> List[dict]:
    """Identify candidate kinematic joints from mating geometry between distinct bodies.

    Args:
        bodies_data: Sequence of dicts with keys ``body_id``, ``faces`` (world-space
            face descriptors in meters), and optional ``name``, ``bbox_min``, ``bbox_max``.
        min_confidence: Minimum confidence threshold in ``[0, 1]``.
        body_ids: Optional filter of body IDs. If 2+ IDs are given, both bodies of a pair
            must be in ``body_ids``; if 1 ID is given, at least one body must match.

    Returns:
        Sorted, deduplicated list of suggestion dicts.
    """
    if not bodies_data:
        return []

    filter_set = None if body_ids is None else {int(bid) for bid in body_ids}

    # Pre-extract bboxes and partition faces by surface type for speed.
    parsed = []
    all_mins = []
    all_maxs = []
    for entry in bodies_data:
        bid = int(entry["body_id"])
        bbox = _body_bbox(entry)
        if bbox is not None:
            all_mins.append(bbox[0])
            all_maxs.append(bbox[1])

        cyls = []
        sphs = []
        planes = []
        for f in entry.get("faces", ()):
            stype = f.get("surface_type")
            if stype == "cylinder" and "axis_direction" in f and "radius_meters" in f:
                u = _unit(f["axis_direction"])
                r = float(f["radius_meters"])
                if u is not None and r > 1e-9:
                    loc = np.asarray(f.get("axis_location_meters", f["center_meters"]), dtype=float)
                    cyls.append((f, loc, u, r))
            elif stype == "sphere" and "radius_meters" in f:
                r = float(f["radius_meters"])
                if r > 1e-9:
                    c = np.asarray(f.get("sphere_center_meters", f["center_meters"]), dtype=float)
                    sphs.append((f, c, r))
            elif stype == "plane" and "normal" in f and "center_meters" in f:
                n = _unit(f["normal"])
                if n is not None:
                    c = np.asarray(f["center_meters"], dtype=float)
                    planes.append((f, c, n))
        parsed.append({
            "body_id": bid,
            "name": entry.get("name", f"Body_{bid}"),
            "bbox": bbox,
            "cyls": cyls,
            "sphs": sphs,
            "planes": planes,
        })

    if all_mins and all_maxs:
        global_min = np.vstack(all_mins).min(axis=0)
        global_max = np.vstack(all_maxs).max(axis=0)
        model_size = float(np.linalg.norm(global_max - global_min))
    else:
        model_size = 1.0
    if not math.isfinite(model_size) or model_size < 1e-6:
        model_size = 1.0

    cos_angle_tol = math.cos(math.radians(1.5))
    dist_tol = max(1e-4, min(0.005 * model_size, 0.02))
    bbox_margin = max(dist_tol * 2.0, 0.01 * model_size)
    dedupe_pos_step = max(dist_tol * 2.0, 1e-3)

    candidates: List[Tuple[Tuple, dict]] = []

    n_bodies = len(parsed)
    for i in range(n_bodies):
        b1 = parsed[i]
        for j in range(i + 1, n_bodies):
            b2 = parsed[j]
            bid1, bid2 = b1["body_id"], b2["body_id"]
            if bid1 == bid2:
                continue
            if filter_set is not None:
                if len(filter_set) == 1:
                    if bid1 not in filter_set and bid2 not in filter_set:
                        continue
                else:
                    if bid1 not in filter_set or bid2 not in filter_set:
                        continue

            if b1["bbox"] is not None and b2["bbox"] is not None:
                if not _bboxes_overlap(b1["bbox"][0], b1["bbox"][1], b2["bbox"][0], b2["bbox"][1], bbox_margin):
                    continue

            pair_key = (min(bid1, bid2), max(bid1, bid2))

            # --- 1. Coplanar opposing planes in contact (also used for axial-stop check) ---
            plane_contact_normals: List[np.ndarray] = []
            plane_tol = max(1e-4, 0.002 * model_size)
            for f1, c1, n1 in b1["planes"]:
                a1 = max(float(f1.get("area_m2", 0.0)), 0.0)
                has_bb1 = "bbox_min_meters" in f1 and "bbox_max_meters" in f1
                bb1_min = np.asarray(f1["bbox_min_meters"], dtype=float) if has_bb1 else None
                bb1_max = np.asarray(f1["bbox_max_meters"], dtype=float) if has_bb1 else None
                for f2, c2, n2 in b2["planes"]:
                    if float(np.dot(n1, n2)) > -cos_angle_tol:
                        continue
                    diff = c2 - c1
                    gap = abs(float(np.dot(diff, n1)))
                    if gap > plane_tol:
                        continue
                    a2 = max(float(f2.get("area_m2", 0.0)), 0.0)
                    has_bb2 = "bbox_min_meters" in f2 and "bbox_max_meters" in f2
                    if has_bb1 and has_bb2:
                        bb2_min = np.asarray(f2["bbox_min_meters"], dtype=float)
                        bb2_max = np.asarray(f2["bbox_max_meters"], dtype=float)
                        if not _bboxes_overlap(bb1_min, bb1_max, bb2_min, bb2_max, plane_tol * 2.0):
                            continue
                        in_plane_dist = float(np.linalg.norm(diff - float(np.dot(diff, n1)) * n1))
                        char_span = max(
                            float(np.linalg.norm(bb1_max - bb1_min)) + float(np.linalg.norm(bb2_max - bb2_min)),
                            1e-6,
                        )
                    else:
                        in_plane_dist = float(np.linalg.norm(diff - float(np.dot(diff, n1)) * n1))
                        char_span = math.sqrt(a1) + math.sqrt(a2)
                        if char_span <= 1e-9:
                            char_span = max(0.05 * model_size, 1e-3)
                        if in_plane_dist > char_span:
                            continue

                    plane_contact_normals.append(n1)
                    conf = 0.55 - 0.15 * (gap / max(plane_tol, 1e-9)) - 0.10 * min(in_plane_dist / max(char_span, 1e-9), 1.0)
                    conf = max(0.0, min(1.0, conf))
                    if conf >= min_confidence:
                        dedupe_key = (pair_key, "plane", _canonical_axis_key(0.5 * (c1 + c2), n1, dedupe_pos_step))
                        candidates.append((
                            dedupe_key,
                            {
                                "joint_type": "PLANAR",
                                "body1_id": bid1,
                                "body2_id": bid2,
                                "feature1": {"kind": "face", "body_id": bid1, "index": int(f1["face_index"])},
                                "feature2": {"kind": "face", "body_id": bid2, "index": int(f2["face_index"])},
                                "confidence": round(conf, 4),
                                "reason": (
                                    f"Coplanar opposing planes in contact (gap {gap*1000:.2f} mm, planar mate) "
                                    f"between {b1['name']} face {f1['face_index']} and {b2['name']} face {f2['face_index']}"
                                ),
                            },
                        ))

            # --- 2. Coaxial cylinders -> REVOLUTE / CYLINDRICAL ---
            for f1, loc1, u1, r1 in b1["cyls"]:
                for f2, loc2, u2, r2 in b2["cyls"]:
                    dot_u = abs(float(np.dot(u1, u2)))
                    if dot_u < cos_angle_tol:
                        continue
                    r_min = min(r1, r2)
                    r_max = max(r1, r2)
                    rel_r_diff = (r_max - r_min) / max(r_max, 1e-9)
                    abs_r_diff = r_max - r_min
                    if rel_r_diff > 0.05 and abs_r_diff > max(2e-4, 0.002 * model_size):
                        continue

                    axis_tol = max(1e-4, 0.02 * r_min, 0.002 * model_size)
                    delta = loc2 - loc1
                    perp = delta - float(np.dot(delta, u1)) * u1
                    axis_offset = float(np.linalg.norm(perp))
                    if axis_offset > axis_tol:
                        continue

                    lo1, hi1 = _cylinder_interval_on_axis(f1, u1)
                    lo2, hi2 = _cylinder_interval_on_axis(f2, u1)
                    overlap = min(hi1, hi2) - max(lo1, lo2)
                    if overlap <= 0.0:
                        continue

                    # Heuristic: long overlap relative to radius with no axial planar stop -> CYLINDRICAL
                    has_axial_stop = any(abs(float(np.dot(pn, u1))) >= cos_angle_tol for pn in plane_contact_normals)
                    len1 = max(hi1 - lo1, 0.0)
                    len2 = max(hi2 - lo2, 0.0)
                    if (overlap / max(r_max, 1e-9) > 4.0) and (min(len1, len2) / max(r_max, 1e-9) > 4.0) and not has_axial_stop:
                        jtype = "CYLINDRICAL"
                    else:
                        jtype = "REVOLUTE"

                    angle_err = math.acos(min(1.0, dot_u))
                    conf = (
                        0.95
                        - 0.15 * min(axis_offset / max(axis_tol, 1e-9), 1.0)
                        - 0.10 * min(rel_r_diff / 0.05, 1.0)
                        - 0.05 * min(angle_err / math.radians(1.5), 1.0)
                    )
                    conf = max(0.0, min(1.0, conf))
                    if conf >= min_confidence:
                        mid_t = 0.5 * (max(lo1, lo2) + min(hi1, hi2))
                        axis_pt = loc1 + (mid_t - float(np.dot(loc1, u1))) * u1
                        dedupe_key = (pair_key, "axis", _canonical_axis_key(axis_pt, u1, dedupe_pos_step))
                        candidates.append((
                            dedupe_key,
                            {
                                "joint_type": jtype,
                                "body1_id": bid1,
                                "body2_id": bid2,
                                "feature1": {"kind": "face", "body_id": bid1, "index": int(f1["face_index"])},
                                "feature2": {"kind": "face", "body_id": bid2, "index": int(f2["face_index"])},
                                "confidence": round(conf, 4),
                                "reason": (
                                    f"Coaxial cylinders (r={r1*1000:.2f}/{r2*1000:.2f} mm, "
                                    f"overlap={overlap*1000:.2f} mm, offset={axis_offset*1000:.2f} mm) "
                                    f"between {b1['name']} face {f1['face_index']} and {b2['name']} face {f2['face_index']}"
                                ),
                            },
                        ))

            # --- 3. Concentric spheres -> SPHERICAL ---
            for f1, c1, r1 in b1["sphs"]:
                for f2, c2, r2 in b2["sphs"]:
                    r_min = min(r1, r2)
                    r_max = max(r1, r2)
                    rel_r_diff = (r_max - r_min) / max(r_max, 1e-9)
                    abs_r_diff = r_max - r_min
                    if rel_r_diff > 0.05 and abs_r_diff > max(2e-4, 0.002 * model_size):
                        continue
                    center_tol = max(1e-4, 0.02 * r_min, 0.002 * model_size)
                    cdist = float(np.linalg.norm(c2 - c1))
                    if cdist > center_tol:
                        continue
                    conf = (
                        0.92
                        - 0.15 * min(cdist / max(center_tol, 1e-9), 1.0)
                        - 0.10 * min(rel_r_diff / 0.05, 1.0)
                    )
                    conf = max(0.0, min(1.0, conf))
                    if conf >= min_confidence:
                        mid_c = 0.5 * (c1 + c2)
                        dedupe_key = (pair_key, "sphere", _canonical_point_key(mid_c, dedupe_pos_step))
                        candidates.append((
                            dedupe_key,
                            {
                                "joint_type": "SPHERICAL",
                                "body1_id": bid1,
                                "body2_id": bid2,
                                "feature1": {"kind": "face", "body_id": bid1, "index": int(f1["face_index"])},
                                "feature2": {"kind": "face", "body_id": bid2, "index": int(f2["face_index"])},
                                "confidence": round(conf, 4),
                                "reason": (
                                    f"Concentric spheres (r={r1*1000:.2f}/{r2*1000:.2f} mm, "
                                    f"center offset={cdist*1000:.2f} mm) "
                                    f"between {b1['name']} face {f1['face_index']} and {b2['name']} face {f2['face_index']}"
                                ),
                            },
                        ))

    # Dedupe: keep highest-confidence candidate per (body_pair, axis/center)
    best_by_key: Dict[Tuple, dict] = {}
    for key, sugg in candidates:
        existing = best_by_key.get(key)
        if existing is None or sugg["confidence"] > existing["confidence"]:
            best_by_key[key] = sugg

    # Sort by confidence descending, then deterministic tie-breakers
    results = sorted(
        best_by_key.values(),
        key=lambda s: (-s["confidence"], s["body1_id"], s["body2_id"], s["feature1"]["index"], s["feature2"]["index"]),
    )
    for idx, sugg in enumerate(results, start=1):
        sugg["id"] = f"sugg_{idx}"
    return results
