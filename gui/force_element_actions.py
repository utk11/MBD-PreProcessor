"""Shared creation, editing, deletion, and serialization for compliant force elements.

Used by both GUI dialogs and ``ApplicationControlBridge`` so interactive and
programmatic paths always produce identical ``ForceElement`` instances, markers,
tree entries, and viewer graphics.
"""

from __future__ import annotations

from typing import Optional, Sequence, Tuple

import numpy as np

from core.data_structures import Frame
from core.force_elements import (
    Bushing,
    ForceElement,
    SpringDamper,
    TorsionalSpringDamper,
    capture_element_markers,
)
from core.joint_factory import resolve_frame
from core.transforms import attachment_world_frame, body_world_pose


def _body(window, body_id: int):
    body = window.document.body_by_id(int(body_id))
    if body is None:
        raise ValueError(f"Body {body_id} does not exist.")
    return body


def validate_endpoint_body(window, body_id: int) -> None:
    if int(body_id) != -1:
        _body(window, int(body_id))


def endpoint_pose(window, body_id: int) -> Tuple[np.ndarray, np.ndarray]:
    bid = int(body_id)
    if bid == -1:
        return window._body_pose_tuple(-1)
    body = _body(window, bid)
    if window.document.state is not None:
        pose = window.document.state.get_body_pose(bid)
        if pose is not None:
            return pose.origin.copy(), pose.rotation_matrix.copy()
    return body_world_pose(body)


def resolve_frame_for_body(window, body_id: int, frame_name: str) -> Frame:
    bid = int(body_id)
    if hasattr(window, "_joint_frames_for_body"):
        opts = {opt.name: opt for opt in window._joint_frames_for_body(bid)}
        if frame_name in opts:
            bodies_by_id = {
                -1: getattr(window, "ground_body", None),
                **{int(b.id): b for b in window.document.bodies},
            }
            return resolve_frame(
                opts[frame_name],
                bodies_by_id.get(bid),
                ground_pose=endpoint_pose(window, bid),
            )
        raise ValueError(
            f"Frame '{frame_name}' not available for body {bid}. Available: {list(opts)}"
        )

    # Fallback for minimal/headless window (e.g. ControlWindow in tests)
    if frame_name in window.document.frames:
        parent = window.document.frame_to_body.get(frame_name)
        if parent is not None and int(parent) != bid:
            raise ValueError(f"Frame '{frame_name}' belongs to body {parent}, not body {bid}.")
        coords = window.document.frame_coordinates.get(frame_name, "world")
        owner = None if (parent is None or int(parent) == -1) else _body(window, int(parent))
        world = attachment_world_frame(window.document.frames[frame_name], owner, coords)
        return Frame(
            np.array(world.origin, copy=True),
            np.array(world.rotation_matrix, copy=True),
            frame_name,
        )
    if bid == -1 and frame_name == "World Frame":
        p, R = endpoint_pose(window, -1)
        return Frame(np.array(p, copy=True), np.array(R, copy=True), frame_name)
    if bid != -1:
        body = _body(window, bid)
        if body.local_frame is not None and body.local_frame.name == frame_name:
            p, R = endpoint_pose(window, bid)
            return Frame(np.array(p, copy=True), np.array(R, copy=True), frame_name)
    raise ValueError(f"Frame '{frame_name}' not available for body {bid}.")


def resolve_single_element_frame(window, body1_id: int, body2_id: int, frame_name: str) -> Frame:
    for bid in (int(body1_id), int(body2_id), -1):
        try:
            return resolve_frame_for_body(window, bid, frame_name)
        except ValueError:
            pass
    if frame_name in window.document.frames:
        parent = window.document.frame_to_body.get(frame_name)
        coords = window.document.frame_coordinates.get(frame_name, "world")
        owner = (
            None
            if (parent is None or int(parent) == -1)
            else window.document.body_by_id(int(parent))
        )
        world = attachment_world_frame(window.document.frames[frame_name], owner, coords)
        return Frame(
            np.array(world.origin, copy=True),
            np.array(world.rotation_matrix, copy=True),
            frame_name,
        )
    raise ValueError(f"Frame '{frame_name}' not found.")


def _check_name_available(window, name: str, replace_name: Optional[str]) -> str:
    clean = str(name).strip()
    if not clean:
        raise ValueError("Force element name cannot be empty.")
    existing = window.document.force_elements
    if clean in existing and clean != replace_name:
        raise ValueError(f"Force element '{clean}' already exists.")
    return clean


def _commit_element(window, element: ForceElement, replace_name: Optional[str] = None) -> ForceElement:
    doc = window.document
    renderer = getattr(window, "force_element_renderer", None)
    if replace_name is not None and replace_name in doc.force_elements:
        doc.delete_force_element(replace_name)
        if renderer is not None:
            renderer.remove_element(replace_name, update_viewer=False)

    doc.add_force_element(element)
    if renderer is not None:
        renderer.render_element(
            element,
            bodies=doc.bodies,
            ground_body=getattr(window, "ground_body", None),
        )
    body_tree = getattr(window, "body_tree", None)
    if body_tree is not None and hasattr(body_tree, "update_force_elements_list"):
        body_tree.update_force_elements_list(doc.force_elements.values())
    player = getattr(window, "dynamics_player", None)
    if player is not None and hasattr(player, "mark_session_dirty"):
        player.mark_session_dirty()
    return element


def create_spring_damper(
    window,
    *,
    name: str,
    body1_id: int,
    body2_id: int,
    frame1_name: str,
    frame2_name: str,
    stiffness: float,
    damping: float = 0.0,
    free_length: Optional[float] = None,
    preload: float = 0.0,
    replace_name: Optional[str] = None,
) -> SpringDamper:
    clean = _check_name_available(window, name, replace_name)
    b1 = int(body1_id)
    b2 = int(body2_id)
    validate_endpoint_body(window, b1)
    validate_endpoint_body(window, b2)
    world1 = resolve_frame_for_body(window, b1, str(frame1_name))
    world2 = resolve_frame_for_body(window, b2, str(frame2_name))
    el = SpringDamper(
        name=clean,
        body1_id=b1,
        body2_id=b2,
        frame1=world1,
        frame2=world2,
        stiffness=float(stiffness),
        damping=float(damping),
        free_length=None if free_length is None else float(free_length),
        preload=float(preload),
    )
    capture_element_markers(el, endpoint_pose(window, b1), endpoint_pose(window, b2))
    el.marker1_source = str(frame1_name)
    el.marker2_source = str(frame2_name)
    return _commit_element(window, el, replace_name=replace_name)


def create_torsional_spring(
    window,
    *,
    name: str,
    body1_id: int,
    body2_id: int,
    frame_name: str,
    axis: str = "+Z",
    stiffness: float = 0.0,
    damping: float = 0.0,
    free_angle: float = 0.0,
    preload: float = 0.0,
    replace_name: Optional[str] = None,
) -> TorsionalSpringDamper:
    clean = _check_name_available(window, name, replace_name)
    b1 = int(body1_id)
    b2 = int(body2_id)
    validate_endpoint_body(window, b1)
    validate_endpoint_body(window, b2)
    world_f = resolve_single_element_frame(window, b1, b2, str(frame_name))
    el = TorsionalSpringDamper(
        name=clean,
        body1_id=b1,
        body2_id=b2,
        frame=world_f,
        axis=str(axis),
        stiffness=float(stiffness),
        damping=float(damping),
        free_angle=float(free_angle),
        preload=float(preload),
    )
    capture_element_markers(el, endpoint_pose(window, b1), endpoint_pose(window, b2))
    el.marker1_source = str(frame_name)
    el.marker2_source = str(frame_name)
    return _commit_element(window, el, replace_name=replace_name)


def create_bushing(
    window,
    *,
    name: str,
    body1_id: int,
    body2_id: int,
    frame_name: str,
    translational_stiffness: Sequence[float],
    translational_damping: Sequence[float],
    rotational_stiffness: Sequence[float],
    rotational_damping: Sequence[float],
    preload_force: Optional[Sequence[float]] = None,
    preload_torque: Optional[Sequence[float]] = None,
    replace_name: Optional[str] = None,
) -> Bushing:
    clean = _check_name_available(window, name, replace_name)
    b1 = int(body1_id)
    b2 = int(body2_id)
    validate_endpoint_body(window, b1)
    validate_endpoint_body(window, b2)
    world_f = resolve_single_element_frame(window, b1, b2, str(frame_name))
    el = Bushing(
        name=clean,
        body1_id=b1,
        body2_id=b2,
        frame=world_f,
        translational_stiffness=translational_stiffness,
        translational_damping=translational_damping,
        rotational_stiffness=rotational_stiffness,
        rotational_damping=rotational_damping,
        preload_force=preload_force,
        preload_torque=preload_torque,
    )
    capture_element_markers(el, endpoint_pose(window, b1), endpoint_pose(window, b2))
    el.marker1_source = str(frame_name)
    el.marker2_source = str(frame_name)
    return _commit_element(window, el, replace_name=replace_name)


def delete_force_element(window, name: str) -> str:
    clean = str(name)
    doc = window.document
    if clean not in doc.force_elements:
        raise ValueError(f"Force element '{clean}' does not exist.")
    doc.delete_force_element(clean)
    renderer = getattr(window, "force_element_renderer", None)
    if renderer is not None:
        renderer.remove_element(clean)
    body_tree = getattr(window, "body_tree", None)
    if body_tree is not None and hasattr(body_tree, "update_force_elements_list"):
        body_tree.update_force_elements_list(doc.force_elements.values())
    player = getattr(window, "dynamics_player", None)
    if player is not None and hasattr(player, "mark_session_dirty"):
        player.mark_session_dirty()
    return clean


def serialize_force_element(el: ForceElement) -> dict:
    rec = {
        "name": el.name,
        "type": el.element_type,
        "body1_id": el.body1_id,
        "body2_id": el.body2_id,
    }
    if isinstance(el, SpringDamper):
        rec.update({
            "stiffness": el.stiffness,
            "damping": el.damping,
            "free_length": el.free_length,
            "preload": el.preload,
        })
    elif isinstance(el, TorsionalSpringDamper):
        rec.update({
            "axis": el.axis,
            "stiffness": el.stiffness,
            "damping": el.damping,
            "free_angle": el.free_angle,
            "preload": el.preload,
        })
    elif isinstance(el, Bushing):
        rec.update({
            "translational_stiffness": el.translational_stiffness,
            "translational_damping": el.translational_damping,
            "rotational_stiffness": el.rotational_stiffness,
            "rotational_damping": el.rotational_damping,
            "preload_force": el.preload_force,
            "preload_torque": el.preload_torque,
        })
    return rec
