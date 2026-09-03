"""MJCF helpers shared by the backflip and football tasks.

The upstream Open Duck Mini v2 model only carries collision geometry on the two TPU soles.
For acrobatics and ball play we need more:

* head / torso floor contact must exist so that a crash can terminate the episode,
* a ball has to be able to hit the feet, shins, trunk and head.

Rather than duplicating the 30 kB robot file, this module patches the upstream XML in memory
(adds hidden primitive collision geoms, fixes contact bitmasks) and registers the result in the
asset dictionary under :data:`ROBOT_COLLISION_XML`, so scene files can simply ``<include>`` it.

Contact bitmask convention. MuJoCo collides two geoms iff
``(contype_a & conaffinity_b) or (contype_b & conaffinity_a)``. We use bit 0 for "floor world"
and bit 1 for "ball world":

======================  =======  ===========  =================================
geom                    contype  conaffinity  collides with
======================  =======  ===========  =================================
floor (scene file)      1        0            everything with conaffinity bit 0
ball (football scene)   2        1            floor, plus everything with conaffinity bit 1
sole meshes             0        1            floor only (sphere-mesh contacts are avoided)
foot boxes, shins       0        2            ball only (they must not alter walking contacts)
head sphere, trunk      0        3            floor and ball
======================  =======  ===========  =================================

All robot geoms have ``contype=0`` so the robot never self-collides.
"""

from __future__ import annotations

import functools
import xml.etree.ElementTree as ET
from typing import Dict, Optional

import mujoco
import numpy as np

from playground.open_duck_mini_v2 import base, constants

ROBOT_XML = "open_duck_mini_v2.xml"
ROBOT_COLLISION_XML = "open_duck_mini_v2_collision.xml"

# Names of the primitive collision geoms added by :func:`build_collision_robot_xml`.
HEAD_GEOM = "head_collision"
TRUNK_GEOM = "trunk_collision"
FOOT_GEOMS = ("left_foot_box", "right_foot_box")
SHIN_GEOMS = ("left_thigh_capsule", "left_shin_capsule", "right_thigh_capsule", "right_shin_capsule")
BALL_CONTACT_GEOMS = FOOT_GEOMS + SHIN_GEOMS + (HEAD_GEOM, TRUNK_GEOM)

_HIDDEN_GROUP = "3"  # geom group 3 is not rendered by default
_RGBA = "0.2 0.6 1.0 0.35"


def _fmt(values) -> str:
    return " ".join(f"{float(v):.5f}" for v in np.asarray(values).ravel())


@functools.lru_cache(maxsize=1)
def nominal_model() -> mujoco.MjModel:
    """The unpatched upstream flat-terrain model (used to measure link geometry)."""
    xml = constants.FLAT_TERRAIN_XML.read_text()
    return mujoco.MjModel.from_xml_string(xml, assets=base.get_assets())


def body_mesh_aabb(model: mujoco.MjModel, body_name: str, mesh_names: Optional[set] = None):
    """Axis-aligned bounding box (min, max) of a body's visual meshes, in the body frame."""
    body_id = model.body(body_name).id
    pts = []
    for g in range(model.ngeom):
        if model.geom_bodyid[g] != body_id or model.geom_type[g] != mujoco.mjtGeom.mjGEOM_MESH:
            continue
        mesh_id = model.geom_dataid[g]
        if mesh_names is not None and model.mesh(mesh_id).name not in mesh_names:
            continue
        v0, nv = model.mesh_vertadr[mesh_id], model.mesh_vertnum[mesh_id]
        rot = np.zeros(9)
        mujoco.mju_quat2Mat(rot, model.geom_quat[g])
        pts.append(model.mesh_vert[v0 : v0 + nv] @ rot.reshape(3, 3).T + model.geom_pos[g])
    if not pts:
        raise ValueError(f"body {body_name!r} has no visual meshes")
    pts = np.vstack(pts)
    return pts.min(axis=0), pts.max(axis=0)


def _capsule_along_longest_axis(lo, hi, radius_scale=1.0):
    """Capsule fromto/size covering an AABB along its longest axis."""
    center = (lo + hi) / 2
    half = (hi - lo) / 2
    axis = int(np.argmax(half))
    radius = float(np.delete(half, axis).min()) * radius_scale
    a, b = center.copy(), center.copy()
    a[axis] = lo[axis] + radius
    b[axis] = hi[axis] - radius
    if b[axis] < a[axis]:  # degenerate: fall back to a sphere-like capsule
        a[axis] = b[axis] = center[axis]
    return a, b, radius


def _add_geom(body: ET.Element, name: str, conaffinity: int, **attrs) -> ET.Element:
    geom = ET.SubElement(body, "geom")
    geom.set("name", name)
    geom.set("contype", "0")
    geom.set("conaffinity", str(conaffinity))
    geom.set("group", _HIDDEN_GROUP)
    geom.set("rgba", _RGBA)
    for k, v in attrs.items():
        geom.set(k, v)
    return geom


def build_collision_robot_xml(robot_xml: Optional[bytes] = None) -> bytes:
    """Return the upstream robot MJCF with primitive collision geoms added.

    The primitive sizes are measured from the visual meshes of the nominal model, so the
    patch stays valid if the upstream meshes are updated.
    """
    if robot_xml is None:
        robot_xml = base.get_assets()[ROBOT_XML]
    model = nominal_model()
    root = ET.fromstring(robot_xml)
    bodies = {b.get("name"): b for b in root.iter("body")}

    # Sole meshes: floor only. Upstream leaves the MuJoCo default (contype=1 conaffinity=1),
    # which would make the ball collide with the mesh.
    for geom in root.iter("geom"):
        if geom.get("name") in constants.FEET_GEOMS:
            geom.set("contype", "0")
            geom.set("conaffinity", "1")

    # Head: sphere around the head shell (the antennas are ignored on purpose).
    lo, hi = body_mesh_aabb(model, "head_assembly", mesh_names={"head"})
    center, half = (lo + hi) / 2, (hi - lo) / 2
    _add_geom(
        bodies["head_assembly"], HEAD_GEOM, 3, type="sphere",
        pos=_fmt(center), size=_fmt([float(np.mean(half)) * 0.95]),
    )

    # Trunk: capsule along the trunk's longest axis.
    lo, hi = body_mesh_aabb(model, "trunk_assembly")
    a, b, r = _capsule_along_longest_axis(lo, hi)
    _add_geom(bodies["trunk_assembly"], TRUNK_GEOM, 3, type="capsule", fromto=_fmt(np.r_[a, b]), size=_fmt([r]))

    # Thighs and shins: capsules (ball contact only).
    for name, body_name in zip(
        SHIN_GEOMS,
        ("knee_and_ankle_assembly", "knee_and_ankle_assembly_2", "knee_and_ankle_assembly_3", "knee_and_ankle_assembly_4"),
    ):
        lo, hi = body_mesh_aabb(model, body_name)
        a, b, r = _capsule_along_longest_axis(lo, hi, radius_scale=0.8)
        _add_geom(bodies[body_name], name, 2, type="capsule", fromto=_fmt(np.r_[a, b]), size=_fmt([r]))

    # Feet: boxes matching the whole foot (ball contact only; the soles keep the mesh contact).
    for name, body_name in zip(FOOT_GEOMS, ("foot_assembly", "foot_assembly_2")):
        lo, hi = body_mesh_aabb(model, body_name)
        _add_geom(bodies[body_name], name, 2, type="box", pos=_fmt((lo + hi) / 2), size=_fmt((hi - lo) / 2))

    return ET.tostring(root, encoding="utf-8", xml_declaration=True)


@functools.lru_cache(maxsize=1)
def _collision_robot_xml_cached() -> bytes:
    return build_collision_robot_xml()


def get_assets() -> Dict[str, bytes]:
    """Upstream assets plus the patched robot under :data:`ROBOT_COLLISION_XML`."""
    assets = base.get_assets()
    assets[ROBOT_COLLISION_XML] = _collision_robot_xml_cached()
    return assets


def load_model(xml_path) -> mujoco.MjModel:
    """Compile a scene that includes the patched robot."""
    xml = xml_path.read_text() if hasattr(xml_path, "read_text") else open(xml_path).read()
    return mujoco.MjModel.from_xml_string(xml, assets=get_assets())


def apply_actuator_scales(
    model: mujoco.MjModel,
    kp_scale: float = 1.0,
    force_scale: float = 1.0,
    damping_scale: float = 1.0,
    frictionloss_scale: float = 1.0,
    armature_scale: float = 1.0,
) -> mujoco.MjModel:
    """Scale servo strength / joint dynamics in place (feasibility studies, sim-to-sim ablations).

    MuJoCo position actuators store ``gainprm[0] = kp`` and ``biasprm[1] = -kp``. Only the dofs
    driven by an actuator are touched, so free joints (robot base, ball) keep their dynamics.
    """
    if kp_scale != 1.0:
        model.actuator_gainprm[:, 0] *= kp_scale
        model.actuator_biasprm[:, 1] *= kp_scale
    if force_scale != 1.0:
        model.actuator_forcerange[:] *= force_scale
    dofs = np.array([model.jnt_dofadr[model.actuator_trnid[a, 0]] for a in range(model.nu)])
    model.dof_damping[dofs] *= damping_scale
    model.dof_frictionloss[dofs] *= frictionloss_scale
    model.dof_armature[dofs] *= armature_scale
    return model
