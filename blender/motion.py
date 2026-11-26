"""Procedural periodic motions on a Mixamo-named rig (placeholder until Mixamo clips).

Each motion is a function of phase p in [0, 2pi) -> pose, so sampling p = 2pi*t/T
gives an exactly periodic loop of T frames.

Rotations are given in ARMATURE space (character faces -Y, X = its left->right axis
mirrored, Z up) and converted to each bone's local rest space, so bone roll doesn't matter.
"""
import math

from mathutils import Quaternion, Vector

P = "mixamorig:"
X, Y, Z = Vector((1, 0, 0)), Vector((0, 1, 0)), Vector((0, 0, 1))


def _bone_dir(bone):
    return (bone.tail_local - bone.head_local).normalized()


class Poser:
    def __init__(self, arm):
        self.arm = arm
        self.pb = arm.pose.bones
        # rest-pose straightening: bring A-pose arms down along the body and unbend the
        # forearms (MPFB's rest pose has them bent ~45deg forward). Stored as
        # (axis_armature_space, degrees), applied in reset().
        self.neutral = []
        for side in ("Left", "Right"):
            a, f = self.pb.get(P + side + "Arm"), self.pb.get(P + side + "ForeArm")
            if a is None or f is None:
                continue
            da, df = _bone_dir(a.bone), _bone_dir(f.bone)
            out = 1 if da.x > 0 else -1
            down = Vector((0.18 * out, 0.0, -1.0)).normalized()
            self.neutral.append((side + "Arm", da.cross(down).normalized(),
                                 math.degrees(da.angle(down))))
            self.neutral.append((side + "ForeArm", df.cross(da).normalized(),
                                 math.degrees(df.angle(da))))
        self.leg_len = (self.pb[P + "LeftUpLeg"].bone.head_local.z
                        - self.pb[P + "LeftFoot"].bone.head_local.z)

    def _frame(self, pb):
        """Current armature-space rotation of a pose bone's frame (parents included)."""
        rest = pb.bone.matrix_local.to_quaternion()
        if pb.parent is None:
            return rest @ pb.rotation_quaternion
        prest = pb.parent.bone.matrix_local.to_quaternion()
        return self._frame(pb.parent) @ prest.inverted() @ rest @ pb.rotation_quaternion

    def reset(self):
        for b in self.pb:
            b.rotation_mode = "QUATERNION"
            b.rotation_quaternion = Quaternion()
            b.location = (0, 0, 0)
        for name, axis, deg in self.neutral:
            self.rot(name, axis, deg)

    def rot(self, name, axis, deg):
        """Rotate bone by `deg` about an ARMATURE-space axis through its head, given the
        current pose of its parents."""
        b = self.pb.get(P + name)
        if b is None:
            return
        local_axis = self._frame(b).inverted() @ Vector(axis)
        b.rotation_quaternion = b.rotation_quaternion @ Quaternion(local_axis.normalized(),
                                                                   math.radians(deg))

    def hips_offset(self, v_arm):
        b = self.pb[P + "Hips"]
        b.location = b.bone.matrix_local.to_3x3().inverted() @ Vector(v_arm)

    def arms_out(self, deg):
        """Raise both arms sideways (negative = closer to the body)."""
        self.rot("LeftArm", Y, -deg)
        self.rot("RightArm", Y, deg)


# forward swing of a limb = rotation about -X (character faces -Y)
FWD = -X


def walk(poser: Poser, p: float, speed: float = 1.0):
    s = speed
    poser.reset()
    # body first (legs/arms then follow the rotated pelvis/chest frames)
    # No Hips rotation: on the Mixamo rig Hips is the root of legs AND spine, so any
    # yaw/roll there rocks the whole figure (feet included) — looked unnatural.
    poser.hips_offset((0, 0, -0.04 * s * poser.leg_len * math.sin(p) ** 2))
    poser.rot("Spine", FWD, 4 * (s - 1) * 1.5)  # lean forward when running (constant)
    for side, ph in (("Left", 0.0), ("Right", math.pi)):
        q = p + ph
        thigh = 24 * s * math.sin(q)
        knee = 5 + 45 * s * max(0.0, math.cos(q)) ** 2
        poser.rot(side + "UpLeg", FWD, thigh)
        poser.rot(side + "Leg", FWD, -knee)
        poser.rot(side + "Foot", FWD, 0.8 * (knee - thigh))
    # arms opposite to legs
    for side, ph in (("Left", math.pi), ("Right", 0.0)):
        q = p + ph
        poser.rot(side + "Arm", FWD, 18 * s * math.sin(q))
        poser.rot(side + "ForeArm", FWD, 10 + 15 * (s - 1) * 2 + 12 * s * max(0.0, math.sin(q)))


def idle(poser: Poser, p: float):
    poser.reset()
    # breathing only: tiny chest rise and shoulder/arm motion, no body sway
    poser.rot("Spine2", FWD, -0.8 * math.sin(p))
    poser.arms_out(1.0 * math.sin(p))
    for side in ("Left", "Right"):
        poser.rot(side + "ForeArm", FWD, 8)


def rest(poser: Poser, p: float = 0.0):
    """Neutral standing pose for character reference images."""
    poser.reset()
    for side in ("Left", "Right"):
        poser.rot(side + "ForeArm", FWD, 8)


MOTIONS = {
    "walk": lambda po, p: walk(po, p, 1.0),
    "run": lambda po, p: walk(po, p, 1.6),
    "idle": idle,
    "rest": rest,
}
