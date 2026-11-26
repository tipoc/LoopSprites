"""Mixamo FBX clip -> looping pose sequence on an MPFB 'mixamo' rig.

Retarget rule (rest poses differ: Mixamo T-pose vs MPFB A-pose): for every bone,
the ARMATURE-space rotation relative to its own rest is copied,

    target_arm_rot = (src_arm_rot @ src_rest_arm_rot^-1) @ tgt_rest_arm_rot

and converted to the target bone's local pose rotation given its (already posed) parent.
Hips translation is copied as an offset from rest, scaled by the hip-height ratio.

The FBX must contain one cycle with frame_end == frame_start (Mixamo loops do), so the
cycle is [frame_start, frame_end) and is resampled into exactly T phases.
"""
import bpy
from mathutils import Quaternion, Vector

HIPS = "mixamorig:Hips"


def _q(m):
    return m.to_3x3().normalized().to_quaternion()


def import_clip(path):
    before = set(bpy.data.objects)
    bpy.ops.import_scene.fbx(filepath=path)
    new = [o for o in bpy.data.objects if o not in before]
    src = next(o for o in new if o.type == "ARMATURE")
    for o in new:
        o.hide_render = True  # NOT hide_viewport: hidden objects aren't evaluated by depsgraph
    return src


def _sample(src, frame):
    sc = bpy.context.scene
    fi = int(frame)
    sc.frame_set(fi, subframe=frame - fi)
    W = src.matrix_world
    rots = {pb.name: _q(W @ pb.matrix) for pb in src.pose.bones}
    hips = (W @ src.pose.bones[HIPS].matrix).translation.copy()
    return rots, hips


def bake_cycle(path, tgt, T):
    """Returns list of T poses: dict(rot={bone: local Quaternion}, hips=Vector local)."""
    src = import_clip(path)
    act = src.animation_data.action
    f0, f1 = act.frame_range
    period = f1 - f0
    W = src.matrix_world
    src_rest = {b.name: _q(W @ b.matrix_local) for b in src.data.bones}
    src_hips_rest = W @ src.data.bones[HIPS].head_local
    tgt_hips_rest = tgt.data.bones[HIPS].head_local
    scale = tgt_hips_rest.z / src_hips_rest.z

    bones = sorted(tgt.data.bones, key=lambda b: len(b.parent_recursive))
    t_rest = {b.name: b.matrix_local.to_quaternion() for b in bones}
    # Rest poses differ (Mixamo T-pose vs MPFB A-pose with bent forearms). Align each
    # target bone's rest direction onto the source bone's rest direction (minimal swing),
    # so the copied rotation maps "same pose" to "same pose".
    t_aligned = {}
    for b in bones:
        if b.name in src_rest:
            sb = src.data.bones[b.name]
            sdir = (W @ sb.tail_local - W @ sb.head_local).normalized()
            tdir = (b.tail_local - b.head_local).normalized()
            t_aligned[b.name] = tdir.rotation_difference(sdir) @ t_rest[b.name]

    poses = []
    for t in range(T):
        rots, hips = _sample(src, f0 + period * t / T)
        frame = {}  # target armature-space rotation of each bone frame (posed)
        local = {}
        for b in bones:
            rest = t_rest[b.name]
            if b.name in rots and b.name in src_rest:
                desired = rots[b.name] @ src_rest[b.name].inverted() @ t_aligned[b.name]
            else:  # bone absent in source: keep rest relative to its parent
                desired = (frame[b.parent.name] @ t_rest[b.parent.name].inverted() @ rest
                           if b.parent else rest)
            if b.parent is None:
                q = rest.inverted() @ desired
            else:
                pr = t_rest[b.parent.name]
                q = rest.inverted() @ pr @ frame[b.parent.name].inverted() @ desired
            frame[b.name] = desired
            local[b.name] = q.normalized()
        d = (hips - src_hips_rest) * scale
        hips_local = t_rest[HIPS].to_matrix().inverted() @ d
        poses.append(dict(rot=local, hips=hips_local))

    # remove the source armature + its action so they don't affect anything else
    bpy.data.objects.remove(src, do_unlink=True)
    return poses


def apply_pose(tgt, pose):
    for pb in tgt.pose.bones:
        pb.rotation_mode = "QUATERNION"
        pb.rotation_quaternion = pose["rot"].get(pb.name, Quaternion())
        pb.location = (0, 0, 0)
    tgt.pose.bones[HIPS].location = pose["hips"]
