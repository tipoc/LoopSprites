"""Render looping isometric clips of one character as multilayer EXR render passes.

Styles (flat / toon / outline / pixel ...) are produced afterwards from the passes by
src/loopsprites/stylize.py, so one render feeds any number of styles.

blender -b --python blender/render_clip.py -- --seed 7 --actions walk,idle --T 16 \
    --res 128 --out data/raw/renders

Output: <out>/charNNNN/<action>/<dir>/fNN.exr, <out>/charNNNN/ref/<dir>.exr, meta.json
Passes: Combined (RGBA), DiffCol (albedo), DiffDir (diffuse light), Depth, Normal.
Directions are screen directions: S, SE, E, NE, N, NW, W, SW.
"""
import argparse
import json
import math
import os
import sys

import bpy
from mathutils import Vector

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import character  # noqa: E402
import mixamo  # noqa: E402
import motion  # noqa: E402

MIXAMO_DIR = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
                          "data", "raw", "mixamo")
DIRS = ["S", "SE", "E", "NE", "N", "NW", "W", "SW"]
CAM_ELEV = 30.0  # degrees above horizon -> classic 2:1 game isometric
CAM_AZ = 45.0


def args():
    a = argparse.ArgumentParser()
    a.add_argument("--seed", type=int, default=7)
    a.add_argument("--actions", default="walk")
    a.add_argument("--dirs", default=",".join(DIRS))
    a.add_argument("--T", type=int, default=16)
    a.add_argument("--res", type=int, default=128)
    a.add_argument("--ortho", type=float, default=2.0, help="ortho scale, metres")
    a.add_argument("--out", default="data/raw/renders")
    return a.parse_args(sys.argv[sys.argv.index("--") + 1:] if "--" in sys.argv else [])


def setup_scene(res, ortho):
    sc = bpy.context.scene
    engines = {e.identifier for e in bpy.types.RenderSettings.bl_rna.properties["engine"].enum_items}
    sc.render.engine = "BLENDER_EEVEE" if "BLENDER_EEVEE" in engines else "BLENDER_EEVEE_NEXT"
    sc.render.resolution_x = sc.render.resolution_y = res
    sc.render.resolution_percentage = 100
    sc.render.film_transparent = True
    sc.view_settings.view_transform = "Standard"
    if hasattr(sc, "eevee"):
        sc.eevee.taa_render_samples = 16
    im = sc.render.image_settings
    if hasattr(im, "media_type"):  # Blender 5.x
        im.media_type = "MULTI_LAYER_IMAGE"
    else:
        im.file_format = "OPEN_EXR_MULTILAYER"
    im.color_depth = "16"
    im.exr_codec = "ZIP"
    vl = sc.view_layers[0]
    vl.use_pass_combined = True
    vl.use_pass_diffuse_color = True
    vl.use_pass_diffuse_direct = True
    vl.use_pass_z = True
    vl.use_pass_normal = True

    cam_data = bpy.data.cameras.new("IsoCam")
    cam_data.type = "ORTHO"
    cam_data.ortho_scale = ortho
    cam = bpy.data.objects.new("IsoCam", cam_data)
    sc.collection.objects.link(cam)
    target = Vector((0, 0, 0.85))
    el, az = math.radians(CAM_ELEV), math.radians(CAM_AZ)
    d = Vector((math.sin(az) * math.cos(el), -math.cos(az) * math.cos(el), math.sin(el)))
    cam.location = target + 10 * d
    cam.rotation_euler = (math.radians(90 - CAM_ELEV), 0, az)
    sc.camera = cam

    # lights fixed relative to the camera -> consistent shading across directions
    sun = bpy.data.objects.new("Key", bpy.data.lights.new("Key", "SUN"))
    sun.data.energy = 4.0
    sun.rotation_euler = (math.radians(50), 0, math.radians(CAM_AZ - 50))
    sc.collection.objects.link(sun)
    fill = bpy.data.objects.new("Fill", bpy.data.lights.new("Fill", "SUN"))
    fill.data.energy = 1.0
    fill.rotation_euler = (math.radians(70), 0, math.radians(CAM_AZ + 130))
    sc.collection.objects.link(fill)
    world = bpy.data.worlds.new("W")
    world.use_nodes = True
    world.node_tree.nodes["Background"].inputs[1].default_value = 0.7
    sc.world = world
    return cam


def yaw_for(direction):
    # character's rest facing is -Y; yaw = CAM_AZ turns it towards the camera (screen S);
    # each further -45deg yaw turns it to the next screen direction S -> SE -> E -> ...
    # (checked visually on the reference sheet)
    return math.radians(CAM_AZ - 45.0 * DIRS.index(direction))


def main():
    a = args()
    character.clear_scene()
    setup_scene(a.res, a.ortho)
    arm, body = character.make_character(a.seed)
    poser = motion.Poser(arm)
    sc = bpy.context.scene
    root = os.path.join(a.out, f"char{a.seed:04d}")
    dirs = a.dirs.split(",")

    def render(path):
        sc.render.filepath = os.path.abspath(path)
        bpy.ops.render.render(write_still=True)

    for d in dirs:  # reference images: neutral pose, every direction
        arm.rotation_euler = (0, 0, yaw_for(d))
        motion.MOTIONS["rest"](poser, 0.0)
        render(os.path.join(root, "ref", f"{d}.exr"))

    actions = []
    for action in a.actions.split(","):
        if action.startswith("mx:"):
            # Mixamo clip: data/raw/mixamo/<name>.fbx, baked once, applied per direction
            name = action[3:]
            poses = mixamo.bake_cycle(os.path.join(MIXAMO_DIR, name + ".fbx"), arm, a.T)
            folder = "mx_" + name.lower().replace(" ", "_")

            def fn(po, p, poses=poses):
                mixamo.apply_pose(arm, poses[round(p / (2 * math.pi) * a.T) % a.T])
        else:
            folder, fn = action, motion.MOTIONS[action]
        actions.append(folder)
        for d in dirs:
            arm.rotation_euler = (0, 0, yaw_for(d))
            for t in range(a.T):
                fn(poser, 2 * math.pi * t / a.T)
                render(os.path.join(root, folder, d, f"f{t:02d}.exr"))

    meta = dict(seed=a.seed, T=a.T, res=a.res, ortho=a.ortho,
                actions=actions, dirs=dirs, cam_elev=CAM_ELEV, cam_az=CAM_AZ)
    with open(os.path.join(root, "meta.json"), "w") as f:
        json.dump(meta, f, indent=1)
    print("DONE", root)


main()
