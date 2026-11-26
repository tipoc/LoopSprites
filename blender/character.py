"""Random MPFB character with a Mixamo-compatible rig.

Uses MPFB's own "Create random human" builder (phenotype, skin, hair, eyes, clothes),
driven by a seed so characters are reproducible.

Standalone test:
  blender -b --python blender/character.py -- <seed> <out.blend>
"""
import random
import sys

import bpy

from bl_ext.user_default.mpfb.services import ObjectService, RandomizationService
from bl_ext.user_default.mpfb.ui.new_human.randomize import characterbuilder
from bl_ext.user_default.mpfb.ui.new_human.randomize.randomizeproperties import scene_to_spec


def make_character(seed: int, rig: str = "mixamo", subdiv: bool = False):
    """Create one random human; returns (armature, basemesh)."""
    spec = scene_to_spec(bpy.context.scene)  # MPFB panel defaults
    spec["creation"]["rig"] = rig
    spec["creation"]["add_subdiv_modifier"] = subdiv
    rng = random.Random(seed)
    macro = RandomizationService.randomize_macro_info_dict(spec, rng)
    reports = []
    basemesh = characterbuilder.build_character(
        spec, macro, rng, lambda lvl, msg: reports.append((lvl, msg)),
        characterbuilder.build_discovery_context())
    for r in reports:
        print("  mpfb:", r)
    if bpy.context.object is not None and bpy.context.object.mode != "OBJECT":
        bpy.ops.object.mode_set(mode="OBJECT")
    arm = ObjectService.find_object_of_type_amongst_nearest_relatives(basemesh, "Skeleton")
    print("character", seed, RandomizationService.describe_macro_info_dict(macro, seed))
    return arm, basemesh


def clear_scene():
    bpy.ops.wm.read_factory_settings(use_empty=True)


if __name__ == "__main__":
    argv = sys.argv[sys.argv.index("--") + 1:]
    seed = int(argv[0]) if argv else 1
    clear_scene()
    arm, body = make_character(seed)
    print("armature:", arm and arm.name, "bones:", arm and len(arm.data.bones))
    print("children:", [c.name for c in (arm or body).children])
    if arm:
        print("first bones:", [b.name for b in arm.data.bones][:8])
    if len(argv) > 1:
        bpy.ops.wm.save_as_mainfile(filepath=argv[1])
