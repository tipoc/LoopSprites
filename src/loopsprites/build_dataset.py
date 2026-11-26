"""Build the sprite-loop dataset: render (parallel Blender) -> stylize -> index.

Resumable: characters whose render/style output already exists are skipped, so the
same command can simply be re-run after an interruption.

  uv run python -m loopsprites.build_dataset --name mvp --n-chars 30 --jobs 8 \
      --blender ~/tools/blender-5.1.1-linux-x64/blender

Layout:
  data/raw/renders_<name>/charNNNN/<action>/<dir>/fNN.exr      render passes
  data/processed/<name>/charNNNN/<style>/<action>/<dir>/fNN.png styled sprites
  data/processed/<name>/index.json                               clip list + split
  data/processed/<name>/_preview/charNNNN.{png,gif}              ~300 KB previews to pull
                                                                 (the dataset itself stays on titan)
  logs/<name>/render/charNNNN.log                                per-character logs
"""
import argparse
import hashlib
import json
import os
import subprocess
import sys
import time
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor, as_completed
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]

# Looping clips only (frame_end == frame_start). Jump / roll / attack are one-shots.
DEFAULT_ACTIONS = "mx:Walking,mx:Standard Walk,mx:Running,idle"


def args():
    a = argparse.ArgumentParser()
    a.add_argument("--name", default="mvp")
    a.add_argument("--n-chars", type=int, default=30)
    a.add_argument("--seed0", type=int, default=1000, help="first character seed")
    a.add_argument("--actions", default=DEFAULT_ACTIONS)
    a.add_argument("--T", type=int, default=16)
    a.add_argument("--res", type=int, default=128)
    a.add_argument("--jobs", type=int, default=8, help="parallel Blender processes")
    a.add_argument("--style-jobs", type=int, default=8)
    a.add_argument("--blender", default="blender")
    a.add_argument("--val-frac", type=float, default=0.1)
    a.add_argument("--skip-render", action="store_true")
    a.add_argument("--skip-style", action="store_true")
    return a.parse_args()


def char_name(seed):
    return f"char{seed:04d}"


# ---------------------------------------------------------------- render
def render_one(seed, a, raw: Path, logdir: Path):
    out = raw / char_name(seed)
    if (out / "meta.json").exists():
        return seed, "skip", 0.0
    cmd = [os.path.expanduser(a.blender), "-b", "--python", str(ROOT / "blender" / "render_clip.py"),
           "--", "--seed", str(seed), "--actions", a.actions, "--T", str(a.T),
           "--res", str(a.res), "--out", str(raw)]
    t0 = time.time()
    log = logdir / f"{char_name(seed)}.log"
    for attempt in (1, 2):
        with open(log, "w") as f:
            r = subprocess.run(cmd, stdout=f, stderr=subprocess.STDOUT, cwd=ROOT)
        if r.returncode == 0 and (out / "meta.json").exists():
            return seed, "ok", time.time() - t0
    return seed, f"FAIL rc={r.returncode} (see {log})", time.time() - t0


def render_all(a, seeds, raw, logdir):
    todo = [s for s in seeds if not (raw / char_name(s) / "meta.json").exists()]
    print(f"[render] {len(seeds) - len(todo)} done, {len(todo)} to go, {a.jobs} parallel", flush=True)
    t0, done, fails = time.time(), 0, []
    with ThreadPoolExecutor(a.jobs) as ex:
        futs = [ex.submit(render_one, s, a, raw, logdir) for s in todo]
        for fu in as_completed(futs):
            seed, status, dt = fu.result()
            done += 1
            el = time.time() - t0
            eta = el / done * (len(todo) - done)
            print(f"[render] {done}/{len(todo)} {char_name(seed)} {status} {dt:.0f}s | "
                  f"elapsed {el/60:.1f}m eta {eta/60:.1f}m", flush=True)
            if status.startswith("FAIL"):
                fails.append(seed)
    return fails


# ---------------------------------------------------------------- stylize
def style_one(seed, raw: Path, proc: Path):
    from loopsprites.stylize import STYLES, process_char
    from loopsprites.viz import preview_char
    src = raw / char_name(seed)
    status = "skip"
    if not all((proc / char_name(seed) / s / "meta.json").exists() for s in STYLES):
        process_char(src, proc, STYLES)
        status = "ok"
    # small preview (~300 KB) — the only thing meant to be pulled to the laptop
    if not (proc / "_preview" / f"{char_name(seed)}.gif").exists():
        preview_char(proc / char_name(seed), proc / "_preview")
    return seed, status


def style_all(a, seeds, raw, proc):
    ready = [s for s in seeds if (raw / char_name(s) / "meta.json").exists()]
    print(f"[style] {len(ready)} characters, {a.style_jobs} workers", flush=True)
    with ProcessPoolExecutor(a.style_jobs) as ex:
        for i, fu in enumerate(as_completed([ex.submit(style_one, s, raw, proc) for s in ready]), 1):
            seed, status = fu.result()
            print(f"[style] {i}/{len(ready)} {char_name(seed)} {status}", flush=True)


# ---------------------------------------------------------------- index
def split_of(seed, val_frac):
    h = int(hashlib.md5(str(seed).encode()).hexdigest(), 16) % 10_000
    return "val" if h < val_frac * 10_000 else "train"


def write_index(a, seeds, proc):
    clips = []
    for s in seeds:
        cdir = proc / char_name(s)
        for sdir in sorted(p for p in cdir.glob("*") if (p / "meta.json").exists()):
            meta = json.loads((sdir / "meta.json").read_text())
            for act in meta["actions"]:
                for d in meta["dirs"]:
                    clips.append(dict(char=char_name(s), seed=s, style=sdir.name, action=act, dir=d,
                                      path=str((sdir / act / d).relative_to(proc)).replace("\\", "/"),
                                      ref=str((sdir / "ref").relative_to(proc)).replace("\\", "/"),
                                      T=meta["T"], res=meta["res"], split=split_of(s, a.val_frac)))
    idx = dict(name=a.name, n_chars=len(seeds), actions=a.actions.split(","), T=a.T,
               n_clips=len(clips), clips=clips)
    (proc / "index.json").write_text(json.dumps(idx, indent=0))
    n_val = len({c["char"] for c in clips if c["split"] == "val"})
    print(f"[index] {len(clips)} clips, {len(seeds)} chars ({n_val} val) -> {proc/'index.json'}")


def main():
    a = args()
    seeds = list(range(a.seed0, a.seed0 + a.n_chars))
    raw = ROOT / "data" / "raw" / f"renders_{a.name}"
    proc = ROOT / "data" / "processed" / a.name
    logdir = ROOT / "logs" / a.name / "render"
    for p in (raw, proc, logdir):
        p.mkdir(parents=True, exist_ok=True)
    (proc / "build_args.json").write_text(json.dumps(vars(a), indent=1))
    print(f"[build] {a.name}: {a.n_chars} chars x [{a.actions}] x 8 dirs x T={a.T} @ {a.res}px",
          flush=True)
    fails = [] if a.skip_render else render_all(a, seeds, raw, logdir)
    if not a.skip_style:
        style_all(a, seeds, raw, proc)
    write_index(a, seeds, proc)
    if fails:
        print(f"[build] FAILED renders: {fails} — re-run the same command to retry", flush=True)
        sys.exit(1)
    print("[build] ALL DONE", flush=True)


if __name__ == "__main__":
    main()
