"""Local plots from saved numbers: python paper/fig_local.py -> paper/figs/{curves,seam_dist}.pdf"""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import torch  # noqa: E402

plt.rcParams.update({"font.size": 9, "figure.dpi": 150})
# held-out eps-MSE (512 val clips, fixed noise/timesteps; runs/val_a*.txt on titan)
a0 = {40: 0.02544, 60: 0.02439, 120: 0.02263, 180: 0.02178, 220: 0.02159}
a1 = {40: 0.02358, 60: 0.02224, 90: 0.02118, 120: 0.02066, 130: 0.02071}
fig, ax = plt.subplots(figsize=(3.4, 2.4))
ax.plot(list(a0), list(a0.values()), "o-", label="temporal + cond. layers only")
ax.plot(list(a1), list(a1.values()), "s-", label="+ full UNet fine-tuning")
ax.set_xlabel("training step (k)")
ax.set_ylabel("held-out denoising MSE")
ax.grid(alpha=0.3)
ax.legend(frameon=False, fontsize=7)
fig.tight_layout()
fig.savefig("paper/figs/curves.pdf")

names = [("ours_40k", "ours (circ. conv + circulant attn)"), ("circ_abs", "circ. conv + abs PE"),
         ("zero_circ", "zero pad + circulant attn"), ("zero_lin", "zero pad + linear rel. bias"),
         ("zero_abs", "zero pad + abs PE (AnimateDiff-style)")]
fig, ax = plt.subplots(figsize=(3.4, 2.4))
for k, lab in names:
    r = np.abs(np.log(np.array(torch.load(f"runs/eval/{k}_rows.pt")["seam_acc"])))
    x = np.sort(r)
    ax.plot(x, 1 - np.arange(len(x)) / len(x), label=lab, lw=1.6 if k == "ours_40k" else 1.0)
ax.set_xlabel(r"$|\log r_{\mathrm{acc}}|$ at the wrap (0 = no seam)")
ax.set_ylabel("fraction of clips above")
ax.set_xlim(0, 1.0)
ax.grid(alpha=0.3)
ax.legend(frameon=False, fontsize=6)
fig.tight_layout()
fig.savefig("paper/figs/seam_dist.pdf")
print("ok")
