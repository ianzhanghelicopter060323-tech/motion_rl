"""Plot E4 coupling traces using system python3 matplotlib."""
import json
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

OUT = Path("/home/ian/motion_rl/runs/muddy_model_CPU_results/E1_E5/E4_coupling")
tr = np.load(OUT / "e4_coupling_traces.npz")
meta = json.loads((OUT / "e4_coupling_summary.json").read_text(encoding="utf-8"))
ff, rf = meta["front_foot"], meta["rear_foot"]

fig, axes = plt.subplots(3, 1, figsize=(8.5, 7.2), dpi=160, sharex=True)
for tag, col, lbl in (("suc_ON", "tab:red", "Rear Suction ON"), ("suc_OFF", "tab:blue", "Rear Suction OFF")):
    t = tr[f"{tag}_t_s"]
    axes[0].plot(t, tr[f"{tag}_f_front_z"], color=col, lw=1.4, label=f"Front Fz ({lbl})")
    axes[0].plot(t, tr[f"{tag}_f_rear_z"], color=col, ls="--", lw=1.1, label=f"Rear Fz ({lbl})")
    axes[1].plot(t, tr[f"{tag}_z_front_mm"], color=col, lw=1.4, label=f"Front sinkage ({lbl})")
    axes[2].plot(t, tr[f"{tag}_clr_rear_mm"], color=col, lw=1.4, label=f"Rear clearance ({lbl})")
axes[0].axhline(0, color="k", lw=0.6); axes[0].set_ylabel("Vertical Force (N)"); axes[0].legend(fontsize=7.5, ncol=2); axes[0].grid(alpha=0.3)
axes[1].set_ylabel("Front Sinkage (mm)"); axes[1].legend(fontsize=8); axes[1].grid(alpha=0.3)
axes[2].set_ylabel("Rear Clearance (mm)"); axes[2].set_xlabel("Time Since Snapshot (s)"); axes[2].legend(fontsize=8); axes[2].grid(alpha=0.3)
axes[0].set_title(f"E4 Whole-Body Coupling: Rear Suction ON vs OFF (Front={ff}, Rear={rf}, W=25%)")
fig.tight_layout()
fig.savefig(OUT / "fig_e4_coupling_suction.png")
plt.close(fig)

fig, axes = plt.subplots(2, 1, figsize=(8.5, 5.6), dpi=160, sharex=True)
for k_f, col in (("0p6", "tab:red"), ("1p0", "tab:orange"), ("2p0", "tab:green")):
    tag = f"front_k{k_f}"
    t = tr[f"{tag}_t_s"]
    axes[0].plot(t, tr[f"{tag}_z_front_mm"], color=col, lw=1.5, label=f"Front k={k_f.replace('p', '.')}x W25")
    axes[1].plot(t, tr[f"{tag}_newton_res"], color=col, lw=1.0, alpha=0.85, label=f"Newton res k={k_f.replace('p', '.')}x")
axes[0].set_ylabel("Front Sinkage (mm)"); axes[0].legend(fontsize=8); axes[0].grid(alpha=0.3)
axes[1].set_ylabel("Newton Residual (N)"); axes[1].set_xlabel("Time Since Snapshot (s)"); axes[1].legend(fontsize=8); axes[1].grid(alpha=0.3)
axes[0].set_title(f"E4 Front-Foot Bearing Strength Sweep & Whole-Body Newton Closure (Front={ff})")
fig.tight_layout()
fig.savefig(OUT / "fig_e4_coupling_front_strength.png")
plt.close(fig)
print("[E4_coupling] Saved fig_e4_coupling_suction.png and fig_e4_coupling_front_strength.png")
