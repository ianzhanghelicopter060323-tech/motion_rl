"""Local sensitivity checks, fixed reconstructed S12b input and one archived E5 stance."""
from pathlib import Path
from dataclasses import replace
import csv
import itertools
import sys
import numpy as np
from core import VerticalD4AModel
from params import TABLE_S1_VERTICAL

here = Path(__file__).resolve().parent
sys.path.insert(0, str(here / "e3b_bearing"))
from load_extractor import G1SoleGeometry, quat_wxyz_to_rotmat
from free_sinkage_bench import run_free_sinkage_1d, scale_mud_strength

base = here.parents[1] / "runs/muddy_model_CPU_results/E1_E5"
out = base / "sensitivity_check"
out.mkdir(exist_ok=True)
p = TABLE_S1_VERTICAL[25]
t, exp, _, old, *_ = np.loadtxt(base/"E2_validation/e2_figS12b_residuals.csv",
                                 delimiter=",", skiprows=1).T
h = .002
def motion(x):
    if x <= 0:
        return 0., 0.
    if x <= .96:
        return .014*x/.96, .014/.96
    if x <= 7.42:
        return .014, 0.
    if x <= 8.02:
        return max(0., .014-(x-7.42)*.014/.60), -.014/.60
    return 0., 0.

def advance(m, i, j):
    y = []
    for k in range(i, j):
        a, b = k*h, (k+1)*h
        _, r, _ = m.step(*motion(a), *motion(b), h, *motion((a+b)/2))
        y.append(r.sigma_tot/1000)
    return y

def metrics(y):
    rms = lambda mask: np.mean((y[mask]-exp[mask])**2)**.5
    return [rms(t<=.96), rms((t>.96)&(t<=7.42)), rms(t>=7.42),
            y.min(), np.trapz(np.maximum(-y,0),t), t[y < -1][-1]]

variants = []
samples = np.rint(t/h).astype(int)
for lam in (.75, 1., 1.25):
    q = replace(p, lam=p.lam*lam)
    m = VerticalD4AModel(q)
    prefix = [0.] + advance(m,0,3710)
    # Suction state stays inactive before withdrawal.
    for yld, build, leak, eps in itertools.product(
            (.5,.75,1.,1.25,1.5), (.25,.5,1.,2.), (.5,1.,2.), (.5,1.,2.)):
        m2 = VerticalD4AModel(replace(q, sigma_Y_table=p.sigma_Y_table*yld,
                 tau_build=p.tau_build*build, tau_leak=p.tau_leak*leak, eps=p.eps*eps))
        m2.channel.state = replace(m.channel.state)
        curve = np.zeros(samples[-1]+1)
        curve[:4011] = prefix + advance(m2,3710,4010)
        y = curve[samples]
        variants.append(([lam,yld,build,leak,eps]+metrics(y),y))
baseline = next(pair for pair in variants if pair[0][:5]==[1]*5)
assert np.max(np.abs(baseline[1]-old)) < .001
valid = [pair for pair in variants if abs(pair[0][8]/exp.min()-1)<=.10
         and all(pair[0][i] <= baseline[0][i]+.1 for i in (5,6))]
best = min(valid,key=lambda pair:pair[0][7])
most = max(valid,key=lambda pair:pair[0][9])
with (out/"sweep.csv").open("w") as f:
    w = csv.writer(f)
    w.writerow("lambda_factor Y_factor build_factor leak_factor eps_factor push_rmse_kPa hold_rmse_kPa pull_rmse_kPa peak_kPa integral_kPa_s last_below_minus1_s".split())
    w.writerows(row for row,_ in variants)
print("total/eligible",len(variants),len(valid))
for name, row in zip(["figure","baseline","min_rmse","max_integral"],
                     [metrics(exp),baseline[0],best[0],most[0]]):
    print(name,np.round(row,5))
np.savetxt(out/"comparison.csv",np.c_[t,exp,baseline[1],best[1],most[1]],delimiter=",",
           header="t_s,figure_kPa,baseline_kPa,min_rmse_kPa,max_integral_kPa",comments="")

# Force and patch geometry use pre-step poses. Logged poses are post-step.
d = np.load(base/"E5_closed_loop/traces/e09_v10_suff_k3.5_s42.npz")
sole = G1SoleGeometry()
pts = np.array([(sole.x_min+(i+.5)*sole.length/4, j*sole.width/4,sole.z_sole)
                for j in (-1,1) for i in range(4)])
seg = slice(31,723)
q = np.loadtxt(out/"replayed_right_foot.csv",delimiter=",",skiprows=1)[30:722]
z = d["foot_pos_R"][30:722,2]
depth = -(z[:,None]+quat_wxyz_to_rotmat(q)[:,2]@pts.T)
deep = depth.max(axis=1).clip(min=0.)
assert np.max(abs(deep-d["z_sink_R"][seg])) < 1e-6
a = d["area_R"][seg]/sole.flat_area
load = d["F_R_w"][seg,2]
time = np.arange(len(load))*.001
mud = scale_mud_strength(p,3.5,"audit")
def bench(area):
    return run_free_sinkage_1d(time,load,mud,area_scale_series=area,
                               dt_s=.0005,group_type="extrapolated",scale_k=3.5)[0].max_sinkage_m*1000
i = deep.argmax()
print("bench full/actual area (mm)", bench(np.ones_like(a)), bench(a))
print("peak time, depths mm, center mm, peak center mm, submerged fraction",
      d["time_s"][seg][i],np.round(depth[i]*1000,2),depth[i].mean()*1000,
      depth.mean(axis=1).max()*1000,a[i])
np.savetxt(out/"stance.csv",np.c_[d["time_s"][seg],load,a,depth*1000],delimiter=",",
           header="time_s,load_N,area_fraction,"+",".join("depth%d_mm"%j for j in range(8)),comments="")

# Optional Chinese diagnostic chart on the original WSL workstation.
font = Path("/mnt/c/Windows/Fonts/msyh.ttc")
if font.exists():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.font_manager import fontManager, FontProperties
    from matplotlib.patches import Rectangle
    fontManager.addfont(str(font))
    plt.rcParams.update({"font.family":FontProperties(fname=font).get_name(),
                         "axes.unicode_minus":False,"font.size":12})
    fig, ax = plt.subplots(figsize=(9.1,3.9))
    ax.set_xlim(-.25,4.25)
    ax.set_ylim(-.83,2.86)
    ax.axis("off")
    ax.text(0,2.56,"右脚沉陷最深时，脚掌中心只下沉了约 10 毫米",weight="bold",fontsize=17,color="#17344b")
    ax.text(0,2.16,"脚跟",color="#476477")
    ax.text(4,2.16,"脚尖",ha="right",color="#476477")
    for j,val in enumerate(depth[i]*1000):
        x,y0=j%4,j//4
        ax.add_patch(Rectangle((x,y0),1,1,facecolor=plt.cm.Blues(.16+.75*val/22) if val>0 else "#ffedce",edgecolor="white",lw=3))
        ax.text(x+.5,y0+.5,f"{val:.1f}" if val>0 else f"高出 {-val:.1f}",ha="center",va="center",fontsize=16,color="white" if val>13 else "#163148")
    ax.text(0,-.39,"单位为毫米，数字表示分区中心低于泥面的深度。浅黄色分区已离开泥面。",fontsize=11,color="#476477")
    ax.text(0,-.73,"实验 09   /   1 m/s   /   k = 3.5   /   约 0.628 秒   /   分区示意，非等比例",fontsize=10,color="#476477")
    fig.tight_layout()
    fig.savefig(out/"sole.png",dpi=150)
    plt.close(fig)
