from pathlib import Path
import re, json, statistics as st
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

root = Path(__file__).resolve().parent
text = re.sub(r'\x1b\[[0-9;]*m', '', (root/'train.log').read_text(encoding='utf-8'))
parts = re.split(r'Learning iteration (\d+)/120', text)
rows = []
for i in range(1, len(parts), 2):
    block = parts[i+1]
    row = {'iteration': int(parts[i])}
    for key, val in re.findall(r'^\s*([^\n:]+(?:/[^\n:]*)?):\s*(-?\d+(?:\.\d+)?)', block, re.M):
        row[key.strip()] = float(val)
    m = re.search(r'collection: ([\d.]+)s, learning ([\d.]+)s', block)
    row['collection_s'], row['learning_s'] = map(float, m.groups())
    row['compute_s'] = row['collection_s'] + row['learning_s']
    rows.append(row)
assert len(rows)==120 and [r['iteration'] for r in rows]==list(range(120))
stable=rows[20:]
def avg(rs,k): return st.mean(r[k] for r in rs)
times=[r['compute_s'] for r in stable]
summary={
 'iterations':len(rows),'total_steps':int(rows[-1]['Total timesteps']),
 'stable_mean_s':st.mean(times),'stable_median_s':st.median(times),
 'stable_std_s':st.pstdev(times),'stable_min_s':min(times),'stable_max_s':max(times),
 'stable_total_s':sum(times),'steps_per_second':49152/st.mean(times),
 'stable_collection_s':avg(stable,'collection_s'),'stable_learning_s':avg(stable,'learning_s'),
 'all_compute_total_s':sum(r['compute_s'] for r in rows),
 'stable_wall_total_s':97.41243004798889,
 'stable_wall_mean_s':97.41243004798889/100,
 'stable_wall_steps_per_second':4915200/97.41243004798889,
 'first10':{}, 'last10':{}, 'budgets_minutes':{}
}
keys=['Mean reward','Mean episode length','Metrics/base_velocity/error_vel_xy','Metrics/base_velocity/error_vel_yaw','Episode_Termination/time_out','Episode_Termination/base_contact','Mean action noise std']
for name,rs in [('first10',rows[:10]),('last10',rows[-10:])]:
    summary[name]={k:avg(rs,k) for k in keys}
for n in [300,1000,1500,3000,5000]: summary['budgets_minutes'][n]=n*summary['stable_wall_mean_s']/60
(root/'analysis.json').write_text(json.dumps(summary,ensure_ascii=False,indent=2),encoding='utf-8')
(root/'iterations.json').write_text(json.dumps(rows,indent=2),encoding='utf-8')
print(json.dumps(summary,ensure_ascii=False,indent=2))
plt.rcParams.update({'font.size':10,'axes.spines.top':False,'axes.spines.right':False})
fig,axs=plt.subplots(2,2,figsize=(11,7),layout='constrained')
x=[r['iteration'] for r in rows]
def series(ax,key,color,label=None): ax.plot(x,[r[key] for r in rows],color=color,label=label,lw=1.6)
series(axs[0,0],'Mean reward','#2563eb'); axs[0,0].set(title='Training reward',ylabel='Logged mean episode reward')
series(axs[0,1],'Mean episode length','#059669'); axs[0,1].axhline(1000,color='#888888',ls='--',label='20 s episode limit'); axs[0,1].legend(); axs[0,1].set(title='Episode length',ylabel='Control steps (1 step = 0.02 s)')
series(axs[1,0],'collection_s','#2563eb','Rollout collection');series(axs[1,0],'learning_s','#d97706','PPO update');axs[1,0].axvspan(0,19,color='#888888',alpha=.12); axs[1,0].set(title='Iteration timing (shaded: warm-up)',ylabel='Seconds');axs[1,0].legend()
series(axs[1,1],'Metrics/base_velocity/error_vel_xy','#7c3aed','XY error metric (m/s)');series(axs[1,1],'Metrics/base_velocity/error_vel_yaw','#dc2626','Yaw error metric (rad/s)');axs[1,1].set(title='Logged command metrics (not evaluation RMSE)',ylabel='Metric value');axs[1,1].legend()
for ax in axs.flat: ax.set_xlabel('PPO iteration');ax.grid(alpha=.18)
fig.suptitle('Go2 flat-ground baseline | 2048 environments | seed 42 | 120 iterations',fontsize=14)
fig.savefig(root/'training-summary.png',dpi=160)
