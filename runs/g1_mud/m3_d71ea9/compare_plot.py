from pathlib import Path
import matplotlib
matplotlib.use('Agg')
from matplotlib.font_manager import FontProperties
import matplotlib.pyplot as plt
import numpy as np
D=Path(__file__).parent
zh=FontProperties(fname='/mnt/c/Windows/Fonts/msyh.ttc')
m=dict(np.load(D/'mud_final/substeps.npz'));r=dict(np.load(D/'long_rigid/substeps.npz'))
mc=np.load(D/'mud_final/control_steps.npz');rc=np.load(D/'long_rigid/control_steps.npz')
t=m['time_s']; fall=t[m['non_foot_fallen'][:,0]][0]; warn=t[m['ankle_pitch_below_mud_warn'][:,0]][0]
end=t[-1]
a='#17698a';b='#c7552e';ink='#143344'
fig,axs=plt.subplots(2,2,figsize=(12,7))
fig.subplots_adjust(left=.08,right=.96,top=.81,bottom=.115,hspace=.56,wspace=.25)
fig.text(.08,.93,'G1 固定策略回放   /   刚地与 W25 泥地',color=ink,fontproperties=zh,fontsize=19)
fig.text(.08,.875,'Exp09  ·  1 m/s  ·  seed 42  ·  物理步长 0.15625 ms      灰区为跌倒后记录，不参与首回合统计',fontproperties=zh,color=ink,fontsize=11)
def lateral(z,c):
 w,x,y,q=c['init_root_quat_wxyz'][0]
 yaw=np.arctan2(2*(w*q+x*y),1-2*(y*y+q*q))
 return (z['root_pos_w'][:len(t),0,:2]-c['init_root_pos_w'][0,:2])@[-np.sin(yaw),np.cos(yaw)]
for ax,title in zip(axs.flat,['骨盆高度 (m)','相对初始朝向的侧向位移 (m)','机体系前向速度 (m/s)','泥地双脚最深分区 (mm)']):
 ax.set_title(title,fontproperties=zh,color=ink,loc='left',pad=9)
 ax.spines[:].set_visible(False);ax.set_axisbelow(True);ax.grid(axis='y',color='#dde5ea')
 ax.set_xlim(0,end);ax.tick_params(length=0,labelsize=9,pad=5,colors=ink)
 ax.axvspan(fall,end,color='#e8edf1')
 ax.axvline(warn,ls=':',color='#96612b',lw=1)
 ax.axvline(fall,ls='--',color='#8b2d1b',lw=1)
 ax.set_xlabel('时间 (s)',fontproperties=zh,color=ink)
for z,c,color,lab in [(r,rc,a,'刚地'),(m,mc,b,'泥地')]:
 for ax,y in zip(list(axs.flat)[:3],[z['root_pos_w'][:len(t),0,2],lateral(z,c),z['root_lin_vel_b'][:len(t),0,0]]):
  ax.plot(t,y,lw=1.6,color=color,label=lab)
axs[0,0].axhline(.35,color=ink,lw=.8,ls='--',label='骨盆阈值')
axs[0,0].legend(prop=zh,frameon=False,loc='lower left')
axs[1,0].axhline(1,color=ink,lw=.8,ls='--')
for i,color,lab in [(0,'#296d5e','左脚'),(1,'#8751a3','右脚')]:
 axs[1,1].plot(t-t[0],m['foot_max_sinkage_m'][:,0,i]*1000,color=color,label=lab,lw=1.25)
axs[1,1].legend(prop=zh,frameon=False,loc='upper left')
fig.text(.08,.025,f'竖向点线为踝部首次预警（{warn:.3f} s），竖向虚线为首次触发跌倒判据（{fall:.3f} s）。',fontproperties=zh,color=ink)
fig.savefig(D/'replay.png',dpi=150)
fig.savefig('/tmp/m3replay_check.png',dpi=74)
