import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.font_manager import FontProperties
import numpy as np,csv
zh=FontProperties(fname='/mnt/c/Windows/Fonts/msyh.ttc')
fig,ax=plt.subplots(2,2,figsize=(12,7.1))
fig.subplots_adjust(left=.08,right=.96,top=.825,bottom=.11,hspace=.56,wspace=.22)
ink='#142d40';blue='#146f93';red='#cc5d32'
fig.text(.08,.93,'G1 双脚受载试验   /   物理步长对泥地反力和沉陷的影响',fontproperties=zh,fontsize=19,color=ink)
fig.text(.08,.875,'W25   |   0.4 s   |   20 ms 控制周期   |   固定站姿目标   |   双脚合力与最深分区',fontproperties=zh,fontsize=11,color=ink)
for a in ax.flat:
 a.spines[:].set_visible(False);a.grid(axis='y',color='#dce4e9',alpha=.85);a.tick_params(colors=ink,length=0,pad=6,labelsize=9)
for j,dt in enumerate(['5','1.25']):
 a=ax[0,j]
 for m,col in [('raw_d4a',blue),('implicit_06kg',red)]:
  v=np.load('b2/subtasks/diag_'+m+'_dt'+dt+'ms.npz')
  a.plot(v['time_s']-float(v['dt_s']),v['F_mud_z_total_N'],color=col,lw=1.25)
 a.set_title(dt+' ms 步长下的双脚竖直合力 (N)',loc='left',fontproperties=zh,color=ink,pad=10)
 a.set_xlabel('时间 (s)',fontproperties=zh,color=ink)
 a.set_xlim(0,.4);a.set_ylim(bottom=0)
with open('dt_summary.csv') as f: rows=list(csv.DictReader(f))
for j,(key,title) in enumerate([('max_depth_mm','最深分区沉陷 (mm)'),('impulse_Ns','竖直冲量 (N·s)')]):
 a=ax[1,j]
 for m,col,label in [('raw_d4a',blue,'原始黏性'),('implicit_06kg',red,'0.6 kg 近似')]:
  y=[float(r[key]) for r in rows if r['mode']==m]
  a.plot(range(5),y,'o-',lw=2,ms=5,color=col,label=label)
 a.set_xticks(range(5),['5','2.5','1.25','0.625','0.3125'])
 a.set_title(title,loc='left',fontproperties=zh,color=ink,pad=10)
 a.set_xlabel('物理步长 (ms)',fontproperties=zh,color=ink)
ax[1,1].legend(loc='lower right',prop=zh,frameon=False)
fig.text(.77,.93,'●',color=blue);fig.text(.79,.93,'原始黏性',fontproperties=zh,color=blue)
fig.text(.86,.93,'●',color=red);fig.text(.88,.93,'0.6 kg 近似',fontproperties=zh,color=red)
fig.savefig('M2.png',dpi=150)
