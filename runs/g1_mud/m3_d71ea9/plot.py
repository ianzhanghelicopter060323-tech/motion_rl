import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.font_manager import FontProperties
from pathlib import Path
import numpy as np
zh=FontProperties(fname='/mnt/c/Windows/Fonts/msyh.ttc')
D=Path(__file__).parent
data=np.genfromtxt(D/'review.csv',delimiter=',',skip_header=1)
fig,axes=plt.subplots(1,2,figsize=(12,4.6))
fig.subplots_adjust(left=.065,right=.96,wspace=.23,top=.72,bottom=.2)
ink='#173245'; blue='#137d80'; rust='#b8512f'
fig.text(.06,.885,'G1 站姿受载   /   细化物理步长后，沉陷差异逐渐缩小',fontproperties=zh,fontsize=17,color=ink)
fig.text(.06,.815,'W25   |   原始 D4-A   |   0.40 s 静载   |   20 ms 控制周期   |   每档步长减半',fontproperties=zh,color=ink)
a,b=axes
for ax in axes:
 ax.set_axisbelow(True);ax.spines[:].set_visible(False);ax.grid(axis='y',color='#dce4e9');ax.tick_params(colors=ink,length=0,pad=7,labelsize=9)
 ax.set_xlabel('物理步长 (ms)',fontproperties=zh,color=ink)
x=np.arange(len(data))
a.plot(x,data[:,1],color=blue,marker='o',lw=2)
a.set_xticks(x,[f'{v:.4g}' for v in data[:,0]],rotation=28)
a.set_ylim(4,19)
for i,y in enumerate(data[:,1]):a.text(i,y+.68,f'{y:.2f}',ha='center',fontsize=9,color=ink)
a.set_title('最大沉陷 (mm)',loc='left',fontproperties=zh,color=ink)
diff=np.maximum(abs(data[2:,1]-data[:-2,1]),abs(data[1:-1,1]-data[:-2,1]))
b.bar(x[:-2],diff,color=[blue if v<=1 else rust for v in diff],width=.58)
b.axhline(1,color=ink,ls='--',lw=1)
b.set_ylim(0,max(diff)*1.2)
b.set_xticks(x[:-2],[f'{v:g}' for v in data[:-2,0]],rotation=28)
for i,y in enumerate(diff):b.text(i,y+(.58 if y<1 else .15),f'{y:.3f}',ha='center',fontsize=9,color=ink)
b.set_title('与后两档的最大沉陷差 (mm)   /   虚线为 1 mm 门槛',loc='left',fontproperties=zh,color=ink)
fig.savefig(D/'step.png',dpi=155)
