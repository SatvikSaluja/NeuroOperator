import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from pathlib import Path
from statistics import mean
import csv
P=Path('phase11')
def rows(f):return list(csv.DictReader((P/f).open()))
fig,(a,b)=plt.subplots(1,2,figsize=(10,4.6))
fig.subplots_adjust(left=.15,right=.965,top=.73,bottom=.24,wspace=.28)
ink='#122843';teal='#00756f';gray='#75859b'
fig.text(.035,.90,'Sub-bin event timing improves frozen neuron predictions',weight='bold',color=ink,fontsize=17)
fig.text(.035,.824,'64 simulated profiles per type   /   3 fixed GRU seeds   /   0.5 ms bins',color=gray,fontsize=11)
for i,(prefix,label) in enumerate([('','L5 pyramidal'),('type0-','L2 pyramidal'),('type1-','L2 basket')]):
 data=rows(prefix+'offset.csv');intervals=rows(prefix+'offset_pairs.csv')
 def avg(arm,k):return mean(float(r[k]) for r in data if r['arm']==arm and r['family']=='events')
 l=avg('left','rmse');f=avg('fractional','rmse')
 a.plot([l,f],[i,i],color='#c3ccd6',lw=3,zorder=1)
 for v,c,off in [(l,gray,.12),(f,teal,-.12)]:
  a.scatter(v,i,s=70,c=c,zorder=2)
  a.text(v+off,i,f'{v:.2f}',ha='left' if off>0 else 'right',va='center',color=c,weight='bold')
 for arm,dy,c in [('nearest',.12,gray),('fractional',-.12,teal)]:
  r=next(r for r in intervals if r['family']=='events' and r['arm']==arm and r['metric']=='rmse')
  m,low,hi=[-float(r[k]) for k in ('change','high','low')]
  b.errorbar(m,i+dy,xerr=[[m-low],[hi-m]],fmt='o',color=c,capsize=4,lw=2)
a.set_xlim(3,7.55);b.set_xlim(-.7,4);b.axvline(0,ls=':',color=gray)
for ax,title in [(a,'Voltage RMSE (mV)'),(b,'Reduction vs. bin-left (mV)')]:
 ax.set_title(title,loc='left',weight='bold',color=ink)
 ax.set_ylim(2.5,-.5);ax.set_yticks(range(3),['L5 pyramidal','L2 pyramidal','L2 basket'] if ax is a else [])
 ax.spines[:].set_visible(False);ax.tick_params(length=0,colors=ink,pad=8);ax.grid(axis='x',color='#e5ebef');ax.set_axisbelow(True)
fig.text(.15,.11,'● Fractional placement',color=teal);fig.text(.375,.11,'● Bin-left',color=gray)
fig.text(.61,.11,'● Fractional',color=teal);fig.text(.78,.11,'● Nearest bin',color=gray)
fig.text(.035,.028,'Bars show paired 97.5% bootstrap intervals across profiles. Both L2 types share the same profiles.',color=ink,fontsize=9)
fig.savefig(P/'timing.png',dpi=220);fig.savefig(P/'timing.pdf')
