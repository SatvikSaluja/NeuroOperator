from analysis import *
import matplotlib.pyplot as plt
from matplotlib.backends.backend_pdf import PdfPages

ink,blue,red,gray='#182f45','#007878','#bd482a','#607589'
plt.rcParams.update({'font.size':10,'axes.spines.top':False,'axes.spines.right':False,
    'axes.labelcolor':ink,'text.color':ink,'axes.titlelocation':'left','axes.titleweight':'bold',
    'axes.edgecolor':gray,'xtick.color':gray,'ytick.color':gray,'pdf.fonttype':42})
def save(fig,name):
    for ext in ['pdf','png']:
        fig.savefig('figures/'+name+'.'+ext,dpi=210,facecolor='white')
    plt.close(fig)

def trace(ax,ys,labels,title):
    for line,c,label in zip(ys,[ink,red,blue],labels):
        ax.plot(line*1000,color=c,label=label,lw=1.6)
    ax.legend(frameon=False,fontsize=8,ncol=2,loc='upper left')
    ax.set(xlabel='Time (ms)',ylabel='Dipole (pA m)',title=title,xlim=(0,79))
    ax.margins(y=.28)

def main():
    f=np.load(O/'fixed.npz')
    pred=np.load(O/'pred.npz')
    data=load()
    fig,axs=plt.subplots(1,2,figsize=(11,3.4),layout='constrained')
    i=8
    trace(axs[0],[data['id'][1][i,:,::2].sum(0),pred['fno_id'].mean(0)[i].sum(0),
          read('seed')[i].sum(0)],['Trial 1','FNO','Trial 2'],'A   Same drives, different events')
    trace(axs[1],[f[k][i].sum(0) for k in ['truth','fno']],['HNN','FNO'],'B   Fixed seed, 11 ms peak error')
    save(fig,'traces')
    fig,axs=plt.subplots(1,2,figsize=(11,3.4),layout='constrained')
    for j in [0,1]:
        trace(axs[j],data['grid'+str(j)][1][[41,52],:,::2].sum(1),
              ['1.15 / 0.75','1.25 / 1.05'],['A   Distal input at 52 ms','B   Distal input at 32 ms'][j])
    save(fig,'ambiguity')
    fig,(a,b)=plt.subplots(1,2,figsize=(11,3.4),layout='constrained')
    rows=list(csv.DictReader(open(O/'inverse.csv')))
    for offset,split,c in [(-.1,'grid',blue),(.1,'off',red)]:
        for j,k in enumerate(['early','second','single','layers','both','dense']):
            r=next(r for r in rows if r['method']=='hnn' and r['split']==split and r['mode']==k and r['sigma']=='0.001')
            v,l,h=[float(r[z]) for z in ['mae','lo','hi']]
            b.errorbar(v,j+offset,xerr=[[v-l],[h-v]],fmt='o',color=c,capsize=3,label=split if j==0 else None)
    b.set(yticks=range(6),yticklabels=['Early','Second','Single','Layers','Both','Dense'],xlabel='Posterior mean gain MAE',title='B   HNN likelihood, 16 noise draws')
    b.legend(frameon=False)
    rows=list(csv.DictReader(open(O/'forward.csv')))
    for k,c in zip(['fno','mlp','ridge'],[blue,red,gray]):
        v=[next(float(r['rel']) for r in rows if r['model']==k and r['split']==s) for s in ['id','fine','timing','double','extra']]
        a.plot(v,'o-',color=c,label=k.upper())
    a.set(xticks=range(5),xticklabels=['ID','Fine','Late','Double','Gain'],ylabel='Mean relative L2',title='A   Generalization by condition',ylim=(.72,1.24))
    a.legend(frameon=False,ncol=3)
    save(fig,'comparison')
    fig,(a,b)=plt.subplots(1,2,figsize=(11,3.4),layout='constrained')
    rows=list(csv.DictReader(open(O/'coverage.csv')))
    a.plot([.45,1],[.45,1],color=gray,ls=':')
    for k,c in zip(['id','double','extra'],[blue,red,gray]):
        s=[r for r in rows if r['split']==k]
        a.plot([float(r['level']) for r in s],[float(r['coverage']) for r in s],'o-',color=c,label=k)
        b.plot([25,50,100],[float(s[2]['risk'+v]) for v in ['25','50','100']],'o-',color=c,label=k)
    a.set(xlabel='Nominal coverage',ylabel='Observed fraction',title='A   Whole aggregate trace')
    b.set(xlabel='Retained by lowest spread (%)',ylabel='Mean relative L2',title='B   Selective prediction')
    for ax in (a,b): ax.legend(frameon=False)
    save(fig,'uncertainty')
    slides=[
    ('Can a cortical surrogate recover mechanism?',None,'Two conductance gains • 1,444 HNN simulations • 36 trained networks',
     'The central test is whether a fast prediction preserves evidence about the circuit.'),
    ('Hidden event times dominate trial error','traces','A fixed event seed reduced mean FNO error from 0.855 to 0.452.',
     'Case 8 illustrates a peak switch even with relative error 0.215.'),
    ('Timing transfer improved, accuracy remained poor','comparison','The FNO beat the MLP on delayed drives. Their ID difference was inconclusive.',
     'At equal sample count, two protocols and denser sampling were close off grid.'),
    ('Distinct mechanisms can look similar','ambiguity','Labels give proximal excitation / L5 inhibition. The pair was selected for similarity.',
     'Changing the distal timing preserved this ambiguity. Both traces came from NEURON.'),
    ('Coverage did not make the surrogate reliable','uncertainty','45 of 48 ID traces fell in the 90% band. Its radius exceeded the median peak.',
     'Keeping only low spread cases increased ID error.'),
    ('Use the simulator for design decisions',None,'Off-grid gain MAE   •   HNN 0.090    Fixed FNO 0.109    Random-seed FNO 0.163',
     'Next test explicit event inputs, independent circuits and noise-aware likelihoods.')]
    with PdfPages('archive/exports/Faculty.pdf') as pdf:
        for j,(title,img,caption,end) in enumerate(slides):
            fig=plt.figure(figsize=(12.8,7.2))
            fig.text(.055,.925,f'NEUROOPERATOR     /     {j+1:02}     •     SIMULATION STUDY',color=blue,weight='bold',size=12)
            fig.text(.055,.81 if img else .61,title,size=26,weight='bold')
            if img:
                ax=fig.add_axes([.04,.255,.92,.495])
                ax.imshow(plt.imread('figures/'+img+'.png'))
                ax.axis('off')
            fig.text(.055,.15 if img else .45,caption,size=15,weight='bold')
            fig.text(.055,.08 if img else .33,end,size=14,color=gray)
            pdf.savefig(fig)
            plt.close(fig)
if __name__=='__main__':
    main()
