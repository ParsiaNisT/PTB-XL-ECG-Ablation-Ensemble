from pathlib import Path
import pandas as pd, numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
import argparse
cli=argparse.ArgumentParser(description='Regenerate result figures from aggregate CSV files.')
cli.add_argument('results_dir',type=Path)
cli.add_argument('output_dir',type=Path)
args=cli.parse_args()
R=args.results_dir
F=args.output_dir
P=F/'previews'
F.mkdir(parents=True,exist_ok=True)
P.mkdir(parents=True,exist_ok=True)
plt.rcParams.update({'font.family':'DejaVu Sans','font.size':9,'axes.spines.top':False,'axes.spines.right':False,'axes.labelcolor':'#233342','text.color':'#233342','axes.edgecolor':'#94a3b8','xtick.color':'#475569','ytick.color':'#475569','pdf.fonttype':42,'axes.titleweight':'semibold','axes.titlesize':10.5,'figure.facecolor':'white','savefig.facecolor':'white'})
def save(f,name):
 f.savefig(F/(name+'.pdf'),bbox_inches='tight',pad_inches=.08)
 f.savefig(P/(name+'.png'),dpi=145,bbox_inches='tight',pad_inches=.08);plt.close(f)
# Fig 3 paired seed differences, from saved results
v=pd.read_csv(R/'MultiSeed_Architecture_Study/recovery_all_runs.csv').pivot(index='ID',columns='Seed',values='AUROC')
t=pd.read_csv(R/'Final_Evaluation/native_test_results.csv')
t=t[(t.Subset=='pilot_unexposed')&t.ID.str.match(r'^A0[0-5]$')].pivot(index='ID',columns='Seed',values='AUROC')
f,ax=plt.subplots(1,2,figsize=(8.0,3.55),sharey=True,sharex=True)
ids=['A01','A02','A03','A04','A05']
cols=['#1976a4','#d97706','#41936b']; markers=['o','s','^']; offsets=[-.19,0,.19]
for a,d,title in zip(ax,[v,t],['Validation (fold 9)','Pilot-unexposed internal test']):
 for j,(s,c,m,o) in enumerate(zip([42,123,2026],cols,markers,offsets)):
  dif=100*(d.loc[ids,s]-d.loc['A00',s])
  a.scatter(dif,np.arange(len(ids))+o,s=40,marker=m,color=c,zorder=3,label=f'Seed {s}',edgecolor='white',linewidth=.45)
 mean=100*(d.loc[ids].mean(axis=1)-d.loc['A00'].mean())
 a.scatter(mean,np.arange(len(ids)),s=57,marker='D',edgecolors='#1e293b',facecolors='none',linewidths=1.1,zorder=4,label='Mean')
 a.axvline(0,color='#68788b',linestyle='--',linewidth=.9)
 a.set_yticks(np.arange(len(ids)),ids);a.set_ylim(len(ids)-.45,-.55);a.set_xlim(-.48,.46)
 a.grid(axis='x',color='#e4e9ef',linewidth=.7);a.set_title(title,pad=8);a.set_xlabel('AUROC difference vs A00 (pp)')
handles=[Line2D([0],[0],marker=m,color='none',markerfacecolor=c,markeredgecolor='white',markersize=7,label=f'Seed {s}') for s,c,m in zip([42,123,2026],cols,markers)]
handles.append(Line2D([0],[0],marker='D',color='none',markerfacecolor='none',markeredgecolor='#1e293b',markersize=7,label='Mean'))
f.legend(handles=handles,loc='lower center',ncols=4,bbox_to_anchor=(.5,-.015),frameon=False)
f.subplots_adjust(left=.10,right=.985,top=.89,bottom=.22,wspace=.10)
save(f,'Figure_3_Seed_Differences')
# Fig 4 patient-level paired confidence intervals
val=pd.read_csv(R/'Validation_Bootstrap/paired_comparisons.csv');val['Subset']='validation'
test=pd.read_csv(R/'Final_Evaluation/final_paired_bootstrap.csv')
tests=test.copy();tests['Comparison']=tests['Comparison'].str.replace('_seed42','',regex=False)
d=pd.concat([val,tests],ignore_index=True)
order=['M12 vs M09','M12 vs M09+M11','A04 vs A00']
labels=['M12 − M09','M12 − (M09+M11)','A04 − A00 (seed 42)']
f,a=plt.subplots(figsize=(8,4.0))
colors=['#64748b','#176c80','#d97706']
sub=['validation','pilot_unexposed','full_fold10']
labs=['Validation','Pilot-unexposed test','Full fold 10 (descriptive)']
for s,c,delta,l in zip(sub,colors,[-.22,0,.22],labs):
 q=d[d.Subset==s].set_index('Comparison').loc[order]
 pos=np.arange(3)+delta
 x=q.Difference_pp.to_numpy();lo=q.CI95_Lower_pp.to_numpy();hi=q.CI95_Upper_pp.to_numpy()
 a.errorbar(x,pos,xerr=[x-lo,hi-x],fmt='o',ms=5.0,color=c,capsize=3,linewidth=1.45,label=l,zorder=3)
a.axvline(0,color='#64748b',ls='--',lw=1);a.set_yticks(np.arange(3),labels);a.set_ylim(2.55,-.56)
a.set_xlabel('Paired macro AUROC difference (percentage points)')
a.set_xlim(-.22,.62);a.grid(axis='x',color='#e4e9ef')
a.legend(loc='lower center',bbox_to_anchor=(.5,-.28),ncols=3,frameon=False,fontsize=8)
f.subplots_adjust(left=.28,bottom=.23,right=.97,top=.98)
save(f,'Figure_4_Paired_Bootstrap')
# Fig 5 stress test
d=pd.read_csv(R/'Final_Evaluation/Robustness_And_Latency/noise_robustness_results.csv')
noise=['Gaussian','sinusoidal baseline wander 0.33 Hz','band-limited EMG-like noise 20-45 Hz']
models=['M09','M10','M11','M12','M09+M11','A00_seed42','A04_seed42']
colors={'M09':'#d97706','M10':'#64748b','M11':'#38845d','M12':'#176c80','M09+M11':'#9a4f96','A00_seed42':'#9c7b35','A04_seed42':'#5f76ae'}
styles=['--','-.','--','-','-','--',':']
markers=['o','v','s','o','D','^','x']
f,ax=plt.subplots(1,3,figsize=(8.6,3.55),sharey=True)
for a,k,title in zip(ax,noise,['Gaussian','Baseline wander (0.33 Hz)','EMG-like (20–45 Hz)']):
 for m,ls,marker in zip(models,styles,markers):
  g=d[(d.Model==m)&(d.Noise==k)].set_index('SNR_dB').loc[[20,10,5]]
  a.plot(range(3),g.AUROC_Drop_pp,color=colors[m],marker=marker,ms=4.2,lw=1.65 if m in ['M12','M09+M11'] else 1.05,ls=ls,label=m.replace('_seed42',' (42)'),alpha=1 if m in ['M12','M09+M11'] else .90)
 a.axhline(0,color='#94a3b8',lw=.8);a.set_xticks(range(3),['20','10','5']);a.set_xlabel('SNR (dB)');a.set_title(title,fontsize=10,pad=8);a.set_ylim(-.10,2.0);a.grid(axis='y',color='#e4e9ef')
ax[0].set_ylabel('Macro AUROC drop (pp)')
handles,labels=ax[0].get_legend_handles_labels()
f.legend(handles,labels,ncols=4,loc='lower center',bbox_to_anchor=(.50,-.015),frameon=False,fontsize=8.4)
f.subplots_adjust(left=.09,right=.99,top=.90,bottom=.28,wspace=.12)
save(f,'Figure_5_Noise_Robustness')
# Fig 6 measured cost, pair versus trio
l=pd.read_csv(R/'Final_Evaluation/Robustness_And_Latency/latency_results.csv')
f,ax=plt.subplots(1,3,figsize=(8.1,2.75))
a=l[l.Batch_Size==1].set_index('Model')
b=l[l.Batch_Size==64].set_index('Model')
order=['M12','M09+M11'];c=['#176c80','#9a4f96']
vals=[[a.loc[m,'Parameters']/1e6 for m in order],[a.loc[m,'Mean_ms'] for m in order],[b.loc[m,'Mean_ms'] for m in order]]
titles=['Parameters (millions)','Batch 1 mean latency (ms)','Batch 64 mean latency (ms)']
for j,(a,v,title) in enumerate(zip(ax,vals,titles)):
 bars=a.barh([0,1],v,color=c,height=.52);a.set_xlim(0,max(v)*1.24);a.set_yticks([0,1],order if j==0 else ['','']);a.invert_yaxis()
 a.set_title(title,fontsize=9.6,pad=10);a.spines['left'].set_visible(False);a.tick_params(axis='y',length=0);a.grid(axis='x',color='#e4e9ef',zorder=0)
 for bar,num in zip(bars,v):a.text(num+max(v)*.025,bar.get_y()+bar.get_height()/2,f'{num:.2f}',va='center',fontsize=8.9)
 pct=100*(1-v[1]/v[0]);a.text(.5,-.24,f'{pct:.1f}% fewer' if j==0 else 'Single-session estimate',transform=a.transAxes,ha='center',va='center',fontweight='semibold',fontsize=9)
f.subplots_adjust(left=.15,right=.98,top=.83,bottom=.28,wspace=.23)
save(f,'Figure_6_Ensemble_Cost')
print('Figures generated:',[x.name for x in F.glob('*.pdf')])
