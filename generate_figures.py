"""Regenerate CSC689 figures from the original results ZIP; no simulations.
Usage: python generate_figures.py "results (2)(1).zip" --out figures
Dependencies: numpy pandas scipy matplotlib
"""
import argparse, zipfile, json, hashlib, itertools
from pathlib import Path
from collections import Counter
import numpy as np
import pandas as pd
from scipy import stats
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

P=argparse.ArgumentParser(description=__doc__); P.add_argument('archive',type=Path); P.add_argument('--out',type=Path,default=Path('figures')); args=P.parse_args(); out=args.out; out.mkdir(parents=True,exist_ok=True)
A=['standard_QAOA_p2','original_FPC_noisy_only','original_FPC_hybrid_preview','auxiliary_selection_FPC_V1']; V=A[-1]
B=[V,'forced_original_uniform_z','forced_no_auxiliary','forced_centered_triangle_z']; C=[V,'screened_forced_no_auxiliary','practical_no_auxiliary_72','practical_no_auxiliary_81']
labels=dict(zip(A,['Standard QAOA','Original FPC','Hybrid FPC','V1'])); labels.update(dict(zip(B[1:],['Fixed Uniform Z','Fixed No Auxiliary','Fixed Triangle Z']))); labels.update(dict(zip(C[1:],['Screened No Aux','Practical No Aux 72','Practical No Aux 81'])))
colors=dict(zip(A,['#64748B','#386CB0','#D97706','#00877D'])); colors.update(dict(zip(B[1:],['#386CB0','#64748B','#D97706'])));colors.update(dict(zip(C[1:],['#386CB0','#64748B','#D97706'])))
envs=['ideal','finite_shot','device_noisy']; ename=dict(zip(envs,['Ideal','Finite-shot noiseless','Device-noisy'])); opts=['COBYLA','SPSA','Nelder-Mead','Powell']; expected=[84,96,312,208,320,352]; rows=[]; checks=[]; count_res=[]
with zipfile.ZipFile(args.archive) as z:
    names=set(z.namelist()); assert len(names)==len(z.namelist()),'Duplicate archive paths'
    for c in range(1,7):
        pre='results/csc689_heldout_checkpoints_v1/' if c==1 else f'results/csc689_campaign{c}_v1/new_heldout/'
        paths=sorted(n for n in names if n.startswith(pre) and n.endswith('.json' if c==1 else '_final.json'))
        assert len(paths)==expected[c-1],(c,len(paths))
        if c>1:
            proto=next(n for n in names if n.startswith(f'results/csc689_campaign{c}_v1/frozen_') and n.endswith('.json'))
            prot=json.loads(z.read(proto)); graphs=prot.get('graphs',prot.get('new_test_graphs')); lookup={}
            for g in graphs:
                gid=g.get('id',g.get('graph_id')); n=g['n']; edge=g['edges']; cuts=np.array([sum(((i>>u)^(i>>v))&1 for u,v in edge) for i in range(2**n)]); assert cuts.max()==g['maxcut_optimum']; lookup[gid]=cuts/cuts.max()
        for path in paths:
            d=json.loads(z.read(path)); arm=d['arm']; gid=d['graph_id']; env=d.get('environment','device_noisy'); dep=d.get('layer_count',2); ratio=d['noisy_ratio'] if c==1 else d['ratio']; assert 0<=ratio<=1
            if c>1 and env!='ideal':
                total=0; s=0.; optimal=0; sq=0.; cuts=lookup[gid]
                for r in range(1,6):
                    q=path.removesuffix('_final.json')+f'_validation_{"repeat" if c==2 else "rep"}{r}.json'; v=json.loads(z.read(q)); assert v['graph_id']==gid and v['arm']==arm and v['optimizer']==d['optimizer'] and v['restart']==d['restart'] and v['environment']==env; assert v['params']==d['params']; counts=v['counts']; n=sum(counts.values()); assert n==10000; total+=n
                    for bit,k in counts.items():
                        a=cuts[int(bit.replace(' ',''),2)];s+=k*a;sq+=k*a*a;optimal+=k*(a==1)
                assert total==50000; residual=abs(s/total-ratio); assert residual<1e-10,(path,residual); assert abs(optimal/total-d['optimal_probability'])<1e-10;count_res.append(residual)
            ac=d.get('accounts',{}); rows.append(dict(campaign=c,graph=gid,n=int(gid.split('n')[-1].split('_')[0]),depth=dep,environment=env,optimizer=d.get('optimizer','COBYLA'),restart=d['restart'],arm=arm,ratio=ratio,selected=d.get('selected_candidate'),training_seconds=d.get('elapsed_training_seconds',np.nan),calls=ac.get('total_training_calls',d.get('ideal_calls',0)+d.get('noisy_calls',0)),training_shots=ac.get('sampled_training_shots',d.get('training_noisy_shots',0)),validation_shots=d.get('validation_shots',0),source=path))
df=pd.DataFrame(rows); keys=['campaign','graph','depth','environment','optimizer','restart']; assert not df.duplicated(keys+['arm']).any(); assert (df.groupby(keys).size()==4).all(); assert len(df)==1372 and df.groupby(keys).ngroups==343
for c,arms in [(1,A),(2,A),(3,A),(4,A),(5,B),(6,C)]: assert set(df[df.campaign==c].arm)==set(arms)
df.to_csv(out/'verified_final_records.csv',index=False)
# Graph-level paired effects and exact sign-flip sensitivity test.
def paired(sub,control):
    w=sub.pivot(index=keys,columns='arm',values='ratio'); delta=(w[V]-w[control]).groupby('graph').mean().to_numpy(); n=len(delta); m=delta.mean(); se=stats.sem(delta); lo,hi=stats.t.interval(.95,n-1,loc=m,scale=se); p=stats.ttest_1samp(delta,0).pvalue; signs=np.array(list(itertools.product([-1,1],repeat=n)),dtype=np.int8); exact=np.mean(np.abs(signs@delta/n)>=abs(m)-1e-12); return dict(control=control,n=n,mean=m,lower=lo,upper=hi,p=p,signflip_p=exact)
def holm(p):
    p=np.array(p); ix=np.argsort(p); a=np.empty(len(p)); a[ix]=np.minimum(1,np.maximum.accumulate(p[ix]*(len(p)-np.arange(len(p))))); return a
s4=df[(df.campaign==4)&(df.depth==1)]; s5=df[(df.campaign==5)&(df.depth==1)]; s6=df[df.campaign==6]; s4all=df[df.campaign==4]
s5d2=df[(df.campaign==5)&(df.depth==2)&(df.optimizer=='COBYLA')&(df.restart.isin([0,1]))]; assert len(s5d2)==64; r5d2=[paired(s5d2,a) for a in B[1:]]
for r,h in zip(r5d2,holm([r['p'] for r in r5d2])):r['holm_p']=h
r4=[paired(s4,a) for a in A[:-1]]; r4all=[paired(s4all,a) for a in A[:-1]]; r5=[paired(s5,a) for a in B[1:]];r6=[paired(s6,a) for a in C[1:]]
for r,h in zip(r5,holm([r['p'] for r in r5])):r['holm_p']=h
for r,h in zip(r6[1:],holm([r['p'] for r in r6[1:]])):r['holm_p']=h
for name,rr in [('C4_depth1',r4),('C4_combined',r4all),('C5_depth1',r5),('C5_depth2_balanced',r5d2),('C6',r6)]:pd.DataFrame(rr).to_csv(out/f'{name}_paired_statistics.csv',index=False)
assert np.isclose(r4[-1]['mean'],.001177,atol=5e-7); assert np.isclose(r5[0]['mean'],.009465,atol=5e-7); assert np.isclose(r6[0]['mean'],.000190,atol=5e-7)
# All means, including optimizer breakdown, graph-equal means, and unequal allocation summaries.
df.groupby(['campaign','n','depth','environment','optimizer','arm']).ratio.agg(['mean','count']).to_csv(out/'stratified_means.csv')
df[df.campaign==2].groupby(['environment','optimizer','arm']).ratio.mean().unstack().to_csv(out/'C2_optimizer_means.csv')
s4.groupby(['optimizer','arm']).ratio.mean().unstack().to_csv(out/'C4_depth1_optimizer_means.csv')
means6=s6.groupby(['graph','arm']).ratio.mean().groupby('arm').mean(); times=s6.groupby('arm').training_seconds.mean(); saving=1-times[C[2]]/times[V]; assert np.isclose(saving,.19229,atol=1e-5)
for c in [1,2,3,4,5,6]:
    d=df[df.campaign==c]; checks.append(dict(campaign=c,records=len(d),conditions=len(d)//4,graphs=d.graph.nunique(),calls=int(d.calls.sum()),training_shots=int(d.training_shots.sum()),validation_shots=int(d.validation_shots.sum())))
assert df.calls.sum()==116663 and df.training_shots.sum()==73303040 and df.validation_shots.sum()==61000000
assert len(count_res)==1136
report=dict(archive_sha256=hashlib.sha256(args.archive.read_bytes()).hexdigest(),campaigns=checks,verified_sampled_records=len(count_res),verified_validation_distributions=5*len(count_res),max_ratio_residual=max(count_res),C6_graph_equal_means=means6.to_dict(),C6_training_seconds=times.to_dict(),C6_time_saving=saving,C5_statistics=r5,C5_depth2_balanced_statistics=r5d2,C6_statistics=r6,limitations='C1 uses saved checkpoint ratios; ideal final ratios read from saved results; no independent noisy optimization rerun; recorded timing excludes overhead.')
(out/'verification.json').write_text(json.dumps(report,indent=2)); print(json.dumps(report,indent=2))
# Slide-ready, independent figures: zero-origin bars; graph-level paired uncertainty; never interpolate missing depths.
plt.rcParams.update({'font.family':'DejaVu Sans','font.size':11,'axes.spines.top':False,'axes.spines.right':False,'axes.titleweight':'bold','svg.fonttype':'none','figure.dpi':150})
def base(title,subtitle,ylabel='Mean approximation ratio'):
    fig,ax=plt.subplots(figsize=(9.4,5.2)); fig.subplots_adjust(left=.12,right=.97,bottom=.21,top=.78); fig.text(.12,.94,title,fontsize=19,weight='bold'); fig.text(.12,.875,subtitle,fontsize=10,color='#475569'); ax.set_ylabel(ylabel);ax.grid(axis='y',alpha=.18);ax.set_axisbelow(True);return fig,ax
def save(fig,name):
    for ext in ['png','svg']:fig.savefig(out/f'{name}.{ext}',dpi=300,facecolor='white')
    plt.close(fig)
def bars(name,title,subtitle,series,arms):
    fig,ax=base(title,subtitle); vals=[series[a] for a in arms]; x=np.arange(len(arms)); ax.bar(x,vals,color=[colors[a] for a in arms],width=.58);ax.set_xticks(x,[labels[a] for a in arms]);ax.set_ylim(0,1);ax.bar_label(ax.containers[0],fmt='%.4f',padding=4);save(fig,name)
def grouped(name,title,subtitle,table,arms):
    fig,ax=base(title,subtitle); x=np.arange(len(table));w=.18
    for j,a in enumerate(arms):ax.bar(x+(j-1.5)*w,table[a],w,label=labels[a],color=colors[a]);
    ax.set_xticks(x,table.index);ax.set_ylim(0,1);ax.legend(ncol=4,loc='upper center',bbox_to_anchor=(.5,-.12),frameon=False,fontsize=9);save(fig,name)
def forest(name,title,subtitle,records):
    fig,ax=base(title,subtitle,'');y=np.arange(len(records));ax.axvline(0,color='#64748B',linestyle='--',lw=1); ax.grid(False);ax.grid(axis='x',alpha=.15)
    for i,r in enumerate(records):
        m=r['mean'];ax.errorbar(m,i,xerr=[[m-r['lower']],[r['upper']-m]],fmt='o',color='#00877D',capsize=5,markersize=7);p=r.get('holm_p',r['p']);ax.annotate(f"{m:+.5f}  |  p={p:.4f}",(m,i),xytext=(0,14),textcoords='offset points',ha='center',fontsize=9)
    ax.set_yticks(y,[labels[r['control']] for r in records]);ax.set_ylim(-.6,len(records)-.35);ax.invert_yaxis();ax.set_xlabel('V1 minus control (positive favors V1)');fig.subplots_adjust(left=.25,top=.78,bottom=.18);save(fig,name)
bars('C1_initial','C1 | Initial device-noisy comparison','7 graphs · depth 2 · COBYLA · 3 restarts',df[df.campaign==1].groupby('arm').ratio.mean(),A)
for e in envs:
    t=df[(df.campaign==2)&(df.environment==e)].groupby(['optimizer','arm']).ratio.mean().unstack().reindex(opts);grouped('C2_'+e,'C2 | Optimizer comparison',f'{ename[e]} · depth 2 · 2 graphs · descriptive means',t,A)
for n in [8,10]:
    for e in envs:
        t=df[(df.campaign==3)&(df.n==n)&(df.environment==e)].groupby(['depth','arm']).ratio.mean().unstack();fig,ax=base('C3 | Depth and solution quality',f'{n} qubits · {ename[e]} · COBYLA · {3 if n==8 else 2} graphs');
        for a in A:ax.plot(t.index,t[a],marker='o',lw=2,color=colors[a],label=labels[a],linestyle='none' if len(t)==3 else '-');
        ax.set_xticks(t.index);ax.set_xlabel('Logical layers / Trotter steps');ax.set_ylim(0,1.03);ax.legend(ncol=4,loc='upper center',bbox_to_anchor=(.5,-.20),frameon=False,fontsize=9);fig.subplots_adjust(bottom=.26);save(fig,f'C3_n{n}_{e}')
for n in [8,10]:
    t=df[(df.campaign==3)&(df.n==n)&(df.depth==10)].groupby(['environment','arm']).ratio.mean().unstack().reindex(envs);t.index=[ename[e] for e in t.index];grouped(f'C3_n{n}_depth10_environments','C3 | High-depth advantage disappears under noise',f'{n} qubits · depth 10 · COBYLA · {3 if n==8 else 2} graphs',t,A)
grouped('C4_depth1_optimizers','C4 | Low-depth replication','6 new graphs · depth 1 · device-noisy · 3 restarts per optimizer',s4.groupby(['optimizer','arm']).ratio.mean().unstack().reindex(opts[:2]),A)
forest('C4_depth1_paired','C4 | V1 relative to baselines','Depth 1 · 6 graph-level effects · individual 95% t intervals · raw p-values',r4)
bars('C5_depth1_means','C5 | Matched-screening ablation','8 graphs · depth 1 · 2 optimizers × 3 restarts · device-noisy',s5.groupby('arm').ratio.mean(),B)
forest('C5_depth1_paired','C5 | Does adaptive selection help?','8 graph-level effects · individual 95% t intervals · Holm-adjusted p-values',r5)
forest('C6_paired','C6 | No supported advantage over No Auxiliary','16 graph-level effects · individual 95% t intervals · primary raw p; secondary Holm p',r6)
fig,ax=base('C6 | Recorded training simulation time','88 paired conditions · arithmetic mean across conditions','Seconds per condition');arms=[V,C[2],C[3]];ax.bar(range(3),[times[a] for a in arms],color=[colors[a] for a in arms],width=.55);ax.set_xticks(range(3),[labels[a] for a in arms]);ax.bar_label(ax.containers[0],fmt='%.1f s',padding=4);ax.set_ylim(0,max(times)*1.25);ax.text(.5,.94,f'Practical 72: {saving:.1%} less time than V1',transform=ax.transAxes,ha='center',weight='bold');save(fig,'C6_training_time')
t=df[(df.campaign.isin([4,5,6]))&(df.arm==V)].groupby(['campaign','selected']).size().unstack(fill_value=0);fig,ax=base('Auxiliary choices | V1','Campaign-level counts, including secondary conditions','Share of conditions');bottom=np.zeros(len(t));
for k,l,col in [('original_uniform_z','Uniform Z','#386CB0'),('no_auxiliary','No Auxiliary','#64748B'),('centered_triangle_z','Triangle Z','#D97706')]:
    v=t[k]/t.sum(axis=1);ax.bar(range(len(t)),v,bottom=bottom,label=l,color=col,width=.58);bottom+=v.to_numpy()
ax.set_xticks(range(len(t)),[f'C{i} (n={t.loc[i].sum()})' for i in t.index]);ax.set_ylim(0,1);ax.legend(ncol=3,loc='upper center',bbox_to_anchor=(.5,-.12),frameon=False);save(fig,'C4_C6_selection')
print('Complete:',out)
