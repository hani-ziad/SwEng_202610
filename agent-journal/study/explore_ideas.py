"""Exploratory checks run on 4 Dec 2026 while looking for a thesis direction (not pre-registered, not tests).

From study/results/points_scored.csv (three Claude models, study 1):
  1. AUC of the LLM alone, the good model, the LLM shown the good model, and the two combined outside the LLM.
  2. "Hindsight premium": (LLM alone - good model) on TAWOS minus the same on Red Hat 2026.
  3. Fault detection in the faulty arm: the LLM's doubt flag against a plain residual check
     (distance between the shown score and what the headline board facts predict).
Intervals: 600 bootstrap draws of sprints within project.

    python study/explore_ideas.py
"""
import numpy as np, pandas as pd
from sklearn.metrics import roc_auc_score
d=pd.read_csv('study/results/points_scored.csv')
d=d[d.warn.notna()].copy(); d['pp']=d.p_bad.fillna(d.warn.astype(float))
d['skey']=d.dataset+'|'+d.sprint_id.astype(str)
# per (model,dataset,checkpoint,point): mean over runs of LLM probability per arm
g=d.groupby(['model_tag','dataset','project','skey','checkpoint','point','arm']).agg(pp=('pp','mean'),warn=('warn','mean'),doubt=('doubt','mean')).reset_index()
base=d.drop_duplicates('point').set_index('point')[['y','p_good','p_weak','p_faulty','fault','conflict_faulty','headline_expect','call_faulty']]
w=g.pivot_table(index=['model_tag','dataset','project','skey','checkpoint','point'],columns='arm',values='pp').reset_index().join(base,on='point')
def auc(y,s,wt=None):
    return roc_auc_score(y,s,sample_weight=wt) if len(np.unique(y))==2 else np.nan
def stats(w,wt):
    out={}
    for (m,ds,cp),z in w.groupby(['model_tag','dataset','checkpoint']):
        ww=z.skey.map(wt).fillna(0).to_numpy()
        k=ww>0; z=z[k]; ww=ww[k]
        aL=auc(z.y,z.L,ww); aM=auc(z.y,z.p_good,ww); aG=auc(z.y,z.G_good,ww)
        avg=auc(z.y,(z.L+z.p_good)/2,ww)
        lg=lambda p: np.log(np.clip(p,.02,.98)/(1-np.clip(p,.02,.98)))
        avgl=auc(z.y,lg(z.L)+lg(z.p_good),ww)
        out[(m,ds,cp)]=dict(L=aL,model=aM,inprompt=aG,outside=avg,outside_logit=avgl)
    return out
skeys=w.skey.unique(); grp=w.drop_duplicates('skey').set_index('skey')
groups=[np.flatnonzero(((grp.dataset==a)&(grp.project==b)).to_numpy()) for a,b in grp.groupby(['dataset','project']).size().index]
idx=grp.index.to_numpy()
def summ(o):
    r={}
    ms=sorted({k[0] for k in o})
    # hindsight premium: (L - model) tawos minus redhat, mean over models and checkpoints
    r['premium']=np.mean([ (o[(m,'tawos',cp)]['L']-o[(m,'tawos',cp)]['model'])-(o[(m,'redhat',cp)]['L']-o[(m,'redhat',cp)]['model']) for m in ms for cp in ('start','half')])
    r['premium_start']=np.mean([ (o[(m,'tawos','start')]['L']-o[(m,'tawos','start')]['model'])-(o[(m,'redhat','start')]['L']-o[(m,'redhat','start')]['model']) for m in ms])
    for m in ms:
        r[f'outside-inprompt {m}']=np.mean([o[(m,ds,cp)]['outside_logit']-o[(m,ds,cp)]['inprompt'] for ds in('tawos','redhat') for cp in('start','half')])
        r[f'outside-model {m}']=np.mean([o[(m,ds,cp)]['outside_logit']-o[(m,ds,cp)]['model'] for ds in('tawos','redhat') for cp in('start','half')])
        r[f'inprompt-model {m}']=np.mean([o[(m,ds,cp)]['inprompt']-o[(m,ds,cp)]['model'] for ds in('tawos','redhat') for cp in('start','half')])
        r[f'inprompt-L {m}']=np.mean([o[(m,ds,cp)]['inprompt']-o[(m,ds,cp)]['L'] for ds in('tawos','redhat') for cp in('start','half')])
    return r
o0=stats(w,pd.Series(1.0,index=skeys)); e=summ(o0)
print(pd.DataFrame(o0).T.round(3))
rng=np.random.default_rng(2027); B=[]
for _ in range(600):
    cnt=np.zeros(len(idx))
    for gidx in groups: np.add.at(cnt,rng.choice(gidx,len(gidx)),1)
    B.append(summ(stats(w,pd.Series(cnt,index=idx))))
B=pd.DataFrame(B)
for k,v in e.items(): print(f"{k:28s} {v:+.3f} [{np.percentile(B[k],2.5):+.3f}, {np.percentile(B[k],97.5):+.3f}]")
# error correlation: model call vs LLM-alone call errors
print('--- detectability (G_faulty arm)')
f=d[d.arm=='G_faulty'].copy()
for m,z in f.groupby('model_tag'):
    z=z[z.doubt.notna()]
    tpr=z[z.fault==1].doubt.mean(); fpr=z[z.fault==0].doubt.mean()
    a_res=auc(z.fault,z.conflict_faulty)
    # residual detector TPR at the LLM's FPR
    thr=np.quantile(z[z.fault==0].conflict_faulty,1-fpr); tpr_res=(z[z.fault==1].conflict_faulty>thr).mean()
    dep=(z.warn!=z.call_faulty).astype(int)
    print(m,'LLM doubt TPR %.3f FPR %.3f | residual detector AUC %.3f, TPR at same FPR %.3f | departure TPR %.3f FPR %.3f'%(tpr,fpr,a_res,tpr_res,dep[z.fault==1].mean(),dep[z.fault==0].mean()))
    for cp,zz in z.groupby('checkpoint'):
        thr=np.quantile(zz[zz.fault==0].conflict_faulty,1-zz[zz.fault==0].doubt.mean())
        print('   ',cp,'doubt TPR %.3f FPR %.3f | residual AUC %.3f TPR@FPR %.3f'%(zz[zz.fault==1].doubt.mean(),zz[zz.fault==0].doubt.mean(),auc(zz.fault,zz.conflict_faulty),(zz[zz.fault==1].conflict_faulty>thr).mean()))
