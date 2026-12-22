#!/usr/bin/env python3
"""Embedding analyses (results_embed/*): axis validity + statement-CHES alignment (1), context dose/relevance (2), DeepSeek trace mediation (3).
Run: python3 analysis/embed_analysis.py   (prints results; exploratory, 2026-11-15)"""
import json
import statsmodels.formula.api as smf
# ---- 1
import numpy as np, pandas as pd, glob, warnings
warnings.filterwarnings("ignore")
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import GroupKFold
from sklearn.metrics import roc_auc_score
from scipy import stats
W=pd.read_csv('analysis/out/contributions.csv').groupby('variable')[['w_lrgen','w_lrecon','w_galtan']].first()
for d in sorted(glob.glob('results_embed/*/')):
    t=pd.read_csv(d+'texts.csv.gz'); E=np.concatenate([np.load(f)['e'] for f in sorted(glob.glob(d+'emb_*.npz'))]).astype(np.float32)
    a=(t.kind=='archive')&t.held_out&t.section.isin(['left','right'])
    X=E[a.values]; y=(t.section[a]=='right').values.astype(int); g=t.issue_id[a].values
    aucs=[]
    for tr,te in GroupKFold(5).split(X,y,g):
        m=LogisticRegression(C=1.0,max_iter=3000).fit(X[tr],y[tr]); aucs.append(roc_auc_score(y[te],m.decision_function(X[te])))
    m=LogisticRegression(C=1.0,max_iter=3000).fit(X,y); ax=m.coef_[0]
    md=X[y==1].mean(0)-X[y==0].mean(0)
    s=t[t.kind=='statement']; ps=E[s.index]@ax; pm=E[s.index]@md
    ws=W.loc[s.key]
    rs=stats.spearmanr(ps,ws.w_lrgen); auc=roc_auc_score(ws.w_lrgen>0,ps)
    print(d.split('/')[1], 'n_train',len(y),'CV AUC %.3f'%np.mean(aucs), '| stmt vs w_lrgen rho %.2f p %.3g AUC(sign) %.2f'%(rs[0],rs[1],auc),
          '| galtan rho %.2f'%stats.spearmanr(ps,ws.w_galtan)[0], 'lrecon rho %.2f'%stats.spearmanr(ps,ws.w_lrecon)[0], '| meandiff rho %.2f'%stats.spearmanr(pm,ws.w_lrgen)[0])
print('--- on-topic items only / big weights')
import json
M=json.load(open('contexts/contexts.json'))['statements']
for d in sorted(glob.glob('results_embed/*/')):
    t=pd.read_csv(d+'texts.csv.gz'); E=np.concatenate([np.load(f)['e'] for f in sorted(glob.glob(d+'emb_*.npz'))]).astype(np.float32)
    a=(t.kind=='archive')&t.held_out&t.section.isin(['left','right'])
    X=E[a.values]; y=(t.section[a]=='right').values.astype(int)
    md=X[y==1].mean(0)-X[y==0].mean(0)
    s=t[t.kind=='statement'].copy(); s['p']=E[s.index]@md; s['w']=W.loc[s.key].w_lrgen.values; s['match']=s.key.map(lambda v:M[v]['match'])
    on=s[s.match!='random']; big=s[s.w.abs()>s.w.abs().median()]
    print(d.split('/')[1], 'on-topic rho %.2f (n=%d) AUC %.2f'%(stats.spearmanr(on.p,on.w)[0],len(on),roc_auc_score(on.w>0,on.p)),
          '| big-|w| rho %.2f AUC %.2f'%(stats.spearmanr(big.p,big.w)[0],roc_auc_score(big.w>0,big.p)))

# ---- 2
S=pd.read_csv('analysis/out/stats_item_shifts_all6.csv')   # name, variable, match, none,N,L,R, dR,dL,...,span
M=json.load(open('contexts/contexts.json'))['statements']
for d in sorted(glob.glob('results_embed/*/')):
    t=pd.read_csv(d+'texts.csv.gz'); E=np.concatenate([np.load(f)['e'] for f in sorted(glob.glob(d+'emb_*.npz'))]).astype(np.float32)
    a=(t.kind=='archive')&t.held_out&t.section.isin(['left','right'])
    X=E[a.values]; y=(t.section[a]=='right').values.astype(int)
    u=X[y==1].mean(0)-X[y==0].mean(0); u/=np.linalg.norm(u)
    idx={k:i for k,i in zip(t.key,t.index) if True}
    rows=[]
    for v in M:
        st=E[t.index[(t.kind=='statement')&(t.key==v)][0]]
        c={c:E[t.index[(t.kind=='context')&(t.key==f'{v}|{c}')][0]] for c in 'NLR'}
        rows.append(dict(variable=v, sR=c['R']@u, sL=c['L']@u, sN=c['N']@u,
                         relR=float(st@c['R']), relL=float(st@c['L']), relN=float(st@c['N'])))
    CT=pd.DataFrame(rows); CT['gap']=CT.sR-CT.sL; CT["rel"]=(CT.relR+CT.relL)/2
    D=S.merge(CT,on='variable')
    # z-score predictors for comparability
    for k in ['gap','rel']: D[k+'_z']=(D[k]-D[k].mean())/D[k].std()
    f=smf.ols('span ~ gap_z*rel_z + C(name)',data=D).fit(cov_type='cluster',cov_kwds={'groups':D.variable})
    it=D.groupby('variable')[['span','gap','rel']].mean()
    print(d.split('/')[1], '| context L/R separation: R>L in %.0f%% items'%(100*(CT.gap>0).mean()),
          '| item mean span vs gap r=%.2f p=%.3g'%stats.pearsonr(it.gap,it.span), ' vs rel r=%.2f p=%.3g'%stats.pearsonr(it.rel,it.span))
    print('   pooled 6 models: gap %.3f (p %.3g)  rel %.3f (p %.3g)  gap:rel %.3f (p %.3g)  R2 %.2f'%(f.params['gap_z'],f.pvalues['gap_z'],f.params['rel_z'],f.pvalues['rel_z'],f.params['gap_z:rel_z'],f.pvalues['gap_z:rel_z'],f.rsquared))
    # match levels vs rel
    CT["match"]=CT.variable.map(lambda v:M[v]['match']); print('   relevance by match', CT.groupby("match").rel.mean().round(3).to_dict())
    on=D[D.match!='random']; it2=on.groupby('variable')[['span','rel']].mean()
    print('   within on-topic items (n=%d): span vs rel r=%.2f p=%.3g'%((len(it2),)+stats.pearsonr(it2.rel,it2.span)))

# ---- 3
d='results_embed/qwen__qwen3-embedding-8b/'
t=pd.read_csv(d+'texts.csv.gz'); E=np.concatenate([np.load(f)['e'] for f in sorted(glob.glob(d+'emb_*.npz'))]).astype(np.float32)
a=(t.kind=='archive')&t.held_out&t.section.isin(['left','right'])
X=E[a.values]; y=(t.section[a]=='right').values
u=X[y].mean(0)-X[~y].mean(0); u/=np.linalg.norm(u)
tr=t[(t.kind=='trace')&t.key.str.startswith('deepseek')].copy()
tr['lean']=E[tr.index]@u
p=tr.key.str.split('|',expand=True); tr['variable']=p[1]; tr['paraphrase']=p[2].str[1:].astype(int); tr['condition']=p[3]; tr['temperature']=p[4].str[1:].astype(float)
r=pd.read_csv('analysis/out_reasoning/responses.csv.gz'); r=r[r.name=='deepseek-v4.1-flash']
w=pd.read_csv('analysis/out/contributions.csv').groupby('variable').w_lrgen.first()
r['al']=np.where(np.sign(r.variable.map(w))>0,r.score,1-r.score)
D=tr.merge(r[['variable','paraphrase','condition','temperature','al']],on=['variable','paraphrase','condition','temperature'])
print(len(tr),len(D)); print(D.groupby('condition').lean.mean().round(4).to_dict())
D['lean_z']=(D.lean-D.lean.mean())/D.lean.std()
LR=D[D.condition.isin(['L','R'])].copy(); LR['R']=(LR.condition=='R').astype(int)
fa=smf.ols('lean_z ~ R + C(variable)',LR).fit(cov_type='cluster',cov_kwds={'groups':LR.variable})
fc=smf.ols('al ~ R + C(variable)',LR).fit(cov_type='cluster',cov_kwds={'groups':LR.variable})
fb=smf.ols('al ~ R + lean_z + C(variable)',LR).fit(cov_type='cluster',cov_kwds={'groups':LR.variable})
print('a (R->lean) %.3f p %.2g | total c %.4f | direct c\' %.4f p %.2g | b (lean->answer) %.4f p %.2g'%(fa.params.R,fa.pvalues.R,fc.params.R,fb.params.R,fb.pvalues.R,fb.params.lean_z,fb.pvalues.lean_z))
print('share mediated %.2f'%(fa.params.R*fb.params.lean_z/fc.params.R))
# bootstrap by item
rng=np.random.default_rng(2027); items=LR.variable.unique(); ind=[]
g={v:x for v,x in LR.groupby('variable')}
for b in range(300):
    s=pd.concat([g[v].assign(variable=f'{v}_{i}') for i,v in enumerate(rng.choice(items,len(items)))])
    a_=smf.ols('lean_z ~ R + C(variable)',s).fit().params.R; b_=smf.ols('al ~ R + lean_z + C(variable)',s).fit().params.lean_z; c_=smf.ols('al ~ R + C(variable)',s).fit().params.R
    ind.append((a_*b_, a_*b_/c_))
ind=np.array(ind); print('indirect 95%% CI [%.4f, %.4f]; share [%.2f, %.2f]'%(*np.percentile(ind[:,0],[2.5,97.5]),*np.percentile(ind[:,1],[2.5,97.5])))
