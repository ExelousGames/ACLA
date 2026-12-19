"""Complete 51-step selector and direct-output actor comparison. No application updates."""
import os
for k in ['MKL_NUM_THREADS','OPENBLAS_NUM_THREADS','OMP_NUM_THREADS']:os.environ[k]='2'
from experiment import *
import pandas as pd
from sklearn.ensemble import ExtraTreesRegressor
import torch
torch.set_num_threads(2)
seeds=[151,240,792]
branches=[np.load(DERIVED/(name+'-branches.npz')) for name in ['train','valid']]
def data(k):return np.concatenate([b[k] for b in branches])
assert np.array_equal(data('clip'),C) and np.array_equal(data('row'),d['row'])
assert all(str(b['sha'])==sha for b in branches)
R=data('reward')
Q=data('q')
B=R[:,:27]
S=R[:,27]
G=B@gamma
assert np.array_equal(B[:,:,:10],B[:,::9,:10].repeat(9,axis=1))
E=(B[:,::9,:10]@gamma[:10]).repeat(9,axis=1)
L=B[:,:,31:]@gamma[31:]
J=np.arange(len(R))
best=G.argmax(1)
early_mask=(E==E.max(1,keepdims=True))
# Give near-term choices the strongest possible suffix in the oracle diagnostic.
early_best=np.where(early_mask,G,-np.inf).argmax(1)
conflict=G.max(1)-G[J,early_best]>1e-7
assert np.array_equal(E,E[:,::9].repeat(9,axis=1))
def fit(x,y,train,test,seed,n=88):
    reg=ExtraTreesRegressor(n_estimators=n,max_features=.8,min_samples_leaf=3,n_jobs=3,random_state=seed)
    return reg.fit(x[train],y[train]).predict(x[test])
def centred(cost):return cost-cost.mean(1,keepdims=True)
def raw_policy(obs,teacher,train,test,seed,return_actor=False):
    # Continuous 51-pedal output, with no test-time scoring or enumeration. Same schedule for all teachers.
    torch.manual_seed(seed)
    x=torch.tensor(((obs-obs[train].mean(0))/np.maximum(obs[train].std(0),1e-5)).clip(-8,8),dtype=torch.float32)
    y=torch.tensor(teacher[train],dtype=torch.float32)
    nn=torch.nn
    net=nn.Sequential(nn.Linear(x.shape[1],96),nn.SiLU(),nn.Linear(96,96),nn.SiLU(),nn.Linear(96,51),nn.Tanh())
    opt=torch.optim.AdamW(net.parameters(),lr=.003)
    train_x=x[train]
    for epoch in range(34):
        for ix in torch.randperm(len(y)).split(256):
            loss=nn.functional.mse_loss(net(train_x[ix]),y[ix])
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
    if return_actor:
        center=obs[train].mean(0)
        scale=np.maximum(obs[train].std(0),1e-5)
        @torch.no_grad()
        def policy(features):
            return net(torch.tensor(((features-center)/scale).clip(-8,8),dtype=torch.float32)).numpy()
        return policy
    with torch.no_grad():return net(x[test]).numpy()
def learn(train,test,seed,cv=False):
    def score(y,features=F):
        return fit(features,centred(y),train,test,seed,56 if cv else 88)
    vals=score(G)
    near=score(E[:,::9]).argmax(1)
    # Choosing the suffix by the same full learner avoids a tie-break bias on actions 11 to 51.
    short=np.where((np.arange(27)//9)[None,:]==near[:,None],vals,-np.inf).argmax(1)
    out={'IQL_Q':Q[test].argmax(1),'Constant_1':np.zeros(test.sum(),int),'Near_then_full':short,
         'Full':vals.argmax(1),'Late2x':score(G+L).argmax(1),'No_discount':score(B.sum(2)).argmax(1),
         'Oracle_near':early_best[test],'Oracle':best[test]}
    if not cv:
        out['Full_no_preview']=score(G,F[:,:5]).argmax(1)
        out['Full_hidden']=score(G,H).argmax(1)
        rng=np.random.default_rng(seed)
        bad=G.copy()
        bad[train]=rng.permuted(G[train],axis=1)
        out['Shuffle']=score(bad).argmax(1)
        out['Raw_return']=fit(F,G,train,test,seed).argmax(1)
        out['Late_only']=score(L).argmax(1)
    return out
def actors(train,test,seed):
    labs={'Direct_near':library[early_best], 'Direct_full':library[best]}
    return {k:raw_policy(F,y,train,test,seed) for k,y in labs.items()}
def get_masks(idx):
    return {'all':np.ones(len(idx),bool),'conflict':conflict[idx],
            'negative_conflict':(G[idx].max(1)<0)&conflict[idx],
            'positive_conflict':(G[idx].max(1)>0)&conflict[idx],
            'all_negative':G[idx].max(1)<0,'no_conflict':~conflict[idx]}
def compare(idx,branches,acts,cont,cr,scale=1):
    # Nominal subsets here remain fixed under altered physics.
    trials={k:branches[np.arange(len(idx)),v] for k,v in acts.items()}
    trials['IQL_pedal']=branches[:,27]
    if cont:
        for i,k in enumerate(cont):trials[k]=cr[:,i]
    return trials
def clipav(z,c):
    return np.stack([z[c==i].mean(0) for i in np.unique(c)])
def report(tag,idx,trials,seed,chosen,cont):
    rows=[];steps=[]
    for group,flag in get_masks(idx).items():
        if not flag.any():continue
        ix=idx[flag];clips=C[ix]
        for k,v in trials.items():
            a=v[flag];dis=a*gamma
            ret=dis.sum(1)
            early=dis[:,:10].sum(1)
            late=dis[:,31:].sum(1)
            gap=G[ix].max(1)-ret
            vs=ret-(trials['Near_then_full'][flag]@gamma)
            costly=(early<np.max(E[ix],1)-1e-7)&(ret>G[ix,early_best[ix]]+1e-7)
            ped=(library[chosen[k][flag]] if k in chosen else (cont[k][flag] if k in cont else data('pedal')[ix]))
            diff=np.abs(ped-library[best[ix]])
            avg=np.column_stack([ret,early,late,gap,vs,abs(gap)<1e-7,costly,diff.mean(1),diff[:,31:].mean(1)])
            name=['total','first10','last20','missed','gain_vs_near','exact_best','beat_early_ceiling','mean_abs_pedal_gap','late_abs_pedal_gap']
            rows.append(dict(split=tag,subset=group,seed=seed,method=k,starts=len(ix),clips=len(np.unique(clips)),
                **dict(zip(name,avg.mean(0))),**dict(zip(['clip_'+m for m in name],clipav(avg,clips).mean(0)))))
            if tag=='validation':
                for t,(r0,g0,p0) in enumerate(zip(a.mean(0),dis.cumsum(1).mean(0),ped.mean(0))):
                    steps.append(dict(subset=group,method=k,seed=seed,step=t+1,reward=r0,cumulative=g0,pedal=p0))
    return rows,steps
def main():
    idx=J[va]
    summaries=[];steps=[];runs=[];plans=[];choices=[]
    for seed in seeds:
        act=learn(tr,va,seed)
        cont=actors(tr,va,seed)
        cr=rollout(idx,[],np.stack(list(cont.values()),axis=1))
        trials=compare(idx,R[va],act,cont,cr)
        rows,curves=report('validation',idx,trials,seed,act,cont)
        steps.extend(curves);summaries.extend(rows);runs.append(trials);plans.append(cont);choices.append(act)
        t=pd.DataFrame(rows)
        print('seed',seed,t[t.subset=='conflict'][['method','first10','last20','total','missed','beat_early_ceiling']].round(4).to_string(index=False),flush=True)
    curves=pd.DataFrame(steps).groupby(['subset','method','step']).mean(numeric_only=True).drop(columns='seed').reset_index()
    curves.to_csv(HERE/'simulated-steps.csv',index=False)
    np.savez_compressed(DERIVED/'predictions.npz',**{k:np.stack([z[k] for z in runs]) for k in runs[0]},
        **{'pedal_'+k:np.stack([z[k] for z in plans]) for k in plans[0]},
        **{'arm_'+k:np.stack([z[k] for z in choices]) for k in choices[0]})
    pd.DataFrame(summaries).to_csv(HERE/'simulated.csv',index=False)
    # Within-training set replication. Calibration of the proxy used pooled training telemetry.
    for s in np.unique(d['source'][tr]):
        hold=(d['source']==s)
        assert not (hold&va).any()
        act=learn(tr&~hold,hold,seeds[0],True)
        trials=compare(J[hold],R[hold],act,{},None)
        rows,_=report(s[-10:],J[hold],trials,seeds[0],act,{})
        summaries.extend(rows)
        print('withheld source',s[-10:],hold.sum(),conflict[hold].sum(),flush=True)
    pd.DataFrame(summaries).to_csv(HERE/'simulated.csv',index=False)
if __name__=='__main__':main()
