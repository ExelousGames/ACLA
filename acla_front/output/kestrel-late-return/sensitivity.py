"""Replay unchanged policies with alternative dynamics. No refits on test outcomes."""
from fit import *
ix=J[va];p=dict(np.load(DERIVED/'predictions.npz'))
def get(name):return p['pedal_'+name] if 'pedal_'+name in p else library[p['arm_'+name]]
def ci(arr,clips):
    # Paired bootstrap resampling whole clips, keeping estimates start-weighted.
    uniq=np.unique(clips)
    rng=np.random.default_rng(270)
    count=np.array([(clips==c).sum() for c in uniq])
    sums=np.array([arr[clips==c].sum() for c in uniq])
    ids=rng.integers(len(uniq),size=(10000,len(uniq)))
    return np.quantile(sums[ids].sum(1)/count[ids].sum(1),[.025,.975])
names=['Near_then_full','Full','No_discount','Late2x','Late_only','Direct_near','Direct_full']
results=[]
for scale in [1.,.8,1.2]:
    paths=np.concatenate([get(k).transpose(1,0,2) for k in names],axis=1)
    if scale==1:
        # Replay the 48 conflicts to independently check that the saved pedal trajectories earn their reported values.
        pick=conflict[va]
    else:pick=np.ones(va.sum(),bool)
    r=rollout(ix[pick],[],paths[pick],scale)
    values={name:r[:,i*3:i*3+3].transpose(1,0,2) for i,name in enumerate(names)}
    if scale==1:
        assert all(np.allclose(values[k],p[k][:,pick],atol=1e-6) for k in names)
        values={k:p[k] for k in names}
    for subset,flag in get_masks(ix).items():
        for k in names:
            base='Direct_near' if k.startswith('Direct') else 'Near_then_full'
            dis=values[k][:,flag]*gamma
            pair=dis-values[base][:,flag]*gamma
            a=pair.sum(2).mean(0)
            b=pair.sum(2).mean(1)
            lo,hi=ci(a,C[va][flag])
            results.append(dict(scale=scale,subset=subset,n=int(flag.sum()),clips=len(np.unique(C[va][flag])),method=k,baseline=base,
                average=dis.sum(2).mean(),gain=a.mean(),seed_min_gain=b.min(),seed_max_gain=b.max(),boot_low=lo,boot_high=hi,
                early=dis[:,:,:10].sum(2).mean(),middle=dis[:,:,10:31].sum(2).mean(),late=dis[:,:,31:].sum(2).mean(),
                raw_start=values[k][:,flag,:10].mean(),raw_finish=values[k][:,flag,-10:].mean(),
                wins=(a>1e-6).sum(),losses=(a< -1e-6).sum()))
    print('scale',scale,flush=True)
tab=pd.DataFrame(results)
tab.to_csv(HERE/'sensitivity.csv',index=False)
print(tab[(tab.subset.isin(['conflict','all'])) & (tab.method.isin(['Full','Late2x','No_discount','Direct_full']))].round(5).to_string(index=False))
# Trace every difficult test start, exposing controls and measured outcomes for each method and seed.
cases=[]
for k in names:
    pedal=get(k)
    for i in np.flatnonzero(conflict[va]):
        for j,seed in enumerate(seeds):
            v=p[k][j,i]
            cases.append(dict(method=k,seed=seed,clip=int(C[va][i]),row=int(d['row'][va][i]),speed=F[va][i,0],target=F[va][i,1],
                best=G[va][i].max(),early_best=G[va][i,early_best[va][i]],total=v@gamma,first10=v[:10]@gamma[:10],last20=v[31:]@gamma[31:],
                **{'pedal_'+str(l+1):u for l,u in enumerate(pedal[j,i])},**{'reward_'+str(l+1):u for l,u in enumerate(v)}))
pd.DataFrame(cases).to_csv(HERE/'difficult-starts.csv',index=False,float_format='%.8f')
