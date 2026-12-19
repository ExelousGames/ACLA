"""Recheck held-out measurements, example traces, matched control errors and figure inputs."""
from kestrel import *
import hashlib

def close(x,y,tol=3e-6):
    np.testing.assert_allclose(x,y,rtol=0,atol=tol)

check=json.loads((HERE/'checks/checks.json').read_text())
assert check['archive']['sha256']==hashlib.sha256(file.read_bytes()).hexdigest()==sha
close(check['archive']['actor_fit_acceleration_medians_m_s2'],cal,1e-9)
for path,digest in check['code_sha256'].items():
    assert hashlib.sha256((ROOT/'src/views/ai-driving-training'/path).read_bytes()).hexdigest()==digest
runs=pd.read_csv(HERE/'runs.csv')
allsteps=pd.read_csv(HERE/'steps.csv')
for (group,mode,method),s in allsteps.groupby(['group','mode','method']):
    a=runs[(runs.scale==100)&(runs.group==group)&(runs['mode']==mode)&(runs.method==method)]
    assert len(a)==3 and np.array_equal(s.step,np.arange(1,52))
    close(s.net,s.positive-s.penalty)
    close(np.cumsum(s.net.values*gamma),s.discounted)
    close(s.discounted.iloc[-1],a.total.mean())
    close(s.net.iloc[:10].sum(),a.early.mean())
    close(s.net.iloc[-10:].sum(),a.late.mean())
    close(s.penalty.iloc[-10:].sum(),a.cost_late.mean())
rec=pd.read_csv(HERE/'recovery'/'summary.csv')
rsteps=pd.read_csv(HERE/'recovery'/'steps.csv')
for (group,method),s in rsteps.groupby(['group','method']):
    a=rec[(rec.group==group)&(rec.method==method)].iloc[0]
    assert np.array_equal(s.step,np.arange(1,52))
    close(s.reward,s.positive-s.penalty)
    close(np.cumsum(s.reward.values*gamma),s.cumulative)
    close(s.cumulative.iloc[-1],a.discounted)
    close(s.reward.iloc[:10].sum(),a.first10)
    close(s.reward.iloc[31:].sum(),a.last20)
    close(s.penalty.iloc[31:].sum(),a.last20_penalty)
full=rsteps[(rsteps.group=='all')&(rsteps.method=='full')]
early=rsteps[(rsteps.group=='all')&(rsteps.method=='early')]
assert (np.flatnonzero(full.cumulative.values>early.cumulative.values)[0]+1)==24
ex=pd.read_csv(HERE/'examples.csv')
for (actor,clip,row,seed),s in ex.groupby(['actor','clip','row','seed']):
    assert np.array_equal(s.step,np.arange(1,52))
    close(s.discounted,np.cumsum(gamma*s.net.values))
    assert abs(s.pedal).max()<=1
    if actor.endswith('full'):
        other=ex[(ex.actor==actor.replace('full','early'))&(ex['clip']==clip)&(ex.row==row)&(ex.seed==seed)]
        assert len(other)==51
        assert s.net.iloc[:10].sum()<other.net.iloc[:10].sum()-.01
        assert s.net.iloc[-10:].sum()>other.net.iloc[-10:].sum()+.01
        assert s.discounted.iloc[-1]>other.discounted.iloc[-1]+.01
# Verify inputs to the matched validation subset. No off-track states or extra recordings.
vix=[];obsid=[]
for j,k in enumerate(idx):
    if not valid[k]:continue
    obs=lookup.get((C[k],d['row'][k]))
    if obs is not None and complete[obs]:
        vix.append(j);obsid.append(obs)
vix=np.array(vix);obsid=np.array(obsid)
close(H[idx[vix]],prep['h'][obsid])
targets=prep['values'][obsid,:,0]
forwards=(prep['values'][obsid,:,3]==1).all(1)
score_rows=[]
for seed in seeds:
    for fname in [f'traces-{seed}-100',f'extra-{seed}',f'discount-{seed}']:
        z=np.load(TMP/(fname+'.npz'))
        for k in z.files:
            if not k.startswith('fixed_'):continue
            method=k[6:]
            if method=='shuffled_residual':continue
            output=z[k]
            assert np.isfinite(output).all() and abs(output[:,:,0]).max()<=1
            if method in ['residual_early','residual_full']:
                model=Residual()
                model.load_state_dict(torch.load(TMP/f'{method}-{seed}.pt',weights_only=True))
                with torch.inference_mode():close(model(hidden[idx],Z[idx]).numpy(),output[:,:,0])
            if method=='saved':
                with torch.inference_mode():close(net('head')(hidden[idx]).numpy(),output[:,:,0])
            for group,mask in [('matched',np.ones(len(vix),dtype=bool)),('forward_only',forwards)]:
                mae=abs(output[vix[mask],:,0]-targets[mask])
                score_rows.append(dict(method=method,seed=seed,group=group,n=mask.sum(),mae=mae.mean(),
                                       mae_first10=mae[:,:10].mean(),mae_last10=mae[:,-10:].mean()))
pd.DataFrame(score_rows).to_csv(HERE/'matched-agreement.csv',index=False)
print(pd.DataFrame(score_rows).groupby(['group','method'])[['n','mae','mae_first10','mae_last10']].mean().round(5))
print('Verified',len(allsteps)//51,'recorded-start and',len(rsteps)//51,'recovery profiles.',len(ex)//51,'individual example plans passed.')
