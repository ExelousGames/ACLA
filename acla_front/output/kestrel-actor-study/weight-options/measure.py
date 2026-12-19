"""Unmodified Kestrel checkpoint. Rebuild IQL multipliers over all recorded controls."""
from pathlib import Path
import json,sys,hashlib
here=Path(__file__).resolve().parent
sys.path.insert(0,str(here.parent/'checks'))
from verify import (read_cache,read_archive,logged_checks,critic,Kestrel,folder,cache,np,torch)
import pandas as pd
torch.set_num_threads(2)
weights_file=folder/'kestrel-self-driving-model-v0.4.4.0-IQL.json'
def sha(path):return hashlib.sha256(path.read_bytes()).hexdigest()

def load():
    return read_cache('prepared','clipIndex row source telemetry partition label outcome map cam x h measured targetRow stepReward stepDiscount discount reward values manifest sha')
def choose(d):
    return np.flatnonzero((d['clipIndex']==618)&(d['row']==1211)).item()
def rules(p,s,measured,train_full):
    P=np.median(abs(p[train_full]))
    S=np.median(abs(s[train_full]))
    b=p/(abs(p)+P)
    u=s/(abs(s)+S)
    def legacy(x):return np.exp(np.clip(1.5*x,-np.log(100),np.log(100)))
    local=2**u
    mean=(local*measured).sum(1,keepdims=True)/measured.sum(1,keepdims=True)
    w={'current':legacy(p+s),'tenth':legacy(.1*p+s),'step':legacy(s),
       'smooth_step':local,'separate':2**b*local,'budget':2**b*local/mean,
       'protected':2**(u+.5*b*abs(u)),'uniform':np.ones_like(s)}
    assert np.allclose((w['budget']*measured).sum(1,keepdims=True)/measured.sum(1,keepdims=True),2**b)
    assert np.all((w['protected'][measured]-1)*s[measured]>=0)
    assert np.all((w['protected'][measured].astype('f')-1)*s[measured]>=0)
    return w,dict(plan=float(P),step=float(S))

def summary(name,x,mask,p,s):
    w=x[mask];a=s[mask];g=p[mask]
    avg=w.reshape(-1,3,17).mean(2)
    change=avg[:,2]-avg[:,0]
    spread=np.ptp(w,axis=1)
    asc=np.take_along_axis(w,np.argsort(a,axis=1),axis=1)
    assert (np.diff(asc,axis=1)>=-1e-8).all()
    mismatched=((w-1)*a<0)
    return dict(method=name,n=len(w),flat=(spread<=1e-6).sum(),floor=(w.max(1)<=.0100001).sum(),ceiling=(w.min(1)>=99.9999).sum(),
       flat_1pct=(w.max(1)/w.min(1)<=1.01).sum(),early_heavier=(change< -1e-6).sum(),late_heavier=(change>1e-6).sum(),tied=(abs(change)<=1e-6).sum(),
       wrong_side_fraction=mismatched.mean(),positive_below_1=((w<1)&(a>0)).sum()/(a>0).sum(),
       negative_above_1=((w>1)&(a<0)).sum()/(a<0).sum(),weight_mean=w.mean(),weight_min=w.min(),weight_max=w.max(),
       weight_at_bounds=((w<=.0100001)|(w>=99.9999)).mean(),mean_first17=avg[:,0].mean(),mean_last17=avg[:,2].mean(),
       median_effective_steps=np.median(w.sum(1)**2/(w*w).sum(1)),
       median_span_ratio=np.median(w.max(1)/w.min(1)),
       plan_mean_spearman=pd.Series(g.ravel()).corr(pd.Series(w.mean(1)),method='spearman') if w.std()>0 else np.nan)

@torch.no_grad()
def measure():
    doc=json.loads(weights_file.read_bytes())
    assert doc['algorithm']=='iql'
    d=load()
    idx=choose(d)
    tr=d['partition']=='train'
    va=d['partition']=='validation'
    assert va[idx] and not (tr&va).any()
    for k in ('source','telemetry','clipIndex'):
        assert set(d[k][tr]).isdisjoint(d[k][va])
    # Verify raw captures for the example as well as a sample from each recording.
    ids=np.r_[idx,np.flatnonzero(va)]
    manifest,meta,ticks,frames=read_archive([d,d],[None,ids],set(d['clipIndex'][tr]))
    print('Rebuilt archive',len(ticks),len(frames),flush=True)
    assert manifest['sha256']==sha(weights_file)
    assert manifest['generation']==json.loads(str(d['manifest']))['generation']
    for k in ('source','telemetry','label','outcome','partition'):
        assert np.array_equal([meta[c][k] for c in d['clipIndex']],d[k])
    obs=np.stack([ticks[c,r][-1] for c,r in zip(d['clipIndex'],d['row'])])
    assert np.array_equal(obs,d['x'])
    logged,returns,rewards,dt=logged_checks(d,ticks,doc['configuration'])
    net=Kestrel(doc)
    images,cached=map(np.stack,zip(*frames))
    cam_err=np.max(abs(net.project(torch.from_numpy(images)).numpy()-cached))
    assert cam_err<.0001
    h=net.encode(torch.from_numpy(obs),torch.from_numpy(d['cam']),projected=True).numpy()
    h_err=np.max(abs(h-d['h']))
    assert h_err<.0001
    bank=doc['model']['iql']
    measured=d['measured']
    ctrls=np.where(measured[:,:,None],d['values'][:,:,:4],0.)
    q=np.minimum(*[critic(w,h,ctrls) for w in bank['targetQWeights']])
    v=critic(bank['valueWeights'][0],h,ctrls,True)
    p=q[:,:1]-v[:,:1]
    s=q[:,1:]-v[:,1:]
    full=measured.all(1)
    assert (tr&full).sum()==14121 and (va&full).sum()==1051
    w,scales=rules(p,s,measured,tr&full)
    rate=np.zeros((len(full),3))
    rate[full]=rewards[full].reshape(-1,3,17).sum(2)/dt[full].reshape(-1,3,17).sum(2)
    improving=full&(rate[:,0]<rate[:,2])&(rate[:,2]<0)
    assert improving[idx] and (va&improving).sum()==486
    prior=pd.read_csv(here.parent/'clip-618-row-1211.csv')
    for k,x in [('plan_advantage',p[idx,0]),('step_advantage',s[idx]),('net_reward',rewards[idx]),('weight_used',w['current'][idx])]:
        assert np.allclose(prior[k],x,atol=1e-5)
    data=prior[['step','time_s','duration_s','pedal','steering','direction','speed_kmh','net_reward','net_reward_per_s']].copy()
    data['plan_advantage']=p[idx,0]
    data['step_advantage']=s[idx]
    for k,x in w.items():data['step_only' if k=='step' else k]=x[idx]
    data.to_csv(here/'clip-618-weights.csv',index=False,float_format='%.10g')
    print(data.iloc[[0,9,25,26,39,50]].round(5).to_string(index=False))
    metrics=[]
    for part,mask in [('train',tr),('validation',va)]:
        for group,flag in [('complete',full),('improving',improving)]:
            for k,x in w.items():
                metrics.append(dict(split=part,group=group,**summary(k,x,flag&mask,p,s)))
    table=pd.DataFrame(metrics)
    table.to_csv(here/'weight-summary.csv',index=False,float_format='%.10g')
    print(table[table.split=='validation'][['group','method','flat','flat_1pct','wrong_side_fraction','late_heavier','early_heavier','tied','median_effective_steps']].round(4).to_string(index=False))
    assert (table[(table.split=='validation')&(table.group=='improving')&(table.method=='current')].flat==279).all()
    case=[]
    for k,x in w.items():
        f=x[idx]
        first,mid,last=f.reshape(3,17).mean(1)
        case.append(dict(method=k,first17=first,middle17=mid,last17=last,late_early_ratio=last/first,weight_min=f.min(),weight_max=f.max(),
                       positive_steps_under_one=((s[idx]>0)&(f<1)).sum(),negative_steps_over_one=((s[idx]<0)&(f>1)).sum(),weight_mean=f.mean()))
    pd.DataFrame(case).to_csv(here/'example-summary.csv',index=False)
    audit=dict(checkpoint=manifest['sha256'],cache_checkpoint=str(d['sha']),archive=manifest['generation'],clips=len(meta),
           native_frames=len(images)*4,max_projection_error=float(cam_err),max_hidden_error=float(h_err),logged=logged,
           scales=scales,example_idx=int(idx),example_rate=rate[idx].tolist(),train_sources=len(set(d['source'][tr])),
           validation_sources=len(set(d['source'][va])),train_n=int(tr.sum()),validation_n=int(va.sum()))
    (here/'verification.json').write_text(json.dumps(audit,indent=2))
    return d,h,w,improving

if __name__=='__main__':measure()
