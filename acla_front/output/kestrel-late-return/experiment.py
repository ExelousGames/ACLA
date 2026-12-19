"""Offline 51-step policy experiment. Execute with python -B experiment.py, then fit.py."""
from pathlib import Path
import numpy as np, hashlib, json, itertools, base64, subprocess, sys
HERE=Path(__file__).resolve().parent
ROOT=HERE.parents[1]
CACHE=ROOT/'.tmp/iql-delay-1217'
DERIVED=ROOT/'.tmp/kestrel-late-return-derived'
DERIVED.mkdir(exist_ok=True)
folder=Path('F:/self driving model training')
model=folder/'kestrel-self-driving-model-v0.4.4.0-IQL.json'
sha=hashlib.sha256(model.read_bytes()).hexdigest()
doc=json.loads(model.read_bytes())
config=doc['configuration']
m=doc['model']
assert doc['algorithm']=='iql'
times=np.array(config['actions']['planTimesSeconds'])
assert np.allclose(times,np.arange(51)*.1)
gamma=config['learning']['discount']**(times/config['learning']['discountIntervalSeconds'])
# All possible combinations in three consecutive blocks.
levels=[1.,.35,-.45]
library=np.repeat(np.array(list(itertools.product(levels,repeat=3))),[10,20,21],axis=1)
assert library.shape==(27,51)
acc=[-13.272386122384976,-1.9841286563054914,3.7858751085017794]
ref=dict(np.load(CACHE/'choice-profiles.npz'))
data=[]
z=np.load(CACHE/'bench-data.npz')
for key,name in [('train','prepared'),('validation','seq-roll')]:
    ds=np.load(CACHE/(name+'.npz'))
    assert str(ds['sha'])==sha
    manifest=json.loads(str(ds['manifest']))
    assert manifest['generation']==(folder/'prepared-driving-samples/samples.current').read_text().strip()
    use=(z['partition']==key)&(z['tail']==.9)
    ids=z['origin'][use]
    assert len(np.unique(ids))==len(ids)
    parts={name:ds[name][ids] for name in ['x','h','source','telemetry','row','clipIndex','partition','time','map','cam']}
    for k in ['source','row','clipIndex','partition','map']: assert np.array_equal(parts[k],z[k][use])
    data.append(parts)
for k in ['source','telemetry']:assert not set(data[0][k])&set(data[1][k])
d={k:np.concatenate([p[k] for p in data]) for k in data[0]}
assert set(d['map'])=={'monza'}
X=d['x'].astype(float)
C=d['clipIndex']
tr=d['partition']=='train'
va=~tr
H=d['h']
# Position encoding here is normalized lap progress, not world position.
phase=np.arctan2(X[:,52],X[:,53])/(2*np.pi)%1.
rows=[[*row,key] for row,key in zip(np.column_stack([C,phase,X[:,3]*360,X[:,57]*8,X[:,54:57],X[:,-1]*360,d['row']]).tolist(),d['partition'])]
def rollout(idx,lib,extra=None,scale=1.):
    if extra is None: extra=np.empty((len(idx),0,51))
    assert extra.shape[0]==len(idx) and extra.shape[2]==51
    pkt=dict(rows=[rows[i] for i in idx],sha=sha,manifest=manifest,scale=scale,acc=acc,library=np.asarray(lib).tolist(),
             nextra=extra.shape[1],extra=base64.b64encode(np.ascontiguousarray(extra,dtype='<f4')).decode())
    raw=subprocess.run(['node',str(HERE/'rollout.cjs')],input=json.dumps(pkt).encode(),stdout=subprocess.PIPE,check=True).stdout
    r=np.frombuffer(raw,dtype='<f8').reshape(len(idx),len(lib)+extra.shape[1],51)
    assert np.isfinite(r).all()
    return r
def features(x,clips):
    speed=x[:,3].astype(float)*360
    target=x[:,-1].astype(float)*360
    p=np.arctan2(x[:,52],x[:,53])/(2*np.pi)%1.
    ahead=p[:,None]+(np.arange(51)*.1)*speed[:,None]/(3.6*ref['length'][clips,None])
    goals=np.empty_like(ahead)
    for k in np.unique(ref['profile'][clips]):
        use=ref['profile'][clips]==k
        n=ref['knot_count'][k]
        goals[use]=np.interp(ahead[use]%1.,ref['knot_phase'][k,:n],ref['knot_target'][k,:n])
    # Lap endpoints share the same sin/cos phase but the observation carries its exact current target.
    assert np.max(abs(goals[p!=0,0]-target[p!=0]))<.01
    goals[:,0]=target
    # No clip ID used as a feature. No measured future. All models get same fixed speed profile.
    delta=speed[:,None]-goals
    return np.c_[speed,target,speed-target,x[:,54:56],delta[:,1::3],delta.max(1),delta.min(1),delta.mean(1)]
F=features(X,C)
def checkpoint():
    W=np.asarray(m['outputWeights'][:-1],dtype=np.float32)
    return np.tanh((H@W[:,:-1].T+W[:,-1]).reshape(len(H),51,8)[:,:,0])
def saved_q(h,x):
    # min target Q for fixed command plans with unchanged steering and forward direction.
    qs=[]
    for bank in m['iql']['targetQWeights']:
        flat=np.array(bank,dtype=np.float32)
        w=flat[:128*333].reshape(128,333)
        readout=flat[128*333:].reshape(52,129)[0]
        state=h@w[:,:128].T+w[:,-1]
        ctrl=w[:,128:-1].reshape(128,51,4)
        state=state+ctrl[:,:,3].sum(1)+x[:,56:57].astype('f')*ctrl[:,:,1].sum(1)
        arms=library.astype('f')@ctrl[:,:,0].T
        qs.append(np.column_stack([np.tanh(state+arm)@readout[:-1]+readout[-1] for arm in arms]))
    return np.minimum(*qs)
if __name__=='__main__':
    print(sha,manifest,'training / validation',tr.sum(),va.sum(),flush=True)
    # Re-encode all current/history camera projections and original non-image features.
    sys.path.insert(0,str(ROOT/'scripts'))
    import torch
    from kestrel_forward import Kestrel
    torch.set_num_threads(3)
    with torch.no_grad():
        enc=Kestrel(doc)
        hidden=enc.encode(torch.tensor(d['x']),torch.tensor(d['cam']),projected=True)
        print('max hidden deviation',abs(hidden.numpy()-H).max(),flush=True)
        assert abs(hidden.numpy()-H).max()<.0001
        assert np.max(abs(checkpoint()-enc.raw(hidden)[:,:,0].tanh().numpy()))<.0002
    q=saved_q(H,X)
    a=checkpoint()
    for part,flag in [('valid',va),('train',tr)]:
        idx=np.flatnonzero(flag)
        r=rollout(idx,library,a[idx,None,:])
        np.savez(DERIVED/(part+'-branches.npz'),reward=r,q=q[idx],pedal=a[idx],clip=C[idx],row=d['row'][idx],sha=sha)
        ret=r[:,:27]@gamma
        early=(r[:,:27:9,:10]@gamma[:10]).repeat(9,axis=1)
        conflict=np.max(np.where(early==early.max(1,keepdims=True),ret,-np.inf),1)<ret.max(1)-1e-7
        print(part, 'conflicts',conflict.sum(),len(np.unique(C[idx][conflict])),'best plans',np.bincount(ret.argmax(1)),flush=True)
