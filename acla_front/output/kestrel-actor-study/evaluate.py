"""Independent measurement using Kestrel's TypeScript reward and the actual neural outputs."""
from study import *
import subprocess,struct,time,sys

def initialize(kind,name,seed):
    torch.manual_seed(seed)
    actor=net(kind)
    if name not in ('saved','init'):
        actor.load_state_dict(torch.load(TMP/f'{name}-{seed}.pt',weights_only=True))
    return actor.eval()

@torch.no_grad()
def generate(names,seed,ids,scale):
    """Plan once, and drive 51 simulated decisions with fresh full plans and measured feedback."""
    policies={}
    for name in names:
        kind='head' if name in ['saved','head_early','head_full'] else ('blind' if name=='blind' else 'preview')
        actor=initialize(kind,name,seed)
        u=actor(features(kind)[ids]).numpy()
        assert u.shape==(len(ids),51) and np.isfinite(u).all() and abs(u).max()<=1
        policies['fixed_'+name]=u
        if kind=='head':
            # Subsequent counterfactual camera images are unavailable.
            continue
        # Roll out the policy in float64. Only the neural inputs/outputs are float32.
        commands=[]
        speed=v0[ids]+scale*(v1[ids]-v0[ids])
        dist=s0[ids]+(speed+v0[ids])/72
        plans=u
        for t in range(51):
            pedal=plans[:,0:1]
            commands.append(pedal)
            p=pedal[:,0].astype(float)
            after=np.maximum(0,speed+scale*.36*(coast+(gas-coast)*np.maximum(p,0)+(brake-coast)*np.maximum(-p,0)))
            dist=dist+(speed+after)/72
            speed=after
            if t<50:
                z=grid(tensor(speed[:,None]),tensor(dist[:,None]),tensor(pedal),kind=='blind')
                plans=actor(z).numpy()
                assert plans.shape==u.shape and np.isfinite(plans).all()
        cmd=np.concatenate(commands,1)
        policies['rolling_'+name]=cmd
    return policies

def score(policies,ids,scale):
    seq=np.stack(list(policies.values()),axis=1)
    header=dict(rows=[[*r,p] for r,p in zip(np.column_stack([C[ids],s0[ids]/L,v0[ids],X[ids,57]*8,X[ids,54:57],X[ids,-1]*360,d['row'][ids]]).tolist(),d['partition'][ids])],
        count=seq.shape[1],acc=cal,sha=sha,manifest=manifest,scale=scale)
    info=json.dumps(header,separators=(',',':')).encode()
    info+=b' '*(-len(info)%4)
    result=subprocess.run(['node',str(HERE/'score.cjs')],input=struct.pack('<I',len(info))+info+seq.astype('<f4').tobytes(),
        stdout=subprocess.PIPE,check=True)
    traces=np.frombuffer(result.stdout,'<f4').reshape(*seq.shape,4)
    assert np.isfinite(traces).all() and (traces[:,:,:,1]>=0).all()
    # Check feedback trajectory at every interval, independent from reward.
    speed=v0[ids,None]+scale*(v1[ids,None]-v0[ids,None])
    dist=s0[ids,None]+(speed+v0[ids,None])/72
    maxgap=0.
    for t in range(51):
        p=seq[:,:,t].astype(float)
        after=np.maximum(0,speed+scale*.36*(coast+(gas-coast)*np.maximum(p,0)+(brake-coast)*np.maximum(-p,0)))
        dist=dist+(speed+after)/72
        speed=after
        assert np.max(abs(speed-traces[:,:,t,2]))<.0001
        maxgap=max(maxgap,np.max(abs(np.interp(dist%L,px,py)-traces[:,:,t,3])))
    assert maxgap<.01, maxgap
    print(len(ids)*len(policies),'traces, max target gap',round(maxgap,6),flush=True)
    outputs={}
    for j,(name,u) in enumerate(policies.items()):
        values=traces[:,j]
        outputs[name]=np.concatenate([u[:,:,None],values],axis=-1)
        r=values[:,:,0]
        print(name,'all, original, additional',*((r[mask]@gamma).mean().round(5) for mask in [np.ones(len(r),bool),valid[ids],additional[ids]]),flush=True)
    return outputs

def run(seed,scale,quick=False):
    names=['init','saved']+methods if scale==1 else ['early','full','joint_early','joint_full']
    if quick:names=['saved','early','full','joint_early','joint_full']
    ids=idx if not quick else idx[::50]
    policies=generate(names,seed,ids,scale)
    results=score(policies,ids,scale)
    if not quick:
        np.savez(TMP/f'traces-{seed}-{round(scale*100)}.npz',**results,ids=ids)
    return results

if __name__=='__main__':
    for seed in ([seeds[0]] if 'quick' in sys.argv else seeds):
        for scale in ([.8,1.2] if 'sensitivity' in sys.argv else [1.]):
            print(seed,scale,flush=True)
            run(seed,scale,'quick' in sys.argv)
