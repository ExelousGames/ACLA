"""Score each generated plan exactly once on matched synthetic test starts."""
from train import starts, seeds, methods, HERE, CHECKPOINT, actor, decode, estimate, np, torch
import base64, hashlib, json, subprocess
import pandas as pd


def evaluate(truth, plans, scale):
    message = dict(truth=truth.tolist(), runs=len(plans),scale=scale,
                   plans=base64.b64encode(plans.astype('<f8').tobytes()).decode())
    worker = subprocess.run(['node',str(HERE/'evaluate.cjs'),str(CHECKPOINT)],
                            input=json.dumps(message).encode(),stdout=subprocess.PIPE,check=True)
    arrays = np.frombuffer(worker.stdout,dtype='<f8').reshape(len(plans),len(truth),256)
    assert np.isfinite(arrays).all()
    state = arrays[:,:,-1]
    # Independently implemented bicycle models should agree on all obstacle outcomes.
    _, outcome = estimate(truth,plans.transpose(1,0,2,3).copy(),methods['full'],scale)
    assert np.array_equal(state,outcome.T)
    r,p,g,speed,advance = arrays[:,:,:-1].reshape(len(plans),len(truth),51,5).transpose(3,0,1,2)
    return state,r,p,g,speed,advance


def export(filename, table):
    table.to_csv(HERE/filename,index=False,float_format='%.8g')


def main(scale):
    x, truth, measurement = starts(np.random.default_rng(238423),1024)
    perm = np.random.default_rng(238424).permutation(len(x))
    group = {'all':np.ones(len(x),dtype=bool),'close':truth[:,0]<=2.,'other':truth[:,0]>2.}
    weights = np.load(HERE/'actors.npz')
    keys = [(seed,name) for seed in seeds for name in [*methods,'shuffled']]
    plans = []
    for seed,name in keys:
        net = actor()
        name0 = 'full' if name == 'shuffled' else name
        net.load_state_dict({k:torch.tensor(weights[f'{name0}_{seed}/{k}']) for k in net.state_dict()})
        with torch.inference_mode():
            plans.append(decode(net.eval()(x[perm] if name=='shuffled' else x)))
    plans = np.stack(plans)
    status,r,p,g,speed,advance = evaluate(truth,plans,scale)
    ret = np.cumsum(r*methods['full'],axis=2)
    raw = np.cumsum(r,axis=2)
    baseline = np.array([keys.index((seed,'early')) for seed,name in keys])
    first,last = r[:,:,:10].sum(2),r[:,:,31:].sum(2)
    measures = dict(cleared=status==1,contact=status==-1,incomplete=status==0,
                    reversed=(speed<-.01).any(2),finish_m=advance[:,:,-1],
                    first10=first,first10_penalty=p[:,:,:10].sum(2),first10_positive=g[:,:,:10].sum(2),
                    last20=last,last20_penalty=p[:,:,31:].sum(2),last20_positive=g[:,:,31:].sum(2),
                    raw_total=raw[:,:,-1],discounted=ret[:,:,-1],
                    delayed_win=(first<first[baseline])&(last>last[baseline])&(ret[:,:,-1]>ret[baseline,:,-1]))
    components = dict(reward=r,penalty=p,positive=g,cumulative=ret,raw_cumulative=raw,speed=speed,
                      pedal=plans[:,:,0],steer=plans[:,:,1],direction=plans[:,:,2],advance=advance)
    rows,pairs,steps,examples = [],[],[],[]
    for section,mask in group.items():
        for j,(seed,name) in enumerate(keys):
            idx = dict(group=section,method=name,seed=seed)
            rows.append(dict(**idx,n=int(mask.sum()),**{k:v[j,mask].mean() for k,v in measures.items()}))
            steps.append(pd.DataFrame(dict(**idx,step=np.arange(1,52),
                    **{k:v[j,mask].mean(0) for k,v in components.items()})))
            if section=='close':
                i = np.flatnonzero(mask)[0]
                examples.append(pd.DataFrame(dict(start=i,method=name,seed=seed,step=np.arange(1,52),
                    gap=truth[i,0],edge=truth[i,1],measured_gap=measurement[i,0],measured_edge=measurement[i,1],
                    target=truth[i,2],cleared=int(status[j,i]==1),contact=int(status[j,i]==-1),
                    **{k:v[j,i] for k,v in components.items()})))
        if scale!=1:
            continue
        boot = np.random.default_rng(29710).integers(0,mask.sum(),size=(2000,mask.sum()))
        for name,control in [('full','early'),('late2x','early'),('late2x','full'),('full','shuffled')]:
            for metric,values in measures.items():
                paired = np.array([values[keys.index((seed,name)),mask]-
                       values[keys.index((seed,control)),mask].astype(float) for seed in seeds])
                ci = np.quantile(paired.mean(0)[boot].mean(1),[.025,.975])
                pairs.append(dict(group=section,method=name,control=control,metric=metric,delta=paired.mean(),
                                  low=ci[0],high=ci[1],min_seed=paired.mean(1).min(),max_seed=paired.mean(1).max()))
    runs = pd.DataFrame(rows)
    summary = runs.drop(columns='seed').groupby(['group','method'],sort=False,as_index=False).mean()
    print('scale',scale)
    print(summary.round(4).to_string(index=False))
    if scale!=1:
        return summary.assign(scale=scale)
    steps = pd.concat(steps).drop(columns='seed').groupby(['group','method','step'],sort=False,as_index=False).mean()
    export('runs.csv',runs)
    export('summary.csv',summary)
    export('paired.csv',pd.DataFrame(pairs))
    export('steps.csv',steps)
    export('example.csv',pd.concat(examples))
    print('checkpoint',hashlib.sha256(CHECKPOINT.read_bytes()).hexdigest())
    print(runs[runs.group!='other'][['group','method','seed','cleared','first10','last20','discounted']].round(4).to_string(index=False))
    return summary.assign(scale=scale)


if __name__ == '__main__':
    export('sensitivity.csv',pd.concat([main(scale) for scale in (1.,.8,1.2)]))
