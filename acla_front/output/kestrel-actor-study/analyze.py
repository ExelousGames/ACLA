"""Start-matched comparisons. Resample whole clips within recordings, keep training seeds paired."""
from study import *
import pandas as pd
from functools import lru_cache

groups={'validation':valid[idx],'other_two':additional[idx]}
for number,s in enumerate(np.unique(d['source'][additional])):
    groups['extra_'+s[-8:]]=d['source'][idx]==s
assert np.array_equal(groups['validation'],~groups['other_two'])
for key,mask in groups.items():
    print(key,mask.sum(),len(set(C[idx][mask])))
def load(seed,scale=100):
    z=np.load(TMP/f'traces-{seed}-{scale}.npz')
    assert np.array_equal(z['ids'],idx)
    files=[z]
    if scale==100:
        ext=np.load(TMP/f'extra-{seed}.npz')
        assert np.array_equal(ext['ids'],idx)
        files.append(ext)
        discount=np.load(TMP/f'discount-{seed}.npz')
        assert np.array_equal(discount['ids'],idx)
        files.append(discount)
    return {k:obj[k] for obj in files for k in obj.files if k!='ids'}
def stats(r,p,a):
    w=r*gamma
    def first(t):return t[:,:10].sum(1)
    def last(t):return t[:,-10:].sum(1)
    return dict(total=w.sum(1),early=first(r),late=last(r),cost_early=first(p),cost_late=last(p),
                positive_early=first(r+p),positive_late=last(r+p),early_disc=first(w),late_disc=last(w),
                raw=r.sum(1),better_late=(last(r)>first(r)).astype(float),
                less_penalty=(last(p)<first(p)).astype(float),late_above_zero=(last(r)>0).astype(float),
                final20=r[:,31:].sum(1),cost_final20=p[:,31:].sum(1),strong_throttle=(a>.95).mean(1))
def write(name,rows):
    pd.DataFrame(rows).to_csv(HERE/name,index=False,float_format='%.9g')

@lru_cache(maxsize=None)
def bootstrap(group):
    # The point estimate is start-weighted. Hold recording identity fixed and vary clips.
    rng=np.random.default_rng(7719)
    clips=C[idx][groups[group]]
    records=d['source'][idx][groups[group]]
    keys,order,counts=np.unique(clips,return_inverse=True,return_counts=True)
    draws=[]
    for s in np.unique(records):
        j=np.unique(order[records==s])
        draws.append(rng.choice(j,(3000,len(j)),replace=True))
    boot=np.concatenate(draws,axis=1)
    return order,boot,counts[boot].sum(1)
pairs=[('full','early'),('full','moderate'),('equal','full'),('double','full'),('full','blind'),('joint_full','full'),('joint_full','joint_early'),
       ('joint_full','early'),('head_full','head_early'),('head_full','saved'),('weighted','copy'),('weighted','saved'),
       ('residual_full','saved'),('residual_full','residual_early'),('residual_full','shuffled_residual'),('full','saved')]
def interval(x,name):
    order,draws,n=bootstrap(name)
    diffs=np.bincount(order,weights=x)
    values=diffs[draws].sum(1)/n
    lo,hi=np.quantile(values,[.025,.975])
    return lo,hi

def main():
    runs=[];curves=[];contrasts=[];evidence=[];traces=[]
    for scale in [100,80,120]:
        stack={}
        for seed in seeds:
            data=load(seed,scale)
            metrics={}
            for key,path in data.items():
                mode,method=key.split('_',1)
                a,r,p,v,target=path.transpose(2,0,1)
                values=stats(r,p,a)
                metrics[key]=values
                for group,flag in groups.items():
                    meta=dict(scale=scale,group=group,mode=mode,method=method,seed=seed)
                    runs.append(dict(**meta,n=flag.sum(),**{k:v[flag].mean() for k,v in values.items()}))
                    if scale==100 and group in ['validation','other_two']:
                        avg=path[flag].astype(float).mean(0)
                        for t,(u,net,penalty,speed,goal) in enumerate(avg):
                            curves.append(dict(**meta,step=t+1,pedal=u,net=net,penalty=penalty,positive=net+penalty,
                              speed=speed,target=goal,discounted=(avg[:t+1,1]@gamma[:t+1])))
            for mode in ['fixed','rolling']:
                for name,base in pairs:
                    key=mode+'_'+name
                    refkey=mode+'_'+base
                    if key not in data or refkey not in data:continue
                    m1,m0=metrics[key],metrics[refkey]
                    diff={k:m1[k]-m0[k] for k in ['total','early','late','cost_late','positive_late']}
                    delayed=(diff['early']<-.01)&(diff['late']>.01)&(diff['total']>.01)
                    rising=delayed&(m1['early']>0)&(m1['late']>m1['early'])&(m1['total']>0)
                    easing=delayed&(m1['late']<0)&(m1['late']>m1['early'])&(m1['total']<0)&(diff['cost_late']<0)&(m1['cost_late']<m1['cost_early'])
                    diff.update(delayed=delayed,rising=rising,easing=easing)
                    stack.setdefault((mode,name,base),[]).append(diff)
                    if scale==100 and mode=='fixed' and (name,base) in [('full','early'),('residual_full','residual_early'),('head_full','head_early')]:
                        for category,flag in [('rising',rising),('easing',easing)]:
                            for j in np.flatnonzero(flag):
                                k=idx[j]
                                evidence.append(dict(contrast=name,seed=seed,group='validation' if valid[k] else 'other_two',
                                  pattern=category,clip=C[k],row=d['row'][k],time_s=d['time'][k],
                                  **{('actor_'+item):m1[item][j] for item in ['early','late','total','cost_early','cost_late']},
                                  **{('control_'+item):m0[item][j] for item in ['early','late','total','cost_early','cost_late']}))
        for (mode,name,base),effects in stack.items():
            for group,flag in groups.items():
                out=dict(scale=scale,group=group,mode=mode,actor=name,control=base,n=flag.sum())
                for metric in effects[0]:
                    a=np.array([v[metric][flag] for v in effects])
                    out[metric]=a.mean()
                    if metric in ['delayed','rising','easing']:
                        out[metric+'_all_seeds']=a.all(0).sum()
                        continue
                    out[metric+'_lo'],out[metric+'_hi']=interval(a.mean(0),group)
                    out[metric+'_minseed'],out[metric+'_maxseed']=a.mean(1).min(),a.mean(1).max()
                contrasts.append(out)
    write('runs.csv',runs)
    write('contrasts.csv',contrasts)
    write('delayed-wins.csv',evidence)
    avg=pd.DataFrame(runs).drop(columns='seed').groupby(['scale','group','mode','method'],sort=False).mean().reset_index()
    avg.to_csv(HERE/'summary.csv',index=False,float_format='%.9g')
    steps=pd.DataFrame(curves).drop(columns=['scale','seed']).groupby(['group','mode','method','step'],sort=False).mean().reset_index()
    steps.to_csv(HERE/'steps.csv',index=False,float_format='%.9g')
    # Illustrations chosen after evaluation. Pick median gain among starts passing all three seeds.
    passed=pd.DataFrame(evidence)
    keys=['contrast','group','pattern','clip','row']
    passed['gain']=passed.actor_total-passed.control_total
    grouped=passed.groupby(keys)['gain'].agg(['size','mean']).reset_index()
    for (method,group,category),sub in grouped[grouped['size']==3].groupby(keys[:3]):
        if (category=='rising')!=(group=='other_two'):continue
        pic=sub.sort_values('mean').iloc[len(sub)//2]
        jj=np.flatnonzero((C[idx]==pic['clip'])&(d['row'][idx]==pic.row))
        assert len(jj)==1
        j=jj[0]
        for seed in seeds:
            arr=np.load(TMP/(f'extra-{seed}.npz' if method=='residual_full' else f'traces-{seed}-100.npz'))
            for actor in [method,method.replace('full','early')]:
                seq=arr['fixed_'+actor][j]
                for t,(u,net,penalty,v,goal) in enumerate(seq):
                    traces.append(dict(group=group,pattern=category,clip=int(pic['clip']),row=int(pic.row),seed=seed,
                      actor=actor,step=t+1,pedal=u,net=net,penalty=penalty,speed=v,target=goal,discounted=seq[:t+1,1]@gamma[:t+1]))
    write('examples.csv',traces)
    show=(avg.scale==100)&avg.group.isin(['validation','other_two'])
    print(avg.loc[show,['group','mode','method','total','early','late','cost_early','cost_late','better_late','strong_throttle']].round(4).to_string(index=False))
if __name__=='__main__':main()
