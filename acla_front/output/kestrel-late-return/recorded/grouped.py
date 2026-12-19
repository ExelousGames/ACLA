"""Source-disjoint cross-validation among the 10 training recordings."""
import numpy as np
import pandas as pd
from sklearn.ensemble import ExtraTreesRegressor
from sklearn.model_selection import GroupKFold

def grouped_test(out, d, audit, good, train, clip, row, last, ret, q, parts, state, prefix, full, seed):
    src = d["source"][good]
    dmap = d["map"][good]
    telem = d["telemetry"][good]
    names, group = np.unique(src[train], return_inverse=True)
    ids = np.flatnonzero(train)
    fold_id = np.full(len(q), -1, dtype=int)
    pred = {k: np.full(len(q), np.nan) for k in ["State", "Prefix", "Full", "Blocks", "Late2x"]}
    for k,(ix,jx) in enumerate(GroupKFold(n_splits=5).split(ids, groups=group)):
        t, v = ids[ix], ids[jx]
        assert not set(telem[t]) & set(telem[v]) and not set(src[t]) & set(src[v])
        assert train[t].all() and train[v].all() and (fold_id[v] < 0).all()
        fold_id[v] = k
        for key,F,y in [("State",state,ret[:,-1]),("Prefix",prefix,ret[:,-1]),("Full",full,ret[:,-1]),("Blocks",full,parts)]:
            model = ExtraTreesRegressor(n_estimators=100, min_samples_leaf=5, max_features=.22, n_jobs=3, random_state=seed)
            p = model.fit(F[t],y[t]).predict(F[v])
            if key == "Blocks":
                pred[key][v] = p.sum(1)
                pred["Late2x"][v] = p.sum(1) + p[:,2]
            else:
                pred[key][v] = p
        print("CV", k, len(t), "train", len(v), "test", flush=True)
    assert np.array_equal(fold_id >= 0, train)
    # Saved Q has potentially seen these recordings and is descriptive only.
    pred["IQL_seen"] = q
    rewards = d["stepReward"][good]
    elapsed = audit["dt"][good,:51]
    early = rewards[:,:10].sum(1) / elapsed[:,:10].sum(1)
    late = rewards[:,-10:].sum(1) / elapsed[:,-10:].sum(1)
    details = []
    for c in np.unique(clip[train]):
        ind = np.flatnonzero(clip == c)
        ind = ind[np.argsort(row[ind])]
        i,j = np.triu_indices(len(ind),1)
        i,j = ind[i],ind[j]
        selected = (row[j] > row[i]) & (row[j] <= last[i])
        i,j = i[selected], j[selected]
        if not len(i):
            continue
        gap = ret[i,-1] - ret[j,-1]
        a,b = np.where(gap>0,i,j), np.where(gap>0,j,i)
        eligible = abs(gap)>1e-7
        reversal = eligible & (ret[a,9]<ret[b,9])
        rise = (late[a]>early[a]) & (late[a]>late[b])
        pos = (early[a]>0) & (ret[a,-1]>0) & (ret[b,-1]>0)
        neg = (late[a]<0) & (ret[a,-1]<0) & (ret[b,-1]<0)
        masks = dict(all=eligible, reversal=reversal, positive_reversal=reversal & (ret[a,-1]>0) & (ret[b,-1]>0),
                     negative_reversal=reversal & (ret[a,-1]<0) & (ret[b,-1]<0),
                     increasing_reward=reversal & rise & pos, decreasing_penalty=reversal & rise & neg,
                     increasing_reward_all=eligible & rise & pos, decreasing_penalty_all=eligible & rise & neg)
        for subset, use in masks.items():
            if not use.any():
                continue
            u,v = a[use], b[use]
            for key, fitted in pred.items():
                diff = fitted[u]-fitted[v]
                win = .5 + .5 * np.where(abs(diff)<1e-7, 0, np.sign(diff))
                missed = (ret[u,-1]-ret[v,-1])*(1-win)
                details.append(dict(method=key, subset=subset, clip=c, fold=fold_id[ind[0]],
                                    source=np.searchsorted(names,src[ind[0]]), track=dmap[ind[0]],
                                    pairs=len(u), correct=win.mean(),regret=missed.mean(),
                                    early_winner=early[u].mean(),late_winner=late[u].mean(),
                                    early_loser=early[v].mean(),late_loser=late[v].mean(),
                                    early_picked=(win*early[u]+(1-win)*early[v]).mean(),
                                    late_picked=(win*late[u]+(1-win)*late[v]).mean(),
                                    full_picked=(ret[u,-1]-missed).mean()))
    records = pd.DataFrame(details)
    metrics = ["correct","regret","early_winner","late_winner","early_loser","late_loser","early_picked","late_picked","full_picked"]
    for keys, name in [(["subset","method","source","track"], "by-source"),(["subset","method"], "summary")]:
        g = records.groupby(keys,sort=False)
        metrics_df = g[metrics].mean()
        scores = g.agg(pairs=("pairs","sum"),clips=("clip","size"),sources=("source","nunique")).join(metrics_df)
        scores.to_csv(out/("cv-"+name+".csv"),float_format="%.8f")
    print(scores[["pairs","clips","sources","correct","regret"]].round(5).to_string())
