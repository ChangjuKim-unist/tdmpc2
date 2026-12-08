"""Causal replay of the submitted Go1 loss-difference switch on fixed recorded actions."""
import argparse
import json
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np
from simdist.utils import paths
from simdist.utils.model import load_model_from_ckpt


def replay(directory, predict, joint_pos, joint_vel, alpha, model, cfg):
    with np.load(directory/"observations.npz") as data:
        p,e,a,c = [data[k] for k in ("proprio","extero","actions","commands")]
        ep,active = data["episode"], ~data["settling"]
    q,v = p[:,joint_pos],p[:,joint_vel]
    torque = 25.*(.25*a-q)-.5*v
    equiv = (q + (np.clip(torque,-23.7*alpha,23.7*alpha)+.5*v)/25.)/.25
    start = np.arange(25,len(ep)-3)
    anchors = start[active[start-25] & active[start+3] & (ep[start-25] == ep[start+3])]
    assert len(anchors) > 0
    delta = np.zeros(len(ep),np.float64)
    valid = np.zeros(len(ep),bool)
    pad_error = 0.
    for offset in range(0,len(anchors),32):
        idx = anchors[offset:offset+32]
        fixed = np.pad(idx,(0,32-len(idx)), mode="edge")[:,None]
        h = fixed + np.arange(-25,1)
        target = fixed + np.arange(1,4)
        ci = fixed + np.minimum(np.arange(26),3)
        ai = fixed + np.minimum(np.arange(25),2)
        errors = []
        for act in (a,equiv):
            x=dict(proprio_obs_hist=p[h], acts_hist=act[h[:,:-1]], extero_obs=e[fixed[:,0]],
                   fut_acts=act[ai],fut_cmds=c[ci])
            scores = np.asarray(predict(x,p[target],e[target]))
            if offset == 0:
                full = dict(x, fut_acts=act[np.minimum(fixed+np.arange(25),len(a)-1)],
                            fut_cmds=c[np.minimum(fixed+np.arange(26),len(c)-1)])
                all_scores = np.asarray(predict(full,p[target],e[target]))
                pad_error = max(pad_error,float(abs(scores-all_scores).max()))
                np.testing.assert_allclose(scores,all_scores,rtol=1e-5,atol=1e-6)
            errors.append(scores[:len(idx)])
        delta[idx+3] = errors[1]-errors[0]
        valid[idx+3]=True
    ticks=np.arange(49,len(ep))
    complete_ticks=ticks[(np.convolve(valid.astype(int),np.ones(50,int),mode="valid")==50) & (ep[ticks]==ep[ticks-49])]
    rolling=np.convolve(delta,np.ones(50),mode="valid")[complete_ticks-49]
    chosen=complete_ticks[rolling<0]
    # Cross-check the deployment implementation tick by tick on one uninterrupted bout.
    from types import SimpleNamespace
    from d42_switch import LossSwitch
    splits = np.flatnonzero((np.diff(ep)!=0) | (np.diff(active)!=0)) + 1
    bouts = [idx for idx in np.split(np.arange(len(ep)), splits) if len(idx)>=135 and active[idx[0]]]
    checks = 0
    if bouts:
        seg = bouts[0][:135]
        runtime = LossSwitch(model,cfg,1,alpha)
        chosen_set = set(chosen)
        for t in seg:
            ctrl = SimpleNamespace(proprio_hist=p[t:t+1,None],extero=e[t:t+1],
                                   fut_cmds=c[t:t+1,None],acts_hist=a[max(0,t-1):max(0,t-1)+1,None])
            decision = bool(runtime.choose(ctrl,np.ones(1,bool))[0])
            if decision != (t in chosen_set):
                raise ValueError(f"offline and streaming decisions disagree at {t}")
            checks += 1
    return dict(stream_checks=checks,ticks=len(ep),active_ticks=int(active.sum()),complete_windows=len(anchors),
                eligible_ticks=len(complete_ticks),selected_ticks=len(chosen),
                eligible_fraction=len(complete_ticks)/active.sum(),selected_active_fraction=len(chosen)/active.sum(),
                selected_eligible_fraction=len(chosen)/len(complete_ticks) if len(complete_ticks) else None,
                horizon_padding_max_error=pad_error)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("log_id",type=int)
    args=parser.parse_args()
    m,cfg,_=load_model_from_ckpt(str(Path(paths.get_model_checkpoints_dir())/"go1_paper"),368920)
    slices={}
    offset=0
    for field in cfg["system"]["proprio_obs"]["types"]:
        slices[field["name"]]=slice(offset,offset+field["dim"])
        offset+=field["dim"]
    @jax.jit
    def predict(x,p,e):
        ys=m.scaler.scale(dict(proprio_obs=p,extero_obs=e))
        z=m.encode_latent(ys["proprio_obs"].reshape(-1,p.shape[-1]),ys["extero_obs"].reshape(-1,e.shape[-1]),deterministic=True)
        pred=m(x,deterministic=True)["latents"][:,:3]
        return jnp.mean((pred-z.reshape(pred.shape))**2,axis=-1) @ jnp.array([1.,.5,.25])
    dirs=[Path("/fault/s03"),Path("/fault/s06")] if args.log_id else [Path("/slow"),Path("/fast")]
    results={name:replay(d,predict,slices["joint_pos"],slices["joint_vel"],.3,m,cfg) for name,d in zip(["0.3","0.6"],dirs)}
    Path("/work/guard.json").write_text(json.dumps(dict(log_id=args.log_id,estimated_cap=.3,results=results),indent=2,allow_nan=False))


if __name__=="__main__":
    main()
