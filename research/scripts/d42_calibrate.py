"""Collect and score one five-minute nominal Go1 calibration log."""
import json
import subprocess
import sys
from pathlib import Path

import numpy as np


def collect(log_id):
    from simdist.utils import paths
    sys.path.insert(0,str(Path(paths.SIMDIST_ROOT_PATH)/"scripts"))
    sys.argv=[sys.argv[0],"--headless"]
    import simulate_batch as batch
    from hydra import compose, initialize_config_dir
    from omegaconf import OmegaConf
    seeds = [65000+log_id*4+i for i in range(4)]
    quota = [1950,1950,1950,1650]*2
    args = ["model.checkpoint=go1_paper","model.step=368920","sim.terrain=plane","sim.motor_strength=1.0",
            f"sim.seed={6500+log_id}","sim.episode_length_s=20","batch.speeds=[0.3,0.6]",f"batch.seeds={seeds}"]
    with initialize_config_dir(config_dir=paths.get_config_dir(),version_base=None):
        conf = compose(config_name="simulate_batch",overrides=args)
    sim = batch.BatchSim(OmegaConf.to_container(conf,resolve=True))
    try:
        n=sim.N
        assert n==8 and sim.env.step_dt==.02
        np.testing.assert_allclose(sim.env.scene["robot"].actuators["base_legs"].effort_limit.cpu().numpy(),23.7,rtol=1e-6)
        data=[dict(proprio=[],extero=[],actions=[],commands=[],episode=[],settling=[]) for _ in range(n)]
        ticks=np.zeros(n,int)
        while np.any(ticks<quota) and sim.total<4000:
            ids=np.flatnonzero(ticks<quota)
            p,e=sim.get_obs()
            cmd=sim.cmd_manager.get_command("base_velocity").cpu().numpy().copy()
            settling=sim.steps_since_reset < sim.reset_steps
            cmd[settling]=0.
            ep=sim.num_resets.copy()
            sim.step()
            for i in ids:
                row=data[i]
                for k,v in (("proprio",p[i]),("extero",e[i]),("actions",sim.last_action[i]),("commands",cmd[i]),
                            ("episode",ep[i]),("settling",settling[i])):
                    row[k].append(np.copy(v))
            ticks[ids]+=~settling[ids]
            if sim.total%500==0:
                print("nominal calibration",log_id,sim.total,ticks.tolist(),flush=True)
        np.testing.assert_array_equal(ticks,quota)
        for offset,name in [(0,"s03"),(4,"s06")]:
            rows=data[offset:offset+4]
            start=0
            for r in rows:
                r["episode"] = np.asarray(r["episode"])+start
                start = r["episode"][-1]+1
            packed={k:np.concatenate([r[k] for r in rows]) for k in rows[0]}
            assert (~packed["settling"]).sum()==7500 and np.all(np.diff(packed["episode"])>=0)
            np.savez_compressed(Path("/work")/(name+".npz"),**packed)
        Path("/work/collection.json").write_text(json.dumps(dict(log_id=log_id,physics_seed=6500+log_id,
              planner_seeds=seeds,active=ticks.tolist(),total_ticks=sim.total,cap=1.0,base_step=368920),indent=2))
    finally:
        sim.env.close()
        batch.simulation_app.close()


if __name__=="__main__":
    log_id=int(sys.argv[-1])
    if sys.argv[1]=="collect":
        collect(log_id)
    else:
        out=Path("/work")
        if not (out/"collection.json").is_file():
            subprocess.run([sys.executable,__file__,"collect",str(log_id)],check=True)
        assert (out/"collection.json").is_file()
        subprocess.run([sys.executable,"/experiment/d36_grid.py",str(out/"s03.npz"),str(out/"s06.npz"),
                        "--output",str(out/"estimate.json")],check=True)
