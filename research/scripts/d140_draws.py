"""Design 140: the random nuisance draws of the dev and test sets from the broad DR box of the students' training (D67_NDR = friction
U(0.4, 1.0), added trunk mass U(-1.0, 3.0) kg, one-step command delay with probability 0.5), numpy default_rng(140), in order
d1, d2 (dev), t1, t2, t3, t4 (test); friction rounded to 0.01, mass to 0.1 kg. Prints NAME NUISANCE (d66_nuisance form)."""
import numpy as np

rng = np.random.default_rng(140)
for name in ("d1", "d2", "t1", "t2", "t3", "t4"):
    f, m, d = rng.uniform(0.4, 1.0), rng.uniform(-1.0, 3.0), int(rng.random() < 0.5)
    print(f"{name} friction={f:.2f},add_mass={m:.1f},delay={d}")
