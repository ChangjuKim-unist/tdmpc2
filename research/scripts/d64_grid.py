"""Design 64: identify a Go1 K_p fault from a two-speed log through the frozen world model, over two fault families:
one leg (FR, FL, RR, RL at K_p scale 0, 0.25, 0.5, 0.75; design 54) and uniform gain loss (every joint at 0.2, 0.35, 0.5,
0.75). Nominal + 16 + 4 = 21 candidates; scoring, estimate (train-loss argmin) and acceptance (held-out loss ratio over the
nominal candidate < 1) as in d54_grid.py. The family of the argmin is the identified fault family."""
import d54_grid
import leg_fault

ALL_KS = (0.2, 0.35, 0.5, 0.75)
d54_grid.CANDIDATES = d54_grid.CANDIDATES + [("ALL", k) for k in ALL_KS]
assert len(d54_grid.CANDIDATES) == 21 and len(leg_fault.gain_vector("ALL", 0.5)) == 12

if __name__ == "__main__":
    d54_grid.main()
