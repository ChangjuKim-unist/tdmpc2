"""Design 67: d41_collect (DAgger labels at the identified cap range, teacher = the design-67 PPO expert) with nuisance
domain randomization from D67_NDR in the labelling simulator (d67_ndr: friction, trunk mass and command delay per robot,
redrawn at every reset)."""
import d67_ndr

if __name__ == "__main__":
    batch, ndr = d67_ndr.preload()
    assert ndr, "D67_NDR must be set"
    import d41_collect
    d41_collect.main()
