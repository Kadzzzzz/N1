"""N1: planar vertical two-link arm with two elastic joints (shoulder, elbow), point payload.

Main chain, path B (each module uses only the ones before it):
    params    ArmParams and the reference sets A (nominal) and B (cross-check)
    model     equations of motion, kinematics, static equilibrium; global conventions
    modal     linearised modal analysis and everything derived from it
    sweeps    tables with one row per (arm, pose) and named columns
    plots     figures that read those tables only
Beside the chain, path A (uses params, model, modal; used by no other module):
    simulate  non-linear time integration, FFT, point-to-point motion: the other way of
              solving the same problem, to verify path B and to compute motions
"""
