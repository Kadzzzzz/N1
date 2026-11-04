"""N1: planar vertical two-link arm with two elastic joints (shoulder, elbow), point payload.

Modules, in chain order (each one uses only the ones before it):
    params    ArmParams and the reference sets A (nominal) and B (cross-check)
    model     equations of motion, kinematics, static equilibrium; global conventions
    modal     path B: linearised modal analysis and everything derived from it
    simulate  path A: non-linear time integration, FFT, point-to-point motion
    sweeps    tables with one row per (arm, pose) and named columns
    plots     figures that read those tables only
"""
