"""Idealized analytical engineering examples; no external solvers required."""
import numpy as np
from .adapters import simulator_problem

def rc_lowpass(target_hz=1000.):
    """Passive ideal RC low-pass: resistance (ohm), capacitance (farad).

    Minimize log relative cutoff error and capacitance. A resistor limit
    bounds thermal noise/source impedance in this illustrative tradeoff.
    """
    if not np.isfinite(target_hz) or target_hz<=0:
        raise ValueError("positive target frequency required")
    def sim(x):
        r,c=x
        fc=1/(2*np.pi*r*c)
        return {"error":abs(np.log(fc/target_hz)),"capacitance":c*1e9,
                "resistance_limit":r/10000-1}
    return simulator_problem("rc-lowpass",[100,1e-9],[20000,1e-6],sim,
                             ["error","capacitance"],["resistance_limit"],
                             revision=f"ideal-rc-v1:{target_hz!r}")

def cantilever(length=.5, load=100., young=69e9, density=2700.):
    """Rectangular cantilever under static end load; Euler-Bernoulli theory.

    Variables are width and height in metres. Minimize mass and deflection.
    Illustrative stress and aspect-ratio constraints, no safety certification.
    """
    if not all(np.isfinite(v) and v>0 for v in (length,load,young,density)):
        raise ValueError("positive finite material and load parameters required")
    def sim(x):
        b,h=x
        area=b*h
        inertia=b*h**3/12
        stress=load*length*h/(2*inertia)
        return {"mass":density*length*area,
                "deflection_mm":1000*load*length**3/(3*young*inertia),
                "stress_limit":stress/100e6-1,
                "slenderness":h/(length/10)-1}
    return simulator_problem("cantilever",[.005,.005],[.05,.05],sim,
                             ["mass","deflection_mm"],["stress_limit","slenderness"],
                             revision=f"beam-v1:{length!r}:{load!r}:{young!r}:{density!r}")
