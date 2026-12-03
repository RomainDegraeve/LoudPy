"""
Drives: how a study excites the model.

    lp.Force(1.0)                               harmonic force on the coil [N] (complex: amplitude, phase)
    lp.Force(signal, fs=48_000)                 force time signal [N] for a transient study
    lp.Voltage(2.83, Re=8, Le=4e-3, Bl=7)       voltage on the voice coil, with its circuit
    {"top": lp.Force(1), "bottom": lp.Force(-1)}   one drive per driver (3D scenes)

The studies check the drive they get (FrequencyResponse: harmonic Force or Voltage; Transient: a
Force signal; a Scene: Force or {driver name: Force}).
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

import numpy as np

from loudpy.errors import ModelError

if TYPE_CHECKING:
    from loudpy.model.motors import CoilModel


@dataclass(frozen=True)
class Force:
    """Force on the coil: a complex amplitude [N] (harmonic), or a time signal sampled at fs [Hz] (transient)."""
    amplitude: complex | np.ndarray = 1.0       # [N], or a time signal (with fs)
    fs: float | None = None                     # sampling rate of the signal [Hz]

    def __post_init__(self):
        from loudpy.checks import check
        check(self.fs, "sampling_rate", "Force.fs")
        if self.is_signal and self.fs is None:
            raise ModelError("a Force signal needs its sampling rate: lp.Force(signal, fs=…)")

    @property
    def is_signal(self) -> bool:
        """True when the amplitude is a time signal (an array), for lp.Transient."""
        return np.ndim(self.amplitude) > 0


@dataclass(frozen=True)
class Voltage:
    """Voltage drive of an electro-mechanical coil — an amplifier straight on the coil (a circuit of a source and a
    coil): amplitude [V] and the coil's motor, here and only here: motor= a coil model (loudpy.circuit.Semi, LR2,
    Leach, Wright), or its Semi values Re [Ω], Bl [T·m] (both), Le [H] and the semi-inductance exponent n. Without a
    motor it serves only Results.redrive (the motors the results were computed with); a study refuses it.

        lp.Voltage(2.83, motor=lp.circuit.LR2(Re=6.1, Bl=7.0, Le=2e-4, L2=3e-4, R2=4.0))
        lp.Voltage(2.83, Re=6.1, Bl=7.0, Le=4e-4)                 # a Semi coil"""
    amplitude: complex                          # [V]
    Re: float | None = None                     # coil resistance [Ω]
    Bl: float | None = None                     # force factor [T·m]
    Le: float = 0.0                             # coil inductance [H]
    n: float = 1.0                              # inductance exponent: Ze = Re + (jω)^n Le
    motor: Any = None                           # a coil model (loudpy.model.motors): instead of Re, Bl, Le, n

    def __post_init__(self):
        from loudpy.checks import check
        from loudpy.model.motors import COIL_MODELS
        if (self.Re is None) != (self.Bl is None):
            raise ModelError("Voltage: give Re and Bl together (a Semi coil), or motor= (any coil model)")
        if self.motor is not None and self.Re is not None:
            raise ModelError("Voltage: the coil's motor once — motor= or Re, Bl (Le, n), not both")
        if self.motor is not None and not isinstance(self.motor, COIL_MODELS):
            raise ModelError(f"Voltage.motor: one of {[t.__name__ for t in COIL_MODELS]} (lp.circuit), got "
                             f"{self.motor!r}")
        check(self.Re, "resistance", "Voltage.Re")
        check(self.Bl, "force_factor", "Voltage.Bl")
        check(self.Le, "inductance", "Voltage.Le")
        check(self.n, "inductance_exponent", "Voltage.n")

    @property
    def model(self) -> CoilModel | None:
        """The coil's motor: motor=, or the Semi coil of Re, Bl, Le, n; None when none is given."""
        if self.motor is not None:
            return self.motor
        if self.Re is None or self.Bl is None:                       # (both or neither: __post_init__)
            return None
        from loudpy.model.motors import Semi
        return Semi(Re=float(self.Re), Bl=float(self.Bl), Le=float(self.Le or 0.0),
                    n=1.0 if self.n is None else float(self.n))

    def impedance(self, omega: float) -> complex:
        """Blocked electrical impedance Ze(ω) of its coil."""
        if self.model is None:
            raise ModelError("Voltage: no motor given (motor=, or Re and Bl)")
        return complex(self.model.impedance(1j * omega))


Drive = Force | Voltage
