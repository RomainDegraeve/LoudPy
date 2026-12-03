"""
Eigenvalue solvers on assembled matrices (no physics, no files).

  GEP  (K − λM) φ = 0, λ = ω²            solve_gep         (undamped / hysteretic: complex K)
  QEP  (s²M + sC + K) φ = 0              solve_qep, solve_qep_at (shift-invert on the
                                         linearisation, LU of Q(σ) = K + σC + σ²M)
  several shifts over a band             multishift (fixed shifts), covering (gap-free:
                                         shifts placed until the band is covered)
  merging the shifts                     mac_deduplicate, weighted_mac
  physical selection, the only filter    filter_modes (half-plane, damping, band)
  every eigenpair (exact modal sum)      with_partners (each mode and its partner, any damping)
  normalisation                          normalise_modes, normalise_symmetric
  ARPACK                                 arpack_eigs (start vector from a seed: reproducible)
"""
from __future__ import annotations

import logging
import warnings

import numpy as np
import scipy.sparse as sp
from scipy.sparse.linalg import ArpackNoConvergence, LinearOperator, eigs

from loudpy.errors import ConvergenceWarning, LoudpyWarning, SolverError
from loudpy.solvers.linear import QEPShiftInvert, factorize

log = logging.getLogger("loudpy.solvers")


def has_imaginary_part(A: sp.spmatrix) -> bool:
    """True when A carries a non-trivial imaginary part (e.g. hysteretic K)."""
    return bool(np.issubdtype(A.dtype, np.complexfloating) and np.any(np.imag(A.data) != 0))

def to_csc_complex(*matrices):
    """Cast every matrix to complex CSC in one call."""
    return [A.tocsc().astype(complex) for A in matrices]

def shift_invert_operator(A_shifted: sp.spmatrix, B_matvec, size: int) -> LinearOperator:
    """
    Returns the ARPACK operator  (A − σB)⁻¹ B  as a LinearOperator.
    `B_matvec` is a callable x → B @ x.
    """
    lu = factorize(A_shifted)
    return LinearOperator(
        (size, size),
        matvec=lambda x: lu.solve(B_matvec(x)),
        dtype=complex,
    )

def start_vector(n: int, seed: int = 0, complex_: bool = True) -> np.ndarray:
    """Fixed ARPACK start vector (pseudo-random from `seed`): the same run gives the same modes."""
    rng = np.random.default_rng(seed)
    v = rng.standard_normal(n)
    return v + 1j * rng.standard_normal(n) if complex_ else v


def modes_up_to(K, M, lam_max: float, n_start: int, shift: float, opinv=None, n_cap: int | None = None,
                tol: float = 0.0):
    """
    Every eigenpair K x = λ M x (real symmetric) with λ ≤ lam_max: shift-invert just below the spectrum (−shift),
    the count grown (× 1.5) from n_start until the largest λ found passes lam_max — or the count reaches n_cap or
    the size of the problem. Returns (λ sorted, vectors, complete): complete is False when the count stopped at
    n_cap before lam_max (the band holds more modes than were looked for: say so).
    """
    from scipy.sparse.linalg import eigsh
    size = K.shape[0] - 2
    cap = size if n_cap is None else min(size, int(n_cap))
    n = int(n_start)
    while True:
        n = max(1, min(n, cap))
        lam, vec = eigsh(K, k=n, M=M, sigma=-shift, which="LM", OPinv=opinv, tol=tol,
                         v0=start_vector(K.shape[0], complex_=False))     # reproducible
        o = np.argsort(lam)
        lam, vec = lam[o], vec[:, o]
        from loudpy import progress
        progress.step("modes found", int(np.count_nonzero(lam <= lam_max)), 0)   # (how many there are: unknown)
        if lam[-1] >= lam_max or n >= cap:
            break
        n = int(n * 1.5)
    complete = bool(lam[-1] >= lam_max or n >= size)
    keep = lam <= lam_max
    return lam[keep], vec[:, keep], complete


def arpack_eigs(op: LinearOperator, k: int, maxiter: int = 30_000,
                seed: int | None = 0, partial: bool = False) -> tuple:
    """
    Run eigs with sensible defaults; returns (mu, vecs).

    seed: the start vector comes from it, so two identical runs give identical modes
    (default 0). seed=None: ARPACK's own random start (runs differ at solver precision,
    and one can fail to converge where another did not).
    partial: past maxiter restarts, the eigenpairs that converged (fewer than k, maybe none) instead of a second
    run with a larger Krylov space and ArpackNoConvergence.
    """
    v0 = None if seed is None else start_vector(op.shape[0], seed)
    # Krylov space 2.5k (ARPACK's cost per restart grows as ncv²: 2.4× faster than 4k on the
    # HPNEW multishift, same eigenpairs); the former 4k is the fallback if it does not converge
    from loudpy.solvers.linear import ENABLED
    try:
        ncv = min(max(int((2.5 if ENABLED else 4) * k), 40), op.shape[0] - 1)
        return eigs(op, k=k, which="LM", ncv=ncv, maxiter=maxiter, tol=1e-7, v0=v0)
    except ArpackNoConvergence as e:
        if partial:
            return e.eigenvalues, e.eigenvectors
        ncv = min(max(4 * k, 40), op.shape[0] - 1)
        return eigs(op, k=k, which="LM", ncv=ncv, maxiter=maxiter, tol=1e-7, v0=v0)

ZETA_REAL = 0.999999   # ζ at or above this: a real (overdamped, non-oscillating) eigenvalue

def real_modes(s_vals):
    """
    (s, real): the eigenvalues with ζ ≥ ZETA_REAL put exactly on the real axis,
    and the mask of those real ones. A real mode is its own conjugate partner:
    it enters the modal sum once, (jω/s) p a / (jω − s), with no partner term.
    """
    s = np.asarray(s_vals, dtype=complex)
    zeta = -s.real / np.where(np.abs(s) > 0, np.abs(s), 1.0)
    real = zeta >= ZETA_REAL
    return np.where(real, s.real + 0j, s), real

def weighted_mac(a: np.ndarray, b: np.ndarray, w: np.ndarray) -> float:
    """
    MAC of two mode shapes with fixed weights w ≥ 0 (the same for every mode):
    |aᴴWb|² / (aᴴWa · bᴴWb), W = diag(w).

    With w = |diag(M)| each part of a coupled vector counts by its share of
    the mass-weighted norm: mixed units (m for u, Pa·s for ψ) need no
    rescaling, and a part that is only round-off for a mode (the displacement
    of a pure air mode) does not count. Scaling each part to unit norm per
    mode instead would give that round-off half of the MAC, and two copies of
    the same mode found by two shifts would not be recognised.
    """
    wb = w * b
    den = (a.conj() @ (w * a)).real * (b.conj() @ wb).real
    return abs(a.conj() @ wb) ** 2 / max(den, 1e-300)

def mac_deduplicate(s_vals: np.ndarray, phi: np.ndarray,
                    freq_tol_rad: float = 1.0,
                    mac_tol: float = 0.99) -> tuple:
    """
    Remove numerical duplicates (from ARPACK, or modes found by several
    shifts) using the MAC, while preserving genuine degeneracies
    (modes close in frequency but with different shapes → low MAC).

    No physical filtering here: the half-plane / damping / frequency-band
    selection is done once, in filter_modes.

    Parameters
    ----------
    s_vals : complex array, shape (n_modes,)
        Complex eigenvalues s = -ζω ± jω√(1-ζ²).
    phi : complex array, shape (n_dof, n_modes)
        Associated mode shapes (as columns).
    freq_tol_rad : float
        Tolerance in rad/s for considering two modes "close".
    mac_tol : float
        MAC threshold above which two close modes are considered identical.
    """
    cmp = phi
    keep: list = []
    for i, si in enumerate(s_vals):
        is_dup = False
        for j in keep:
            if abs(si - s_vals[j]) < freq_tol_rad:
                ni = np.linalg.norm(cmp[:, i])
                nj = np.linalg.norm(cmp[:, j])
                if ni > 0 and nj > 0:
                    mac = abs(cmp[:, i].conj() @ cmp[:, j])**2 / (ni * nj)**2
                    if mac > mac_tol:
                        is_dup = True
                        break
        if not is_dup:
            keep.append(i)

    idx = np.array(keep, dtype=int)
    log.debug(f"  Dedup | {len(s_vals)} candidates → {len(idx)} after MAC dedup")
    return s_vals[idx], phi[:, idx]

SHIFT_ITERATIONS = 30   # ARPACK restarts of one shift of multishift: a shift that converges needs a few (3–10). One
#                         whose wanted set reaches a pile of overdamped eigenvalues never converges: Rayleigh damping
#                         βK on a soft part sends its high modes to s → −1/β (a user's tweeter, its rubber surround at
#                         β = 2.2e-5: a pile at 7.3 kHz, every shift below 4 kHz stalled for hours). Past this bound the
#                         shift keeps the eigenpairs that converged — the nearest ones, exact (multishift)


def requested(n_modes: int, size: int, quadratic: bool) -> int:
    """The eigenvalues ARPACK is asked for n_modes modes: n_modes of a GEP, 2·n_modes of a QEP's linearised problem
    (each mode and its partner), at most its size − 2."""
    return min(2 * n_modes, 2 * size - 2) if quadratic else min(n_modes, size - 2)


def solve_gep(K, M, n_modes, f_target, hysteretic, maxiter: int = 30_000, partial: bool = False):
    """Generalized eigenproblem K φ = ω² M φ: n_modes modes nearest f_target by shift-invert (complex K:
    hysteretic damping, complex eigenvalues); ArpackNoConvergence past maxiter restarts (partial: the modes that
    converged)."""
    omega_t = 2.0 * np.pi * f_target
     # Shift at the target eigenvalue λ = ω_t² on the positive real axis.
    # Real K    → eigenvalues λ_k = ω_k² (real, positive)
    # Complex K → eigenvalues λ_k = ω_k²(1 + jη_k), close to the positive real
    #             axis, so the same shift finds the modes nearest to f_target.
    #             K − σM stays non-singular because the λ_k are off the real axis.
    sigma = complex(omega_t**2) if hysteretic else float(omega_t**2)
    log.debug(f"  GEP | {'complex' if hysteretic else 'real'} K | σ = {sigma:.4e}")

    op    = shift_invert_operator(K - sigma * M, lambda x: M @ x, K.shape[0])
    mu, eigvecs = arpack_eigs(op, requested(n_modes, K.shape[0], quadratic=False), maxiter=maxiter, partial=partial)

    eigenvalues = sigma + 1.0 / mu          # undo shift: λ = σ + 1/μ
    s_vals      = 1j * np.sqrt(eigenvalues + 0j)   # upper-half-plane root

    return s_vals, eigvecs

def solve_qep(K, M, C, n_modes, f_target, half=1, maxiter: int = 30_000, partial: bool = False):
    """Quadratic eigenproblem (K + sC + s²M) φ = 0 (viscous damping): n_modes eigenvalues s nearest
    i·2πf_target (half = −1: nearest −i·2πf_target, the lower half-plane), by shift-invert on the linearised
    problem; ArpackNoConvergence past maxiter restarts (partial: the eigenvalues that converged)."""
    n     = K.shape[0]
    sigma = half * 1j * 2.0 * np.pi * f_target
    log.debug(f"  QEP | σ = {sigma:.4e}")

    # (A − σB)⁻¹B from an LU of Q(σ) = K + σC + σ²M (n×n) — see fast_linalg.QEPShiftInvert
    S     = QEPShiftInvert(K, M, C, sigma)
    op    = LinearOperator((2 * n, 2 * n), matvec=S, dtype=complex)
    mu, eigvecs = arpack_eigs(op, requested(n_modes, n, quadratic=True), maxiter=maxiter, partial=partial)

    s_vals = sigma + 1.0 / mu
    phi    = eigvecs[:n, :]                # displacement block only
    return s_vals, phi

def filter_modes(s_vals, phi, f_min, f_max, filter_halfplane,
                 rtol=1e-8, zeta_max=ZETA_REAL, keep_real=False):
    """
    Compute modal quantities, filter the eigenvalues and sort them by frequency.

    filter_halfplane=True keeps only underdamped modes (they oscillate and decay):
      - one eigenvalue per conjugate pair, the one with Im(s) > 0
      - real or near-real eigenvalues (overdamped, rigid-body, or spurious
        ζ = 1 modes) are discarded, with a warning if any lie in [f_min, f_max]
      - growing eigenvalues (Re(s) > 0, unphysical) are discarded with a warning — above the real axis or on it;
        below it Re(s) > 0 is the partner of a mode damped by a loss factor and viscous damping together (a complex
        K with C), left with the lower half-plane, no warning

    In modal superposition, every kept mode must then get its conjugate term:
        phi phi^T / (jw - s)  +  conj(phi) conj(phi)^T / (jw - conj(s))

    keep_real=True (coupled DtN modes): the real eigenvalues with Re(s) < 0
    are kept too, put exactly on the real axis (Im(s) = 0). They are
    overdamped modes, not spurious ones, and the modal sum of the pressure
    needs them; each one enters the sum ONCE (it is its own partner).

    rtol     : relative tolerance deciding that an imaginary or real part is
               only numerical noise (scaled by the largest |s|).
    zeta_max : eigenvalues with ζ >= zeta_max are treated as real.
    """
    frequencies, zeta = frequency_and_zeta(s_vals)
    loss_factors = 2.0 * zeta

    mask = np.logical_and(frequencies >= f_min, frequencies <= f_max)

    if filter_halfplane and s_vals.size > 0:
        noise = rtol * np.max(np.abs(s_vals))

        near_real   = np.logical_or(np.abs(np.imag(s_vals)) <= noise,
                                    zeta >= zeta_max)       # no oscillation
        oscillating = np.logical_and(np.imag(s_vals) > noise,
                                     np.logical_not(near_real))  # upper member of a pair
        lower_half  = np.imag(s_vals) < -noise
        growing     = (np.real(s_vals) > noise) & ~lower_half    # unphysical (below: a partner, see above)
        real_kept   = np.zeros(s_vals.size, bool)
        if keep_real:
            real_kept = near_real & np.logical_not(growing) & (np.real(s_vals) < 0)
            s_vals = np.where(real_kept, np.real(s_vals) + 0j, s_vals)
            zeta = np.where(real_kept, 1.0, zeta)
            loss_factors = 2.0 * zeta
            n_kept = int(np.sum(np.logical_and(mask, real_kept)))
            if n_kept:
                log.info(f"  Filter | {n_kept} real (overdamped) mode(s) kept, "
                      f"counted once in the modal sum")

        n_real = int(np.sum(mask & near_real & np.logical_not(real_kept)))
        if n_real > 0:
            warnings.warn(
                f"{n_real} real or near-real (overdamped / spurious ζ≈1) "
                f"eigenvalue(s) between {f_min} and {f_max} Hz ignored "
                f"in the modal basis.",
                LoudpyWarning, stacklevel=2,
            )

        n_growing = int(np.sum(np.logical_and(mask, growing)))
        if n_growing > 0:
            warnings.warn(
                f"{n_growing} eigenvalue(s) with Re(s) > 0 (growing in time) "
                f"between {f_min} and {f_max} Hz ignored. "
                f"Check the signs of M, C and K.",
                LoudpyWarning, stacklevel=2,
            )

        log.info(f"  Filter | {s_vals.size} eigenvalues: "
              f"{int(np.sum(lower_half))} lower half-plane, "
              f"{int(np.sum(near_real))} near-real "
              f"({n_real} dropped in band), "
              f"{int(np.sum(growing))} growing, "
              f"{int(np.sum(np.logical_not(mask)))} outside "
              f"{f_min}–{f_max} Hz")
        keep = np.logical_and(oscillating | real_kept, np.logical_not(growing))
        mask = np.logical_and(mask, keep)

    s_vals, phi  = s_vals[mask], phi[:, mask]
    frequencies  = frequencies[mask]
    zeta         = zeta[mask]
    loss_factors = loss_factors[mask]

    idx = np.argsort(frequencies)
    return (frequencies[idx], zeta[idx], loss_factors[idx],
            s_vals[idx], phi[:, idx])

def frequency_and_zeta(s_vals):
    """Each eigenvalue's frequency |s|/2π [Hz] and damping ratio ζ = −Re(s)/|s|."""
    omega = np.abs(np.asarray(s_vals))
    return omega / (2.0 * np.pi), -np.real(s_vals) / np.where(omega > 0, omega, 1.0)


def with_partners(s_vals, phi, f_min, f_max, M, C, hysteretic, viscous, lower=None, real_tol=1e-6,
                  pair_tol=0.05):
    """
    Every eigenpair of the band for the exact modal sum of (s²M + sC + K)φ = 0 (M, C real symmetric, K complex
    symmetric; C None: none):

        (s²M + sC + K)⁻¹ = Σ_k φ_k φ_kᵀ / (s − s_k),   φ_kᵀ(2s_kM + C)φ_k = 1 (NORM_STATE)

    over each mode (Im s > 0), its partner (Im s < 0) and each real s once. The partner of a mode: with viscous
    damping and a real K its conjugate (s̄, φ̄); without C (a loss factor, or no damping) (−s, ±jφ); with both a
    complex K and C neither — the eigenpairs `lower` (s, φ) solved near −jω (solve_qep(half=−1)), each paired with
    the mode it mirrors (Im s opposite within pair_tol·|s|, the highest MAC).

    s_vals, phi: the eigenpairs found near +jω (mac_deduplicate'd; those below the real axis are left: their partners
    are given or solved). A mode is kept when its frequency |s|/2π is in [f_min, f_max], its partner with it; a real
    s (|Im s| ≤ real_tol·|s|), or a solved partner left unpaired, by its own frequency.

    Returns (s, phi, half, partner_row): half +1 (a mode), −1 (a partner), 0 (a real s); partner_row the row of its
    partner (−1: none); rows by frequency, each partner right after its mode.
    """
    s_vals, phi = np.asarray(s_vals, complex), np.asarray(phi, complex)
    Cs = C if C is not None else sp.csr_matrix(M.shape)
    mag = np.abs(s_vals)
    real = np.abs(s_vals.imag) <= real_tol * mag
    mode = (s_vals.imag > 0) & ~real

    def band(s):
        f = np.abs(s) / (2.0 * np.pi)
        return (f >= f_min) & (f <= f_max)

    keep_m = np.flatnonzero(mode & band(s_vals))
    keep_r = np.flatnonzero(real & band(s_vals))
    s_m = s_vals[keep_m]
    p_m = normalise_symmetric(phi[:, keep_m], s_m, M, Cs)
    groups = []                                               # [(frequency, [(s, φ, half, partner offset)])]
    if hysteretic and viscous:
        if lower is None:
            raise SolverError("with_partners: a complex K with C needs its partners solved (lower=…)")
        s_l, p_l = np.asarray(lower[0], complex), np.asarray(lower[1], complex)
        below = np.flatnonzero(s_l.imag < -real_tol * np.abs(s_l))
        s_l, p_l = s_l[below], p_l[:, below]
        w = np.ones(phi.shape[0])
        pairs = sorted(((weighted_mac(p_m[:, i], p_l[:, j], w), i, j) for i in range(len(s_m))
                        for j in range(len(s_l)) if abs(s_m[i].imag + s_l[j].imag) <= pair_tol * abs(s_m[i])),
                       reverse=True)
        of_mode, used = {}, set()
        for _mac, i, j in pairs:
            if i not in of_mode and j not in used:
                of_mode[i] = j
                used.add(j)
        loose = [j for j in range(len(s_l)) if j not in used and band(s_l[j:j + 1])[0]]
        take = sorted(of_mode.values()) + loose
        p_take = normalise_symmetric(p_l[:, take], s_l[take], M, Cs) if take else np.zeros((phi.shape[0], 0))
        col = {j: c for c, j in enumerate(take)}
        for i in range(len(s_m)):
            rows = [(s_m[i], p_m[:, i], 1)]
            if i in of_mode:
                j = of_mode[i]
                rows.append((s_l[j], p_take[:, col[j]], -1))
            groups.append((abs(s_m[i]), rows))
        for j in loose:
            groups.append((abs(s_l[j]), [(s_l[j], p_take[:, col[j]], -1)]))
        missing = len(s_m) - len(of_mode)
        if missing:
            warnings.warn(f"{missing} mode(s) of the band without their partner found (its term is missing from the "
                          f"modal sum): more modes per shift (n_per_shift) or more shifts may find them",
                          LoudpyWarning, stacklevel=2)
    else:
        for i in range(len(s_m)):
            partner = ((np.conj(s_m[i]), np.conj(p_m[:, i])) if viscous      # (s̄, φ̄): φ̄ᵀ(2s̄M + C)φ̄ = 1
                       else (-s_m[i], 1j * p_m[:, i]))                       # (−s, jφ): (jφ)ᵀ(−2sM)(jφ) = 1
            groups.append((abs(s_m[i]), [(s_m[i], p_m[:, i], 1), (*partner, -1)]))
    if len(keep_r):
        s_r = s_vals[keep_r].real + 0j
        p_r = normalise_symmetric(phi[:, keep_r], s_r, M, Cs)
        groups += [(abs(s_r[i]), [(s_r[i], p_r[:, i], 0)]) for i in range(len(s_r))]
    growing = sum(1 for _f, rows in groups if rows[0][2] == 1 and rows[0][0].real > real_tol * abs(rows[0][0]))
    if growing:
        warnings.warn(f"{growing} mode(s) with Re(s) > 0 (growing in time) between {f_min} and {f_max} Hz, kept in the "
                      f"modal sum. Check the signs of M, C and K.", LoudpyWarning, stacklevel=2)
    groups.sort(key=lambda g: g[0])
    rows = [r for _f, rs in groups for r in rs]
    n = len(rows)
    s_out = np.array([r[0] for r in rows], complex)
    phi_out = np.column_stack([r[1] for r in rows]) if n else np.zeros((phi.shape[0], 0), complex)
    half = np.array([r[2] for r in rows], int)
    partner = np.full(n, -1, int)
    k = 0
    for _f, rs in groups:
        if len(rs) == 2:
            partner[k], partner[k + 1] = k + 1, k
        k += len(rs)
    log.info(f"  Partners | {int(np.sum(half == 1))} modes, {int(np.sum(half == -1))} partners, "
             f"{int(np.sum(half == 0))} real, {f_min}–{f_max} Hz")
    return s_out, phi_out, half, partner


def default_shifts(f_min: float, f_max: float, n_shifts: int | None = None) -> list[float]:
    """Log-spaced shifts across [f_min, f_max]: n_shifts of them (None: ~1 per octave, at least 2)."""
    if n_shifts is None:
        n_shifts = max(2, int(np.ceil(np.log2(f_max / max(f_min, 1.0)))))
    if int(n_shifts) == 1:
        return [float(np.sqrt(max(f_min, 20.0) * f_max))]
    return np.geomspace(max(f_min, 20.0), f_max, int(n_shifts)).tolist()

def _one_shift(K: sp.spmatrix, M: sp.spmatrix, C: sp.spmatrix | None, n_modes: int, f_target: float,
               hysteretic: bool, half: int) -> tuple[np.ndarray, np.ndarray, int, tuple[float, float]]:
    """One shift of multishift, bounded (SHIFT_ITERATIONS restarts): (s, phi, asked, reach) — the eigenpairs that
    converged (all `asked`, or fewer when the run stalled: the nearest, exact) and the band (f_lo, f_hi) [Hz] they
    cover (every eigenvalue nearer the shift than the farthest found is found); SolverError (why) when none converged
    or the shift fails (a singular one)."""
    quadratic = C is not None
    try:
        if quadratic:
            s_v, phi_v = solve_qep(K, M, C, n_modes, f_target, half, maxiter=SHIFT_ITERATIONS, partial=True)
        else:
            s_v, phi_v = solve_gep(K, M, n_modes, f_target, hysteretic, maxiter=SHIFT_ITERATIONS, partial=True)
    except Exception as e:                           # (a singular shift, any failure: said and skipped by multishift)
        raise SolverError(f"{type(e).__name__}: {e}") from e
    if not len(s_v):
        raise SolverError(f"no eigenvalue converged in {SHIFT_ITERATIONS} ARPACK restarts")
    w_t = 2.0 * np.pi * f_target
    if quadratic:                                    # (the shift-invert's distance: |s − σ| in the s-plane …)
        r = float(np.max(np.abs(s_v - half * 1j * w_t)))
        lo, hi = max(w_t - r, 0.0), w_t + r
    else:                                            # (… |λ − σ| in λ = ω² for a GEP)
        r = float(np.max(np.abs(-np.asarray(s_v) ** 2 - w_t ** 2)))
        lo, hi = np.sqrt(max(w_t ** 2 - r, 0.0)), np.sqrt(w_t ** 2 + r)
    return s_v, phi_v, requested(n_modes, K.shape[0], quadratic), (lo / (2.0 * np.pi), hi / (2.0 * np.pi))


def gaps(reaches: list[tuple[float, float]], band: tuple[float, float]) -> list[tuple[float, float]]:
    """The parts (f_lo, f_hi) [Hz] of band no reach covers."""
    out, at = [], band[0]
    for lo, hi in sorted(reaches):
        if lo > at and at < band[1]:
            out.append((at, min(lo, band[1])))
        at = max(at, hi)
    if at < band[1]:
        out.append((at, band[1]))
    return out


def multishift(K, M, C, f_targets, n_modes_per_shift,
               hysteretic, half=1, band: tuple[float, float] | None = None) -> tuple:
    """
    Run the QEP (C given) or GEP (C None) solver at every shift and
    return the concatenated RAW eigenpairs (s_vals, phi) — no dedup,
    no filtering — and what went wrong (["20 Hz: 12 of 40 eigenvalues, to 7295 Hz", "300 Hz: skipped",
    "7295–8920 Hz: no shift reached"]). half = −1: the QEP's shifts at −j2πf (its lower half-plane).

    A shift's ARPACK run stops after SHIFT_ITERATIONS restarts and keeps the eigenpairs that converged (a wanted set
    reaching a pile of overdamped eigenvalues never converges whole); one where none did, or that fails otherwise (a
    singular shift), is skipped. Each shift reaches as far as its farthest eigenvalue (every nearer one is found): a
    shift whose stretch of the band (from the shift below it to the one above) the shifts before reached is not
    solved again; band (f_min, f_max): the parts of it no shift reached are said. Each problem is a
    ConvergenceWarning: modes may be missing there.
    """
    if half != 1 and C is None:
        raise SolverError("multishift(half=-1): the lower half-plane of a QEP (C given); a GEP's is its upper "
                          "one's (−s)")
    log.info("\n  Multi-shift | %d shifts: %s Hz", len(f_targets), [f"{f:.0f}" for f in f_targets])

    s_all: list[np.ndarray] = []
    phi_all: list[np.ndarray] = []
    reaches: list[tuple[float, float]] = []
    problems: list[str] = []
    stalled: list[str] = []
    reached: list[str] = []
    from loudpy import progress
    where = " (lower half-plane)" if half != 1 else ""
    ordered = sorted(float(f) for f in f_targets)
    for k_t, ft in enumerate(f_targets):
        progress.step("modes: shifts done", k_t, len(f_targets))      # done so far (a shift can take long)
        i = ordered.index(float(ft))
        stretch = (ordered[i - 1] if i else (band[0] if band else ft),
                   ordered[i + 1] if i + 1 < len(ordered) else (band[1] if band else ft))
        if reaches and not gaps(reaches, stretch):
            reached.append(f"{ft:g}")
            continue
        try:
            s_v, phi_v, asked, reach = _one_shift(K, M, C, n_modes_per_shift, ft, hysteretic, half)
        except SolverError as e:
            problems.append(f"{ft:g} Hz{where}: skipped")
            warnings.warn(f"modes: shift {ft:g} Hz{where} → {e}; skipped: the modes near it may be missing (move or "
                          f"remove that shift: f_targets=)", ConvergenceWarning, stacklevel=2)
            continue
        s_all.append(s_v)
        phi_all.append(phi_v)
        reaches.append(reach)
        log.debug("    shift %7.1f Hz → %d raw eigenvalues, %.0f–%.0f Hz", ft, len(s_v), *reach)
        if len(s_v) < asked:
            problems.append(f"{ft:g} Hz{where}: {len(s_v)} of {asked} eigenvalues, to {reach[1]:.0f} Hz")
            stalled.append(f"{ft:g} Hz: {len(s_v)} of {asked}, to {reach[1]:.0f} Hz")
    if reached:
        log.info("  Multi-shift | not solved, their stretch reached by the shifts before: %s Hz", ", ".join(reached))
    if stalled:
        warnings.warn(f"modes{where}: {len(stalled)} shift(s) stopped after {SHIFT_ITERATIONS} ARPACK restarts with "
                      f"fewer eigenvalues than asked, the nearest ones, kept ({'; '.join(stalled)}); the others do "
                      f"not converge — an accumulation of overdamped eigenvalues, typically (Rayleigh damping βK on a "
                      f"soft part: s → −1/β)", ConvergenceWarning, stacklevel=2)

    progress.step("modes: shifts done", len(f_targets), len(f_targets))
    if not s_all:
        raise SolverError(f"All shifts failed — no modes collected ({'; '.join(problems)}).")
    if band is not None:
        for lo, hi in gaps(reaches, band):
            problems.append(f"{lo:.0f}–{hi:.0f} Hz{where}: no shift reached")
            warnings.warn(f"modes: {lo:.0f}–{hi:.0f} Hz{where}: no shift reached these frequencies — modes there may "
                          f"be missing (a shift there: f_targets=, or more modes per shift: n_per_shift=)",
                          ConvergenceWarning, stacklevel=2)

    return np.concatenate(s_all), np.concatenate(phi_all, axis=1), problems

def covering(K, M, C, f_min, f_max, n_modes_per_shift,
             zeta_cover=0.95, overlap=0.85, max_shifts=60,
             freq_tol_rad=2.0 * np.pi * 0.5, mac_tol=0.99,
             rel_tol=0.002, stop_fn=None, avoid=None,
             progress_fn=None, progress_every=3) -> tuple:
    """
    Gap-free multi-shift QEP solve: every eigenvalue s (upper half-plane)
    with f = |s|/2π in [f_min, f_max] and ζ ≤ zeta_cover is found, and
    also the real (overdamped, ζ = 1) eigenvalues on the negative real axis.

    Shift-invert ARPACK returns the k eigenvalues CLOSEST to the shift σ,
    so one solve finds every eigenvalue inside the disc |s − σ| < r, with
    r = distance to the farthest one returned. The target region of the
    s-plane is sampled on a polar grid; shifts are placed greedily at the
    uncovered grid point of smallest |s| (complex σ, off the imaginary
    axis when needed to reach the heavily damped radiation modes), and a grid
    point counts as covered once it lies within overlap·r of a shift.
    The margin (1 − overlap)·r absorbs the grid spacing.

    Duplicates between overlapping discs are removed on the fly, so memory
    stays at the size of the final mode set: a new eigenvalue is compared
    with the kept ones closer than max(freq_tol_rad, rel_tol·|s|), and is a
    duplicate if the MAC weighted by |diag(M)| exceeds mac_tol (see
    weighted_mac). The relative window matters for the radiation modes
    near the DtN poles: their eigenvalues are so ill-conditioned that two
    shifts can return the same mode 1–2 Hz apart near 2 kHz.

    stop_fn(s_list, phi_list) -> (stop, message), called after every
    shift, ends the covering early (goal-oriented stop, see
    solve_fsi_eigen(cover_goal=...)).

    progress_fn(s_list, phi_list, shifts), called every progress_every
    shifts, lets the caller save what has been found so far (checkpoint).

    avoid: list of (centre, radius) discs (rad/s) excluded from the
    region — the points where overdamped eigenvalues pile up on the real
    axis (s = −1/β with Rayleigh damping). Thousands of nearly equal real
    eigenvalues sit there: a shift placed nearby stalls ARPACK and covers
    almost nothing, and those eigenvalues are not used anyway (ζ > 1).

    Returns the raw, deduplicated (s_vals, phi) — no band/half-plane
    filtering — plus the shift list [(σ, r)] (σ, r in rad/s).
    """
    grid, order = _covering_grid(f_min, f_max, zeta_cover)
    covered = np.zeros(grid.size, bool)
    # fixed MAC weights: |M| (u), |Q|/ρ (ψ), 0 (DtN auxiliary unknowns, no mass)
    w_mac = np.abs(M.diagonal())
    for c_av, r_av in (avoid or []):
        hit = np.abs(grid - c_av) <= r_av
        covered |= hit
        log.info(f"  Covering | skipping the overdamped pile at s/2π = {c_av.real/(2*np.pi):.0f} Hz "
              f"(disc of {r_av/(2*np.pi):.0f} Hz, {hit.mean():.1%} of the region)")

    log.info(f"\n  Covering | f = {f_min:g}–{f_max:g} Hz, ζ ≤ {zeta_cover:g}, "
          f"{n_modes_per_shift} modes/shift, overlap {overlap:g}, "
          f"max {max_shifts} shifts")

    s_keep: list = []
    phi_keep: list = []
    shifts: list = []
    skipped: list = []
    while not covered.all() and len(shifts) + len(skipped) < max_shifts:
        sigma0 = grid[order[~covered[order]][0]]
        # piles close to σ: filter them out of ARPACK's wanted set
        near_piles = [c_av for c_av, _ in (avoid or [])
                      if abs(sigma0 - c_av) < 0.6 * abs(c_av)]
        sigma, found = _solve_near(K, M, C, n_modes_per_shift, sigma0, near_piles)
        if found is None:
            # give up on this spot: mark a small neighbourhood as done so the
            # covering moves on; the modes there may be missing (reported)
            r_skip = 0.5 * (min(r for _, r in shifts) if shifts else 0.05 * abs(sigma0))
            covered |= np.abs(grid - sigma0) <= r_skip
            skipped.append(sigma0)
            warnings.warn(f"ARPACK failed around σ/2π = {sigma0/(2*np.pi):.1f} Hz "
                          f"(ζ = {-sigma0.real/abs(sigma0):.2f}); skipped, modes within "
                          f"{r_skip/(2*np.pi):.0f} Hz of it may be missing.", ConvergenceWarning, stacklevel=2)
            continue
        s_v, phi_v, tau = found
        r = np.max(np.abs(s_v - sigma))
        shifts.append((sigma, r))
        from loudpy import progress
        progress.step("modes: shift", len(shifts), 0)
        covered |= _covered_by(grid, sigma, r, near_piles, tau, overlap)
        n_new = _keep_new(s_v, phi_v, s_keep, phi_keep, w_mac, freq_tol_rad, rel_tol, mac_tol)
        log.info(f"    shift {len(shifts):3d}: σ/2π = {sigma.imag/(2*np.pi):7.1f} Hz, "
              f"ζ(σ) = {-sigma.real/abs(sigma):.2f}, radius {r/(2*np.pi):6.1f} Hz → "
              f"{n_new:3d} new ({len(s_keep)} total), "
              f"{covered.mean():6.1%} of the region covered"
              + (f" [pile{'s' if len(near_piles) > 1 else ''} filtered]" if near_piles else ""))
        if progress_fn is not None and len(shifts) % progress_every == 0:
            progress_fn(s_keep, phi_keep, shifts)
        if stop_fn is not None:
            stop, msg = stop_fn(s_keep, phi_keep)
            log.info(f"             goal check: {msg}")
            if stop:
                log.info(f"  Covering | goal reached after {len(shifts)} shifts, "
                      f"{len(s_keep)} distinct eigenvalues "
                      f"({covered.mean():.1%} of the region covered)")
                return np.array(s_keep), np.column_stack(phi_keep), shifts

    if not covered.all():
        miss = grid[~covered]
        warnings.warn(
            f"Covering stopped at max_shifts = {max_shifts} with "
            f"{(~covered).mean():.1%} of the region uncovered "
            f"(f from {np.abs(miss).min()/(2*np.pi):.0f} Hz, "
            f"ζ up to {(-miss.real/np.abs(miss)).max():.2f}). "
            f"Raise max_shifts or n_modes_per_shift.", ConvergenceWarning, stacklevel=2)
    else:
        log.info(f"  Covering | complete with {len(shifts)} shifts, "
              f"{len(s_keep)} distinct eigenvalues")
    return np.array(s_keep), np.column_stack(phi_keep), shifts

def _covering_grid(f_min, f_max, zeta_cover):
    """The s-plane region covering samples (a polar grid: ζ ≤ zeta_cover, plus the thin wedge up to the real axis,
    ζ = 1, where the overdamped real modes are — the modal sum needs them) and their order, small |s| first."""
    w_lo, w_hi = 2 * np.pi * f_min, 2 * np.pi * f_max
    theta_max = np.arcsin(min(zeta_cover, 0.999))
    n_w, n_th = 300, 80
    thetas = np.r_[np.linspace(0.0, theta_max, n_th),
                   np.linspace(theta_max, np.pi / 2, 4)[1:]]
    W, TH = np.meshgrid(np.linspace(w_lo, w_hi, n_w), thetas, indexing="ij")
    grid = (W * (-np.sin(TH) + 1j * np.cos(TH))).ravel()     # s = ω(−ζ + j√(1−ζ²))
    return grid, np.lexsort((TH.ravel(), np.abs(grid)))      # small |s| first


def _solve_near(K, M, C, n_modes_per_shift, sigma, near_piles):
    """The eigenvalues nearest σ (solve_qep_at), σ moved slightly when it fails (on an eigenvalue, or slow ARPACK):
    (the σ used, (s, φ, τ)) — (σ, None) after three tries."""
    k_full = 2 * n_modes_per_shift
    for attempt in range(3):
        try:                                         # (each attempt already retries σ with k, k/2, k/4)
            s_v, phi_v, k_used, tau = solve_qep_at(K, M, C, n_modes_per_shift, sigma, seed=attempt, piles=near_piles)
            if k_used < k_full:
                log.info(f"    σ/2π = {sigma/(2*np.pi):.1f} Hz: slow convergence, "
                         f"solved with {k_used // 2} modes instead of "
                         f"{n_modes_per_shift} (smaller disc, still complete)")
            return sigma, (s_v, phi_v, tau)
        except Exception as e:  # noqa: BLE001  (a shift that fails is said and moved)
            log.info(f"    σ/2π = {sigma/(2*np.pi):.1f} Hz failed "
                     f"({type(e).__name__}), moving the shift")
            sigma = sigma * (1.03 * np.exp(-0.03j))  # slightly higher |σ|, less damped
    return sigma, None


def _covered_by(grid, sigma, r, near_piles, tau, overlap) -> np.ndarray:
    """The grid points a shift σ of radius r covers (margin: overlap); near piles, g(z) = Π|z − p_i| / |z − σ|^m
    above tau."""
    if near_piles:
        m = len(near_piles)
        gz = np.prod([np.abs(grid - p) for p in near_piles], axis=0) \
            / np.maximum(np.abs(grid - sigma), 1e-30) ** m
        return gz >= tau / overlap ** m
    return np.abs(grid - sigma) <= overlap * r


def _keep_new(s_v, phi_v, s_keep: list, phi_keep: list, w_mac, freq_tol_rad, rel_tol, mac_tol) -> int:
    """Append the eigenpairs not found before (a kept one closer than max(freq_tol_rad, rel_tol·|s|) with a
    weighted MAC above mac_tol is the same mode); the number added."""
    n_new = 0
    for i, si in enumerate(s_v):
        window = max(freq_tol_rad, rel_tol * abs(si))
        near: np.ndarray | list = (np.flatnonzero(np.abs(np.asarray(s_keep) - si) < window) if s_keep else [])
        if not any(weighted_mac(phi_v[:, i], phi_keep[j], w_mac) > mac_tol for j in near):
            s_keep.append(si)
            phi_keep.append(phi_v[:, i])
            n_new += 1
    return n_new


def solve_qep_at(K, M, C, n_modes, sigma, maxiter=60, seed=0, piles=()):
    """
    solve_qep at an arbitrary complex shift σ (rad/s), quiet.

    Robust to slow ARPACK convergence: the factorisation is done once and,
    if the k wanted eigenvalues do not converge within `maxiter`
    restarts, the SAME σ is retried asking for fewer (k/2, then k/4).
    The start vector is fixed, so a run is reproducible.

    piles: points p_i (rad/s) where thousands of eigenvalues pile up
    (s = −1/β, overdamped structural modes of Rayleigh-damped parts).
    With S = (A − σB)⁻¹B, ARPACK then works on the filtered operator
        Π_i (I + (σ − p_i) S),   eigenvalue  g(λ) = Π_i (λ − p_i) / (λ − σ)^m
    so the wanted eigenvalues are the k largest |g| — close to σ AND far
    from the piles. The pile eigenvalues get |g| ≈ 0: they never enter the
    wanted set and cannot stall the convergence. λ is recovered from the
    Ritz vector (λ = σ + 1/μ, μ the Rayleigh quotient of S).

    Returns (s, phi, k_used, tau): tau = smallest |g| among the returned
    eigenvalues — every eigenvalue with |g| > tau has been found (for
    piles = (), |g| = 1/|λ − σ| and this is the usual disc). Raises
    ArpackNoConvergence if even the smallest k fails.
    """
    n = K.shape[0]
    S = QEPShiftInvert(K, M, C, sigma)       # (A − σB)⁻¹B from an n×n LU of Q(σ)
    ds = [sigma - p for p in piles]
    if ds:
        def mv(x):
            y = x
            for d in ds:
                y = y + d * S(y)
            return y
    else:
        mv = S
    op = LinearOperator((2 * n, 2 * n), matvec=mv, dtype=complex)
    k0 = min(2 * n_modes, 2 * n - 2)
    ks = [k0] + [k for k in (k0 // 2, k0 // 4) if k >= 8]
    err = None
    for k in ks:
        try:
            g, vecs = arpack_eigs(op, k, maxiter=maxiter, seed=seed)
        except ArpackNoConvergence as e:
            err = e
            continue
        if ds:
            mu = np.array([(v.conj() @ S(v)) / (v.conj() @ v) for v in vecs.T])
            lam = sigma + 1.0 / mu
            g_abs = (np.prod([np.abs(lam - p) for p in piles], axis=0)
                     / np.abs(lam - sigma) ** len(ds))
        else:
            lam = sigma + 1.0 / g
            g_abs = np.abs(g)
        return lam, vecs[:n, :], k, float(np.min(g_abs))
    raise err

def normalise_symmetric(phi, s_vals, Ms, Cs):
    """Generic modal normalisation of a symmetric QEP: xᵀ(2sMs + Cs)x = 1."""
    out = np.empty_like(phi)
    MX, CX = Ms @ phi, Cs @ phi
    for k in range(phi.shape[1]):
        norm = phi[:, k] @ (2.0 * s_vals[k] * MX[:, k] + CX[:, k])
        out[:, k] = phi[:, k] / (np.sqrt(norm) if abs(norm) > 1e-300 else 1.0)
    return out

def print_acoustic_summary(frequencies) -> None:
    """The acoustic modes found: count at INFO, table at DEBUG."""
    log.debug("  %4s  %12s\n  %s", "#", "f [Hz]", "─" * 20)
    for i, f in enumerate(frequencies, 1):
        log.debug("  %4d  %12.4f", i, f)
    log.info("  %d acoustic modes (undamped)", len(frequencies))


def print_mode_summary(frequencies, zeta, loss_factors, hysteretic, viscous) -> None:
    """The structural modes found: count and frequency range at INFO, table at DEBUG."""
    kind = "viscous-damped" if viscous else "hysteretic" if hysteretic else "undamped"
    log.debug("  %4s  %12s  %10s  %10s\n  %s", "#", "f [Hz]", "ζ", "η = 2ζ", "─" * 44)
    for i, (f, z, eta) in enumerate(zip(frequencies, zeta, loss_factors), 1):
        log.debug("  %4d  %12.4f  %10.4f  %10.4f", i, f, z, eta)
    if len(frequencies):
        log.info("  %d %s modes, %.1f–%.1f Hz", len(frequencies), kind, min(frequencies), max(frequencies))
    else:
        log.info("  no %s mode in the band", kind)


NORM_STATE = "phi^T (2 s M + C) phi = 1"     # the quadratic problem's own (each eigenpair's term of the modal sum)
NORM_MASS = "phi^T M phi = 1"                 # unit modal mass (no C: hysteretic or undamped)


def normalisation(hysteretic, viscous) -> str:
    """The normalisation normalise_modes gives modes of this damping (kept with them: a reader of the shapes needs
    it): NORM_STATE with viscous damping, NORM_MASS without."""
    return NORM_STATE if viscous else NORM_MASS


def normalise_modes(phi, s_vals, M, C, hysteretic, viscous):
    """
    Exact normalisation per solver type (named by normalisation()):
    • viscous (QEP)         : φᵀ (2 s M + C) φ = 1
    • hysteretic (complex K): φᵀ M φ        = 1   (complex, un-conjugated)
    • undamped real         : φᵀ M φ        = 1   (real)
    """
    n_found = phi.shape[1]
    normalized_phi = np.zeros_like(phi)
    state = normalisation(hysteretic, viscous) == NORM_STATE

    for k in range(n_found):
        v = phi[:, k]

        if state:
            # Works for Rayleigh, element-viscous, or any mix — depends only on C_global
            norm = v @ ((2.0 * s_vals[k]) * (M @ v) + C @ v)
        else:
            # GEP case (C = 0): hysteretic complex K or purely real K
            if not hysteretic:
                # undamped: the mode is real up to an arbitrary complex phase from the
                # (complex) eigensolver — remove it, otherwise Re(vᵀMv) can be ≤ 0
                v = (v * np.exp(-1j * np.angle(v[np.argmax(np.abs(v))]))).real.astype(v.dtype)
            norm = v @ (M @ v)         # un-conjugated bilinear form
            if not hysteretic:
                norm = np.real(norm)   # guarantee real for undamped

        scaling = np.sqrt(norm) if np.abs(norm) > 1e-30 else 1.0
        normalized_phi[:, k] = v / scaling

    return normalized_phi
