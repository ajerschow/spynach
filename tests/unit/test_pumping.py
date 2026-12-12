"""Pumping (spynach.pumping): the three forms of the pump against closed forms and against thermalised damping,
the pumped Bloch-Maxwell equations of a RASER (one line, an isochromat ensemble), threshold and steady state,
Redfield relaxation under radiation damping, a pumped singlet, the distant dipolar field with the feedback, and
the input checks."""

import numpy as np
import pytest
import scipy.sparse as sps
from scipy.integrate import solve_ivp

import spynach
from spynach.propagation import iserstep
from spynach.pumping import pumping, unit_state

HILB = {"formalism": "zeeman-hilb", "approximation": "none"}
LIOUV = {"formalism": "sphten-liouv", "approximation": "none"}


def one_spin(r1=0.0, r2=0.0, bas=LIOUV):
    inter = {"relaxation": ["t1_t2"], "r1_rates": [r1], "r2_rates": [r2], "rlx_keep": "diagonal", "equilibrium": "zero"}
    return spynach.basis(spynach.create({"isotopes": ["1H"], "magnet": 14.1}, inter), bas)


def proton_pair(relaxation, shifts=(0.0, 0.0), coupling=0.0, **inter):
    """Two protons 1.8 Angstrom apart at 1 T (1 ppm is 42.6 Hz), with the given relaxation theory."""
    spin_system = spynach.create(
        {"isotopes": ["1H", "1H"], "magnet": 1.0},
        {
            "zeeman": {"scalar": list(shifts)},
            "coupling": {"scalar": [[0, coupling], [0, 0]]},
            "coordinates": [[0, 0, 0], [0, 0, 1.8]],
            "relaxation": relaxation,
            "equilibrium": "zero",
            "rlx_keep": "secular",
            **inter,
        },
    )
    return spynach.assume(spynach.basis(spin_system, LIOUV), "nmr")


def singlet_order(spin_system):
    """-(I1.I2), the difference between the singlet population and the mean triplet population (times 3/4)."""
    return -sum(spynach.state(spin_system, [a, a], [0, 1]) for a in ("Lx", "Ly", "Lz"))


def along(target, rho):
    return (np.vdot(target, rho) / np.vdot(target, target)).real


def propagate(spin_system, L, rho, dt, nsteps, method="LG4"):
    out = []
    for n in range(nsteps):
        rho = iserstep(spin_system, L, n * dt, method, rho, dt)
        out.append(rho)
    return np.array(out)


def bloch_maxwell(rate, r1, r2, k, m_pump, offsets=(0.0,), weights=(1.0,), phase=0.0):
    """Right-hand side of the pumped Bloch-Maxwell equations for isochromats that share one coil."""
    offsets, weights = np.asarray(offsets, dtype=float), np.asarray(weights, dtype=float)

    def rhs(t, m):
        m = m.reshape(3, -1)
        w = -1j * rate * np.cos(phase) * np.exp(1j * phase) * (weights @ (m[0] + 1j * m[1]))
        wz = 2 * np.pi * offsets
        return np.array(
            [
                w.imag * m[2] - wz * m[1] - r2 * m[0],
                wz * m[0] - w.real * m[2] - r2 * m[1],
                w.real * m[1] - w.imag * m[0] - r1 * m[2] + k * (m_pump - m[2]),
            ]
        ).reshape(-1)

    return rhs


def test_unit_state():
    liouv, hilb = one_spin(), one_spin(bas=HILB)
    u = unit_state(liouv)
    assert u.shape == (4,) and u[0] == 1 and not np.any(u[1:])
    assert np.vdot(u, spynach.state(liouv, "Lz", "1H")) == 0
    assert np.array_equal(unit_state(hilb).toarray(), np.eye(2))
    with pytest.raises(ValueError, match="basis"):
        unit_state(spynach.create({"isotopes": ["1H"], "magnet": 1.0}, {}))


@pytest.mark.parametrize("r1", [0.0, 0.8])
def test_state_mode_closed_form(r1):
    """The pumped component approaches k/(k + R1) of the target at the rate k + R1; nothing else moves."""
    spin_system = one_spin(r1=r1, r2=2.0)
    k, lz, lx = 1.5, spynach.state(spin_system, "Lz", "1H"), spynach.state(spin_system, "Lx", "1H")
    L = 1j * (spynach.relaxation(spin_system) + pumping(spin_system, -lz, k))
    rho = unit_state(spin_system) + 0.3 * lx
    for t in (0.1, 0.7, 3.0):
        out = spynach.step(spin_system, L, rho, t)
        assert abs(along(-lz, out) - k / (k + r1) * (1 - np.exp(-(k + r1) * t))) < 1e-12
        assert abs(along(lx, out) - 0.3 * np.exp(-2.0 * t)) < 1e-12
        assert out[0] == 1


def test_source_mode_closed_form():
    """A bare source of r per second against R1: the level r/R1, which is not bounded by the target."""
    spin_system = one_spin(r1=0.5)
    lz, r = spynach.state(spin_system, "Lz", "1H"), 2.0
    L = 1j * (spynach.relaxation(spin_system) + pumping(spin_system, -lz, r, mode="source"))
    for t in (0.2, 2.0, 40.0):
        out = spynach.step(spin_system, L, unit_state(spin_system), t)
        assert abs(along(-lz, out) - r / 0.5 * (1 - np.exp(-0.5 * t))) < 1e-10
    assert along(-lz, out) > 3.9


def test_turnover_is_thermalised_damping():
    """Replacement of the sample at k is non-selective damping at k thermalised to the target (IME)."""
    k = 5.0
    spin_system = spynach.create(
        {"isotopes": ["1H", "13C"], "magnet": 14.1},
        {"relaxation": ["damp"], "equilibrium": "zero", "rlx_keep": "diagonal", "damp_rate": k},
    )
    spin_system = spynach.basis(spin_system, LIOUV)
    target = -spynach.state(spin_system, "Lz", "1H") + 0.25 * spynach.state(spin_system, "Lz", "13C")
    expected = spynach.thermalize(
        spin_system, spynach.relaxation(spin_system), "IME", rho_eq=unit_state(spin_system) + target
    )
    P = pumping(spin_system, target, k, mode="turnover")
    assert abs(P - expected).max() < 1e-12
    split = pumping(
        spin_system,
        [-spynach.state(spin_system, "Lz", "1H"), 0.25 * spynach.state(spin_system, "Lz", "13C")],
        k,
        mode="turnover",
    )
    assert abs(split - P).max() < 1e-15
    out = spynach.step(spin_system, 1j * P, unit_state(spin_system) + spynach.state(spin_system, "Lx", "13C"), 4.0)
    assert np.abs(out - unit_state(spin_system) - target).max() < 1e-8


def test_two_targets_follow_their_own_rates():
    spin_system = spynach.basis(spynach.create({"isotopes": ["1H", "13C"], "magnet": 14.1}, {}), LIOUV)
    hz, cz = spynach.state(spin_system, "Lz", "1H"), spynach.state(spin_system, "Lz", "13C")
    P = pumping(spin_system, [-hz, cz], [2.0, 0.5])
    out = spynach.step(spin_system, 1j * P, unit_state(spin_system), 1.0)
    assert abs(along(-hz, out) - (1 - np.exp(-2.0))) < 1e-12 and abs(along(cz, out) - (1 - np.exp(-0.5))) < 1e-12
    assert abs(pumping(spin_system, [-hz, cz], 2.0) - pumping(spin_system, [-hz, cz], [2.0, 2.0])).max() == 0


def test_raser_against_pumped_bloch_maxwell():
    """One line, pump and radiation damping: the spin system equals the pumped Bloch-Maxwell equations. The
    parameters are those of the single-maser example of the PyOR package (V. Thalakottoor, github.com/
    VThalakottoor/PyOR): relaxation at 1.67 s^-1 towards an inverted magnetisation, R2 = 5 s^-1, feedback 17 s^-1,
    start 0.001 degrees from -z. Relaxation towards -1 is a pump of the 'state' form on -Lz."""
    k, r2, rate, theta0 = 1.67, 5.0, 17.0, np.pi * 179.999 / 180
    spin_system = one_spin(r2=r2)
    lz, lx = spynach.state(spin_system, "Lz", "1H"), spynach.state(spin_system, "Lx", "1H")
    rd = spynach.radiation_damping(
        spin_system, 1j * (spynach.relaxation(spin_system) + pumping(spin_system, -lz, k)), "1H", rate
    )
    rho = unit_state(spin_system) + np.cos(theta0) * lz + np.sin(theta0) * lx
    assert np.allclose(rd.magnetisation(rho), [np.sin(theta0), 0, np.cos(theta0)], atol=1e-15)  # the unit is not seen
    dt, nsteps = 4e-3, 3000
    trajectory = propagate(spin_system, rd, rho, dt, nsteps, "RKMK-DP8")
    m = np.array([rd.magnetisation(r) for r in trajectory])
    times = np.arange(1, nsteps + 1) * dt
    sol = solve_ivp(
        bloch_maxwell(rate, 0.0, r2, k, -1.0),
        (0, times[-1]),
        [np.sin(theta0), 0.0, np.cos(theta0)],
        t_eval=times,
        method="DOP853",
        rtol=1e-12,
        atol=1e-15,
    )
    assert np.abs(m - sol.y.T).max() < 1e-8
    assert np.all(trajectory[:, 0] == 1)  # the unit state keeps its coefficient
    # above threshold: m_z is clamped at -R2/rate and the transverse magnetisation balances the pump
    assert abs(m[-1, 2] + r2 / rate) < 1e-4
    assert abs(np.hypot(m[-1, 0], m[-1, 1]) - np.sqrt(k * (1 - r2 / rate) / rate)) < 1e-4
    # several bursts on the way there
    m_perp = np.hypot(m[:, 0], m[:, 1])
    peaks = np.flatnonzero((m_perp[1:-1] > m_perp[:-2]) & (m_perp[1:-1] > m_perp[2:]))
    assert len(peaks) >= 3 and m_perp[peaks[0] + 1] > 1.2 * m_perp[-1]


def test_below_threshold_nothing_rases():
    """rate * |pumped m_z| < R2: the seed dies and m_z settles at the pumped level k m_p / (k + R1)."""
    r1, r2, k, rate = 1.0, 20.0, 3.0, 17.0
    spin_system = one_spin(r1=r1, r2=r2)
    lz, lx = spynach.state(spin_system, "Lz", "1H"), spynach.state(spin_system, "Lx", "1H")
    rd = spynach.radiation_damping(
        spin_system, 1j * (spynach.relaxation(spin_system) + pumping(spin_system, -lz, k)), "1H", rate
    )
    assert rate * k / (k + r1) < r2
    rho = propagate(spin_system, rd, unit_state(spin_system) + 0.05 * lx, 2e-3, 4000)[-1]
    mx, my, mz = rd.magnetisation(rho)
    assert np.hypot(mx, my) < 1e-12 and abs(mz + k / (k + r1)) < 1e-9


def test_raser_of_an_isochromat_ensemble():
    """Isochromats at different offsets with a detuned probe, all pumped: the classical equations again."""
    r1, r2, k, rate, phase = 0.5, 3.0, 2.0, 60.0, 0.3
    offsets = np.array([-6.0, 0.0, 4.0])
    weights = spynach.line_weights(offsets, 12.0)
    spin_system = one_spin(r1=r1, r2=r2)
    lz, lx = spynach.state(spin_system, "Lz", "1H"), spynach.state(spin_system, "Lx", "1H")
    L0 = 1j * (spynach.relaxation(spin_system) + pumping(spin_system, -lz, k))
    rd = spynach.radiation_damping(spin_system, L0, "1H", rate, phase=phase, offsets=offsets, weights=weights)
    dt, nsteps = 5e-4, 2000
    trajectory = propagate(spin_system, rd, rd.stack(unit_state(spin_system) - lz + 0.01 * lx), dt, nsteps, "RKMK4")
    m = np.array([rd.magnetisation(r) for r in trajectory])
    times = np.arange(1, nsteps + 1) * dt
    m0 = np.tile([0.01, 0.0, -1.0], (3, 1)).T.reshape(-1)
    sol = solve_ivp(
        bloch_maxwell(rate, r1, r2, k, -1.0, offsets, weights, phase),
        (0, times[-1]),
        m0,
        t_eval=times,
        method="DOP853",
        rtol=1e-12,
        atol=1e-15,
    )
    expected = np.array([weights @ y for y in sol.y.reshape(3, 3, -1)]).T
    assert np.abs(m - expected).max() < 1e-6
    assert np.hypot(m[:, 0], m[:, 1]).max() > 0.1  # it does rase


def test_two_lines_with_their_own_inversion():
    """Two lines with unequal pumped inversions and their own starts, as weights of one ensemble: the amplitude
    equations d alpha_i/dt = (i w_i - 1/T2) alpha_i + beta d_i (alpha_1 + alpha_2) with
    d d_i/dt = Gamma (d_i0 - d_i) - d_i/T1 - 4 beta Re(conj(alpha_i) (alpha_1 + alpha_2))."""
    t1, t2, gamma, beta = 15.0, 0.8, 1.0, 6.4e-17
    pumped, start, seeds, phases = np.array([1e17, 2e17]), np.array([0.5e17, 1e17]), np.array([2e14, 1e14]), [1.2, 0.4]
    omega = 2 * np.pi * np.array([3.55, -3.55])
    spin_system = one_spin(r1=1 / t1, r2=1 / t2)
    full, lx, ly = (2 * spynach.state(spin_system, name, "1H") for name in ("Lz", "Lx", "Ly"))
    L0 = 1j * (spynach.relaxation(spin_system) + pumping(spin_system, -full, gamma))
    rd = spynach.radiation_damping(
        spin_system, L0, "1H", beta * pumped.sum() / 2, offsets=omega / (2 * np.pi), weights=pumped
    )
    unit = unit_state(spin_system)
    rho = np.concatenate(
        [
            unit - d / top * full + 2 * a / top * (np.cos(phi) * lx + np.sin(phi) * ly)
            for d, a, phi, top in zip(start, seeds, phases, pumped)
        ]
    )
    dt, nsteps = 2e-3, 2500
    trajectory = propagate(spin_system, rd, rho, dt, nsteps, "RKMK4")

    def along(state, columns):
        return np.conj(state) @ columns / np.vdot(state, state)

    columns = [rd.columns(r) for r in trajectory]
    alpha = np.array([pumped / 2 * (along(lx, c) + 1j * along(ly, c)) for c in columns])
    inversion = np.array([-pumped * along(full, c).real for c in columns])

    def equations(_, y):
        a, d = y[:2], y[2:].real
        field = a.sum()
        return np.concatenate(
            [
                (1j * omega - 1 / t2) * a + beta * d * field,
                gamma * (pumped - d) - d / t1 - 4 * beta * (np.conj(a) * field).real,
            ]
        )

    times = np.arange(1, nsteps + 1) * dt
    y0 = np.concatenate([seeds * np.exp(1j * np.array(phases)), start]).astype(complex)
    sol = solve_ivp(equations, (0, times[-1]), y0, t_eval=times, method="DOP853", rtol=1e-11, atol=1e3)
    assert np.abs(alpha - sol.y[:2].T).max() < 1e-4 * np.abs(alpha).max()
    assert np.abs(inversion - sol.y[2:].T.real).max() < 1e-4 * pumped.max()
    assert np.abs(alpha).max(axis=0).min() > 1e16  # both lines rase


def test_redfield_relaxation_under_radiation_damping():
    """A dipolar pair with Redfield relaxation: for a small tip from +z the transverse magnetisation of the tuned
    protons starts to decay at its Redfield rate plus the damping rate."""
    spin_system = proton_pair(["redfield"], tau_c=[[2e-9]])
    R = spynach.relaxation(spin_system)
    lz, lp = spynach.state(spin_system, "Lz", "1H"), spynach.state(spin_system, "L+", "1H")
    r2 = -(np.vdot(lp, R @ lp) / np.vdot(lp, lp)).real
    assert r2 > 0.1
    rate, theta0, dt = 25.0, 0.02, 1e-5
    rd = spynach.radiation_damping(spin_system, 1j * R, "1H", rate)  # no offsets or coupling: the decay alone
    rho = spynach.step(spin_system, spynach.operator(spin_system, "Ly", "1H"), lz, theta0)
    m = np.array([rd.magnetisation(r) for r in propagate(spin_system, rd, rho, dt, 40)])
    m_perp = np.r_[np.sin(theta0), np.hypot(m[:, 0], m[:, 1])]
    decay = -np.diff(np.log(m_perp)) / dt
    assert abs(decay[0] - (r2 + rate * np.cos(theta0))) < 2e-3 * (r2 + rate)
    alone = np.array([rd.magnetisation(r) for r in propagate(spin_system, lambda t, x: 1j * R, rho, dt, 1)])
    assert abs(-np.log(np.hypot(alone[0, 0], alone[0, 1]) / np.sin(theta0)) / dt - r2) < 2e-3 * r2


def test_pumped_singlet():
    """Dipolar relaxation inside the pair (Redfield, secular terms kept) leaves singlet order alone; the 'kite'
    policy and the T1/T2 model relax it at a rate of the order of R1. A pump on the singlet of an equivalent pair
    builds singlet order alone, at the pump rate."""
    spin_system = proton_pair(["redfield"], tau_c=[[2e-9]])
    R = spynach.relaxation(spin_system)
    so, lz = singlet_order(spin_system), spynach.state(spin_system, "Lz", "1H")

    def rate_of(R, state):
        return -(np.vdot(state, R @ state) / np.vdot(state, state)).real

    assert rate_of(R, lz) > 0.1 and abs(rate_of(R, so)) < 1e-6 * rate_of(R, lz)
    kite = proton_pair(["redfield"], tau_c=[[2e-9]], rlx_keep="kite")
    assert rate_of(spynach.relaxation(kite), singlet_order(kite)) > 0.3 * rate_of(R, lz)
    phenomenological = proton_pair(["t1_t2"], r1_rates=[1.0, 1.0], r2_rates=[2.0, 2.0], rlx_keep="diagonal")
    assert rate_of(spynach.relaxation(phenomenological), singlet_order(phenomenological)) > 1.0
    L = spynach.hamiltonian(spin_system) + 1j * (R + pumping(spin_system, so, 0.5))
    out = spynach.step(spin_system, L, unit_state(spin_system), 2.0)
    assert abs(along(so, out) - (1 - np.exp(-1.0))) < 1e-9
    assert np.abs(out - unit_state(spin_system) - along(so, out) * so).max() < 1e-12


def test_singlet_pump_rases_in_a_weakly_coupled_pair():
    """With a shift difference much larger than J the pumped singlet becomes two-spin order (zz), which carries no
    magnetisation but has inverted transitions: under radiation damping a small seed grows into a signal."""
    spin_system = proton_pair(["redfield"], shifts=(-0.5, 0.5), coupling=7.0, tau_c=[[20e-12]])
    so, lp = singlet_order(spin_system), spynach.state(spin_system, "L+", "1H")
    zz = spynach.state(spin_system, ["Lz", "Lz"], [0, 1])
    L0 = spynach.hamiltonian(spin_system) + 1j * (spynach.relaxation(spin_system) + pumping(spin_system, so, 1.0))
    pumped = spynach.step(spin_system, L0, unit_state(spin_system), 20.0)
    assert along(-zz, pumped) > 1.0 and abs(np.vdot(lp, pumped)) < 1e-12
    assert abs(np.vdot(spynach.state(spin_system, "Lz", "1H"), pumped)) < 1e-12
    seed = 1e-3 * spynach.state(spin_system, "Lx", "1H")
    signal = {}
    for rate in (0.0, 50.0):
        rd = spynach.radiation_damping(spin_system, L0, "1H", rate)
        trajectory = propagate(spin_system, rd, pumped + seed, 1e-3, 2500, "RKMK4")
        signal[rate] = np.abs(trajectory @ np.conj(lp))
        if rate:
            assert along(-zz, trajectory[-1]) < 0.7 * along(-zz, pumped)  # the emission uses up the two-spin order
    start = abs(np.vdot(lp, seed))
    assert signal[0.0][-1] < 0.5 * start  # without the coil the seed decays
    assert signal[50.0].max() > 20 * start


def test_dipolar_field_of_a_disc_only_chirps_the_raser():
    """The uniform distant dipolar field adds to the feedback generator: for one line it leaves the bursts as
    they are and rotates the transverse magnetisation at m_z / tau_d (a thin disc across B0)."""
    r2, k, rate, tau_d = 4.0, 2.0, 40.0, 0.05
    spin_system = one_spin(r2=r2)
    lz, lx = spynach.state(spin_system, "Lz", "1H"), spynach.state(spin_system, "Lx", "1H")
    L0 = 1j * (spynach.relaxation(spin_system) + pumping(spin_system, -lz, k))
    rd = spynach.radiation_damping(spin_system, L0, "1H", rate)
    ddf = spynach.dipolar_field(spin_system, sps.csr_array(L0.shape, dtype=complex), "1H", tau_d, demagnetising=1.0)
    rho = unit_state(spin_system) + 0.01 * lx
    dt, nsteps = 5e-4, 2000
    plain = np.array([rd.magnetisation(r) for r in propagate(spin_system, rd, rho, dt, nsteps, "RKMK4")])

    def both(t, x):
        return rd(t, x) + ddf(t, x)

    chirped = np.array([rd.magnetisation(r) for r in propagate(spin_system, both, rho, dt, nsteps, "RKMK4")])
    assert np.abs(chirped[:, 2] - plain[:, 2]).max() < 1e-7
    assert np.abs(np.hypot(chirped[:, 0], chirped[:, 1]) - np.hypot(plain[:, 0], plain[:, 1])).max() < 1e-7
    phase = np.unwrap(np.arctan2(chirped[:, 1], chirped[:, 0]))
    mz = np.r_[0.0, chirped[:, 2]]
    expected = np.cumsum((mz[1:] + mz[:-1]) / 2) * dt / tau_d
    assert abs(phase[-1]) > 3 and np.abs(phase - expected).max() < 1e-5


def test_input_checks():
    spin_system = one_spin()
    lz = spynach.state(spin_system, "Lz", "1H")
    with pytest.raises(NotImplementedError, match="sphten-liouv"):
        pumping(one_spin(bas=HILB), spynach.state(one_spin(bas=HILB), "Lz", "1H"), 1.0)
    with pytest.raises(ValueError, match="mode"):
        pumping(spin_system, lz, 1.0, mode="flow")
    with pytest.raises(ValueError, match="unit state"):
        pumping(spin_system, lz + unit_state(spin_system), 1.0)
    with pytest.raises(ValueError, match="zero"):
        pumping(spin_system, 0 * lz, 1.0)
    with pytest.raises(ValueError, match="elements"):
        pumping(spin_system, np.ones(3), 1.0)
    with pytest.raises(ValueError, match="non-negative"):
        pumping(spin_system, lz, -1.0)
    with pytest.raises(ValueError, match="one rate"):
        pumping(spin_system, [lz, spynach.state(spin_system, "Lx", "1H")], [1.0, 2.0], mode="turnover")
    with pytest.raises(ValueError, match="at least one"):
        pumping(spin_system, [], 1.0)
    assert not np.any(pumping(spin_system, lz, 2.0).toarray()[0])  # no row on the unit state
    # without the unit state in the starting vector the pump does nothing
    out = spynach.step(spin_system, 1j * pumping(spin_system, lz, 2.0, mode="source"), 0 * lz, 1.0)
    assert not np.any(out)
