# set up
import numpy as np
import matplotlib.pyplot as plt
from scipy.integrate import solve_ivp
from scipy.optimize import root
from scipy.signal import find_peaks
from matplotlib.lines import Line2D

plt.rcdefaults()
d_purple = "#1F3A5F"   # deep navy: V-nullcline, main traces
d_orange = "#8C2B3A"   # burgundy: w-nullcline
d_green  = "#1A1A1A"   # near-black: equilibria
d_red    = "#676767"   # mid grey: trajectories
plt.rcParams.update({
    "font.size": 12, "axes.labelsize": 12, "legend.fontsize": 12,
    "axes.spines.top": False, "axes.spines.right": False, "legend.frameon": False,
    "savefig.dpi": 300, "savefig.bbox": "tight",    "font.family": "serif",
    "font.serif": ["Times New Roman", "Times", "Nimbus Roman", "STIXGeneral"],
    "mathtext.fontset": "stix" 
})

# Units: C in uF/cm^2, g_* in mS/cm^2, E_*, beta_* and gamma_* in mV, time in ms, I in uA/cm^2.
PARAMS = dict(C=2.0, g_L=2.0, g_fast=20.0, g_slow=20.0,
              E_L=-70.0, E_Na=50.0, E_K=-100.0,
              beta_m=-1.2, gamma_m=18.0, beta_w=0, gamma_w=10,
              phi_w=0.15, I=0.0)


def gate_inf(V, beta, gamma):
    """Steady-state activation (Prescott et al. 2008): 0.5*[1 + tanh((V - beta)/gamma)]."""
    return 0.5 * (1.0 + np.tanh((np.asarray(V) - beta) / gamma))


def tau_w(V, params):
    """Voltage-dependent time scale of w: 1/cosh((V - beta_w)/(2*gamma_w))."""
    return 1.0 / np.cosh((np.asarray(V) - params["beta_w"]) / (2.0 * params["gamma_w"]))


def reduced_neuron(t, state, params):
    """Right-hand side of the reduced neuron. Takes state [V, w], returns [dV/dt, dw/dt]."""
    V, w = np.asarray(state, dtype=float)
    m_inf = gate_inf(V, params["beta_m"], params["gamma_m"])
    w_inf = gate_inf(V, params["beta_w"], params["gamma_w"])
    I_leak = params["g_L"] * (V - params["E_L"])
    I_fast = params["g_fast"] * m_inf * (V - params["E_Na"])
    I_slow = params["g_slow"] * w * (V - params["E_K"])
    dV_dt = (params["I"] - I_leak - I_fast - I_slow) / params["C"]
    dw_dt = params["phi_w"] * (w_inf - w) / tau_w(V, params)
    return np.array([dV_dt, dw_dt])


def simulate_visible(model, initial_state, t_span, params, t_eval):
    """Integrate model from initial_state over t_span. Returns the solve_ivp result."""
    result = solve_ivp(lambda t, y: model(t, y, params), t_span,
                       np.asarray(initial_state, float), t_eval=t_eval,
                       method="LSODA", rtol=1e-8, atol=1e-10)
    if not result.success:
        raise RuntimeError(result.message)
    return result


# Same currents as the time series, simulated again so this file stands alone.
CURRENTS = (30.0, 36.8, 45.0, 100.0)
times = np.linspace(0.0, 500.0, 50001)   # 0.01 ms sampling, fine enough for a smooth spike upstroke
simulations = {I: simulate_visible(reduced_neuron, [-70.0, 0.0], (0, 500),
                                   {**PARAMS, "I": I}, times)
               for I in CURRENTS}


# %% Phase portrait
def state_grid_visible(v_bounds, w_bounds, nv=25, nw=21):
    """Grid of (V, w) points covering the plotted region."""
    V = np.linspace(*v_bounds, nv); w = np.linspace(*w_bounds, nw)
    return np.meshgrid(V, w)


def vector_field_visible(model, params, VV, WW):
    """Evaluate [dV/dt, dw/dt] at every grid point."""
    dV = np.empty_like(VV); dw = np.empty_like(WW)
    for index in np.ndindex(VV.shape):
        dV[index], dw[index] = model(0.0, [VV[index], WW[index]], params)
    return dV, dw


def draw_direction_field(axis, XX, YY, dX, dY, x_span, y_span, arrow_length=0.035, **style):
    """Draw equal-length arrows that show direction only."""
    dx_display = dX / x_span
    dy_display = dY / y_span
    norm = np.maximum(np.hypot(dx_display, dy_display), 1e-12)  # avoids 0/0 at equilibria
    axis.quiver(XX, YY,
                arrow_length * x_span * dx_display / norm,
                arrow_length * y_span * dy_display / norm,
                angles="xy", scale_units="xy", scale=1, **style)


V_BOUNDS, W_BOUNDS = (-85, 40), (-0.02, 0.32)
VV, WW = state_grid_visible(V_BOUNDS, W_BOUNDS)
# (The vector-field-only figure was cut: the nullcline figure below shows the same flow.)


# %% Stability of each equilibrium (numerical Jacobian
def numerical_jacobian_visible(model, state, params, relative_step=1e-6):
    """Jacobian by central differences, one column (one state variable) at a time."""
    state = np.asarray(state, float); jac = np.empty((state.size, state.size))
    for column in range(state.size):
        h = relative_step*max(1.0, abs(state[column])); delta = np.zeros_like(state); delta[column] = h
        jac[:, column] = (model(0, state+delta, params)-model(0, state-delta, params))/(2*h)
    return jac

def classify(eig):
    """Name an equilibrium from its two eigenvalues."""
    if np.any(np.abs(eig.imag) > 1e-9):
        return "stable focus" if eig.real.max() < 0 else "unstable focus"
    if eig.real.max() < 0:
        return "stable node"
    if eig.real.min() > 0:
        return "unstable node"
    return "saddle"


# %% Nullclines and equilibria
def w_nullcline(V, params):
    """w where dw/dt = 0."""
    return gate_inf(V, params["beta_w"], params["gamma_w"])


def v_nullcline(V, params):
    """w where dV/dt = 0, from solving the voltage equation for w. Undefined at V = E_K."""
    m = gate_inf(V, params["beta_m"], params["gamma_m"])
    numerator = (params["I"] - params["g_L"]*(V-params["E_L"])
                 - params["g_fast"]*m*(V-params["E_Na"]))
    return numerator / (params["g_slow"]*(V-params["E_K"]))


def find_equilibria_visible(model, params, guesses):
    """Run root() from every guess. Keep distinct, genuine equilibria, sorted by V."""
    found = []
    for guess in guesses:
        answer = root(lambda state: model(0.0, state, params), guess)
        residual = np.linalg.norm(answer.fun, ord=np.inf)
        is_new = not any(np.linalg.norm(answer.x - x) < 1e-5 for x in found)
        if answer.success and residual < 1e-8 and is_new:
            found.append(answer.x)
    return sorted(found, key=lambda x: x[0])


Vline = np.linspace(-85, 40, 900)   # E_K = -100 mV is outside the plotted range
guesses = [[V, w] for V in np.linspace(-85, 30, 12) for w in np.linspace(0, .4, 6)]
all_equilibria = {}

DOTS_PER_CYCLE = 40   # dots evenly spaced in time: they crowd where the cell is slow


def last_cycle(simulation):
    """V and w over the last full cycle (peak to peak), or None if the cell does not fire."""
    peaks, _ = find_peaks(simulation.y[0], prominence=20)
    if len(peaks) < 2:
        return None
    start, end = peaks[-2], peaks[-1]
    return simulation.y[0][start:end + 1], simulation.y[1][start:end + 1]


def is_stable(state, params):
    """True if both eigenvalues have negative real part."""
    eig = np.linalg.eigvals(numerical_jacobian_visible(reduced_neuron, state, params))
    return eig.real.max() < 0

#%% plotting


fig, axes = plt.subplots(2, 2, figsize=(10, 6.0), sharex=True, sharey=True)
axes = axes.ravel()                                   
for axis, I in zip(axes, CURRENTS):
    params = {**PARAMS, "I": I}
    dV, dw = vector_field_visible(reduced_neuron, params, VV, WW)
    draw_direction_field(axis, VV, WW, dV, dw, np.ptp(V_BOUNDS), np.ptp(W_BOUNDS),
                         color="grey", alpha=.25)
    axis.plot(Vline, v_nullcline(Vline, params), color=d_purple, lw=2)
    axis.plot(Vline, w_nullcline(Vline, params), color=d_orange, lw=2)

    # Trajectory: the settled cycle with time dots, or the approach to rest if there is no cycle.
    cycle = last_cycle(simulations[I])
    if cycle is None:
        V, w = simulations[I].y
        axis.plot(V, w, color=d_red, lw=2.5, zorder=3)   # drawn on top so it shows over the w-nullcline
    else:
        V, w = cycle
        dots = np.linspace(0, len(V) - 1, DOTS_PER_CYCLE, endpoint=False).astype(int)
        axis.plot(V, w, "-o", markevery=list(dots), color=d_red, lw=1.2, ms=2, zorder=3)

    # Equilibria: filled if stable, open if unstable.
    equilibria = find_equilibria_visible(reduced_neuron, params, guesses)
    all_equilibria[I] = equilibria
    for state in equilibria:
        face = d_green if is_stable(state, params) else "white"
        axis.plot(*state, "o", color=d_green, mfc=face, ms=6, zorder=4)
    axis.set(title=fr"$I_{{\mathrm{{stim}}}}={I:g}$ $\mu$A cm$^{{-2}}$", ylim=W_BOUNDS)

# Axis labels only on the outer edges: x on the bottom row, y on the left column.
for axis in axes[2:]:
    axis.set_xlabel("V (mV)")
for axis in axes[::2]:
    axis.set_ylabel("w (dimensionless)")

# One legend for the whole figure, underneath.
legend_items = [
    Line2D([], [], color=d_red, lw=1, marker="o", ms=3, label="trajectory"),
    Line2D([], [], color=d_purple, lw=2, label=r"$\dot V=0$"),
    Line2D([], [], color=d_orange, lw=2, label=r"$\dot w=0$"),
    Line2D([], [], color=d_green, marker="o", ms=6, ls="", label="stable equilibrium"),
    Line2D([], [], color=d_green, marker="o", ms=6, ls="", mfc="white", label="unstable equilibrium"),
]
fig.legend(handles=legend_items, loc="lower center", ncol=5,
           bbox_to_anchor=(0.5, 0.0))
fig.subplots_adjust(left=.10, right=.98, bottom=.138, top=.95, wspace=.05, hspace=.15)
fig.savefig("nullclines equilibria.png"); plt.show()
for I, states in all_equilibria.items():
    print(f"I={I:g}: equilibria at V =", np.round([s[0] for s in states], 2), "mV")


# %% Zoom on the bottleneck
I = 36.8
params = {**PARAMS, "I": I}
V_zoom = np.linspace(-55, -30, 400)
w_null = 1e3 * w_nullcline(V_zoom, params)   # w is plotted in units of 10^-3
v_null = 1e3 * v_nullcline(V_zoom, params)

fig, axis = plt.subplots(figsize=(5.0, 3))
axis.plot(V_zoom, w_null, color=d_orange, lw=2, label=r"$\dot w=0$")
axis.plot(V_zoom, v_null, color=d_purple, lw=2, label=r"$\dot V=0$")
V, w = last_cycle(simulations[I])
axis.plot(V, 1e3 * w, color=d_red, lw=1.2, ls="--", zorder=3, label="trajectory")

# Shade between the nullclines
channel = (V_zoom > -43) & (V_zoom < -40.3)
axis.fill_between(V_zoom, w_null, v_null, where=channel, color="gold", alpha=.45, lw=0)
axis.text(-41.6, 0.85, "fixed points\ndestroyed", ha="center", style="italic")

axis.set(xlim=(-50, -35), ylim=(0, 1.2), xlabel="V (mV)", ylabel=r"w ($\times 10^{-3}$)")
axis.legend(loc="upper left"); fig.tight_layout()
fig.savefig("nullcline zoom.png"); plt.show()


# %% Print the stability of each equilibrium
for I, states in all_equilibria.items():
    for state in states:
        params = {**PARAMS, "I": I}
        eig = np.linalg.eigvals(numerical_jacobian_visible(reduced_neuron, state, params))
        print(f"I={I:g}, V={state[0]:.2f} mV, w={state[1]:.4f}, eigenvalues={np.round(eig, 3)}, {classify(eig)}")