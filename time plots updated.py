import numpy as np
import matplotlib.pyplot as plt

from matplotlib.colors import ListedColormap
from scipy.integrate import solve_ivp    # ODE solver (P1.2 - https://docs.scipy.org/doc/scipy/reference/generated/scipy.integrate.solve_ivp.html)
from scipy.optimize import brentq, root  # root finders for equilibria (P1.4 onwards - https://docs.scipy.org/doc/scipy/reference/optimize.html)
from scipy.signal import find_peaks      # spike detection (P1.2, P1.6 - https://docs.scipy.org/doc/scipy/reference/signal.html)


import matplotlib.pyplot as plt

d_purple = "#1F3A5F"   # deep navy: V, V-nullcline, main traces
d_orange = "#8C2B3A"   # burgundy: w, w-nullcline
d_green  = "#1A1A1A"   # near-black: equilibria
d_red    = "#676767"   # mid grey: trajectories, highlights


plt.rcParams.update({
    "axes.spines.top":   False,
    "axes.spines.right": False,
    "legend.frameon":    False,
})

plt.rcParams.update({
    "font.size": 10, "axes.labelsize": 10, "legend.fontsize": 10,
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
    """Right-hand side of the reduced neuron. Takes state [V, w], returns [dV/dt, dw/dt].
    solve_ivp always passes it, so the argument has to be there.
    """
    V, w = np.asarray(state, dtype=float)
    m_inf = gate_inf(V, params["beta_m"], params["gamma_m"])  # sodium activation, instantaneous
    w_inf = gate_inf(V, params["beta_w"], params["gamma_w"])  # value the potassium gate relaxes towards

    # Each current is conductance x gate x driving force (V - reversal potential).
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



T_END = 2000.0                              # long run, needed for measuring rates near I_min
times = np.linspace(0.0, T_END, 40001)      # 0.05 ms sampling
CURRENTS = (30.0, 36.8, 45.0, 100.0)   # rest, subthreshold, just above I_min, moderate, strong

simulations = {I: simulate_visible(reduced_neuron, [-70.0, 0.0], (0, T_END),
                                   {**PARAMS, "I": I}, times)
               for I in CURRENTS}

LABELS = {30.0: "subthreshold", 36.8: "just above threshold",
          45.0: "regular firing", 100.0: "strong firing"}
I_COLOURS = {30.0: "#9A9A9A", 36.8: d_purple, 45.0: d_orange, 100.0: "#1A1A1A"}   # one colour per current
I_STYLES = {30.0: ":", 36.8: "-", 45.0: "--", 100.0: "-."}


def firing_rate(sol, t, discard=1000.0):
    """Mean firing rate (Hz) after discarding the transient; 0 if there are fewer than 2 spikes."""
    keep = t >= discard
    peaks, _ = find_peaks(sol.y[0, keep], prominence=20, distance=20)
    return 1000 / np.diff(t[keep][peaks]).mean() if len(peaks) > 1 else 0.0


rates_chosen = {I: firing_rate(sol, times) for I, sol in simulations.items()}



T_SHOW = 400.0
fig = plt.figure(figsize=(8.5, 6.5))
outer = fig.add_gridspec(len(CURRENTS), 1, hspace=0.45)   # gap between currents
axes_V, axes_w = [], []
for k, (I, sol) in enumerate(simulations.items()):
    inner = outer[k].subgridspec(2, 1, height_ratios=[2, 1], hspace=0.08)  # w tight under V
    ax_V = fig.add_subplot(inner[0], sharex=axes_V[0] if axes_V else None)
    ax_w = fig.add_subplot(inner[1], sharex=ax_V)
    show = sol.t <= T_SHOW
    ax_V.plot(sol.t[show], sol.y[0, show], color=d_purple, lw=1.0)
    ax_w.plot(sol.t[show], sol.y[1, show], color=d_orange, lw=1.0)
    ax_V.set(ylabel="V (mV)", ylim=(-80, 40))
    ax_w.set(ylabel="w", ylim=(-0.02, 0.32))
    rate_text = "no firing" if rates_chosen[I] == 0 else f"{rates_chosen[I]:.0f} Hz"
    ax_V.set_title(f"({'abcd'[k]}) " + fr"$I_{{\mathrm{{stim}}}}={I:g}$ $\mu$A cm$^{{-2}}$"
                   + f": {LABELS[I]} ({rate_text})", loc="left", fontsize=10)
    ax_V.tick_params(labelbottom=False)
    if k < len(CURRENTS) - 1:
        ax_w.tick_params(labelbottom=False)
    axes_V.append(ax_V); axes_w.append(ax_w)
axes_w[-1].set_xlabel("time (ms)")
fig.align_ylabels(axes_V + axes_w)
fig.savefig("time series.png"); plt.show()


keep = times >= 1000   # discard the first 1000 ms (transient)
for I, sol in simulations.items():
    V_late = sol.y[0, keep]
    
    peaks, _ = find_peaks(V_late, prominence=20, distance=20)
    if len(peaks) > 1:
        period = np.diff(times[keep][peaks]).mean()
        print(f"I={I:g}: period {period:.2f} ms, rate {1000/period:.1f} Hz, "
              f"V from {V_late.min():.1f} to {V_late.max():.1f} mV")
    else:
        print(f"I={I:g}: no spiking, rests at V = {V_late[-1]:.1f} mV")



#### spike shape overlay

fig, ax = plt.subplots(figsize=(4.5, 3.5))
for I in (36.8, 45.0, 100.0):
    sol = simulations[I]
    peaks, _ = find_peaks(sol.y[0], prominence=20, distance=20)
    peaks = peaks[sol.t[peaks] > 1000]                    # spikes after the transient
    t0 = sol.t[peaks[0]]
    half = min(5.0, np.diff(sol.t[peaks]).mean() / 2)     # stop half-way to the next spike (matters at 100)
    sel = np.abs(sol.t - t0) <= half
    ax.plot(sol.t[sel] - t0, sol.y[0, sel], color=I_COLOURS[I], ls=I_STYLES[I], lw=1.5,
            label=fr"$I_{{\mathrm{{stim}}}}={I:g}$ ({rates_chosen[I]:.0f} Hz)")
    
    if I == 36.8:                                         # show how spike duration is measured
        above = sol.t[sel][sol.y[0, sel] > -20] - t0      # times (from peak) when V > -20 mV
    ax.annotate("", xy=(above[-1], -20), xytext=(above[0], -20),
                arrowprops=dict(arrowstyle="<->", color="0.4", lw=1))
    ax.text(above[-1] + 0.45, -20, f"spike duration",
            va="center", fontsize=9)
    
ax.set(xlabel="Time from spike peak (ms)", ylabel="V (mV)", xlim=(-5, 5), ylim=(-80, 40))
ax.legend(loc="upper left", fontsize=9)
fig.tight_layout()
fig.savefig("spike overlay.png"); plt.show()

#### spike features for the table

keep = times >= 1000                      # discard the transient
print("I_stim  rate (Hz)  spike (ms)  spike/cycle (%)  peak (mV)  trough (mV)")
for I in (36.8, 45.0, 100.0):
    V = simulations[I].y[0, keep]
    peaks, _ = find_peaks(V, prominence=20, distance=20)
    period = np.diff(times[keep][peaks]).mean()    # mean time between spikes (ms)
    frac = np.mean(V > -20)                        # fraction of time spent above -20 mV
    print(f"{I:6g} {1000/period:10.1f} {frac*period:11.2f} {100*frac:16.1f} {V.max():10.1f} {V.min():12.1f}")