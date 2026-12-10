import numpy as np
import plotly.graph_objects as go
from plotly.subplots import make_subplots
from scipy.integrate import solve_bvp
import streamlit as st

# -----------------------------------------------------------------------------
# Page Configuration & Styling
# -----------------------------------------------------------------------------
st.set_page_config(
    page_title="VIV Electromagnetic Harvester Simulator",
    page_icon="⚡",
    layout="wide",
)

st.markdown(
    """
    <style>
    .stApp { background-color: #0e1117; color: #fafafa; }
    div[data-testid="stMetric"] {
        background-color: #161b2e;
        border: 1px solid #262a56;
        padding: 14px 18px;
        border-radius: 10px;
    }
    </style>
    """,
    unsafe_allow_html=True,
)

# -----------------------------------------------------------------------------
# Physics & Numerical Solvers
# -----------------------------------------------------------------------------
def coupling_psi(y, psi0, sigma, nonlinear=True):
    if not nonlinear:
        return psi0
    return psi0 * np.exp(-(y**2) / (2.0 * sigma**2))


def rk4_ivp_solve(params, ic, t_max=20.0, dt=0.0002, nonlinear=True):
    """Classical 4th-Order Runge-Kutta (RK4) solver for Initial Value Problem."""
    F0 = params["F0"]
    fs = params["fs"]
    omega = 2.0 * np.pi * fs
    m = params["m"]
    c = params["c"]
    k1 = params["k1"]
    k3 = params["k3"] if nonlinear else 0.0
    psi0 = params["psi0"]
    sigma = params["sigma"]
    Lc = params["Lc"]
    Rt = params["Rc"] + params["RL"]

    n_steps = int(np.round(t_max / dt))
    t = np.linspace(0.0, n_steps * dt, n_steps + 1)
    y = np.empty(n_steps + 1)
    v = np.empty(n_steps + 1)
    curr = np.empty(n_steps + 1)

    y[0], v[0], curr[0] = ic
    inv_m = 1.0 / m
    inv_Lc = 1.0 / Lc
    inv_2sig2 = 1.0 / (2.0 * sigma**2)
    half_dt = 0.5 * dt
    sixth_dt = dt / 6.0

    yi, vi, ii = y[0], v[0], curr[0]

    for n in range(n_steps):
        tn = t[n]
        th = tn + half_dt
        tn1 = t[n + 1]

        F_n = F0 * np.sin(omega * tn)
        F_h = F0 * np.sin(omega * th)
        F_n1 = F0 * np.sin(omega * tn1)

        # k1
        psi1 = psi0 * np.exp(-yi * yi * inv_2sig2) if nonlinear else psi0
        ky1 = vi
        kv1 = (F_n - c * vi - k1 * yi - k3 * yi**3 - psi1 * ii) * inv_m
        ki1 = (psi1 * vi - Rt * ii) * inv_Lc

        # k2
        y2 = yi + half_dt * ky1
        v2 = vi + half_dt * kv1
        i2 = ii + half_dt * ki1
        psi2 = psi0 * np.exp(-y2 * y2 * inv_2sig2) if nonlinear else psi0
        ky2 = v2
        kv2 = (F_h - c * v2 - k1 * y2 - k3 * y2**3 - psi2 * i2) * inv_m
        ki2 = (psi2 * v2 - Rt * i2) * inv_Lc

        # k3
        y3 = yi + half_dt * ky2
        v3 = vi + half_dt * kv2
        i3 = ii + half_dt * ki2
        psi3 = psi0 * np.exp(-y3 * y3 * inv_2sig2) if nonlinear else psi0
        ky3 = v3
        kv3 = (F_h - c * v3 - k1 * y3 - k3 * y3**3 - psi3 * i3) * inv_m
        ki3 = (psi3 * v3 - Rt * i3) * inv_Lc

        # k4
        y4 = yi + dt * ky3
        v4 = vi + dt * kv3
        i4 = ii + dt * ki3
        psi4 = psi0 * np.exp(-y4 * y4 * inv_2sig2) if nonlinear else psi0
        ky4 = v4
        kv4 = (F_n1 - c * v4 - k1 * y4 - k3 * y4**3 - psi4 * i4) * inv_m
        ki4 = (psi4 * v4 - Rt * i4) * inv_Lc

        yi += sixth_dt * (ky1 + 2.0 * ky2 + 2.0 * ky3 + ky4)
        vi += sixth_dt * (kv1 + 2.0 * kv2 + 2.0 * kv3 + kv4)
        ii += sixth_dt * (ki1 + 2.0 * ki2 + 2.0 * ki3 + ki4)

        y[n + 1] = yi
        v[n + 1] = vi
        curr[n + 1] = ii

    return t, y, v, curr


def periodic_bvp_solve(params, amp_guess_mm=15.5, nonlinear=True):
    """Solves periodic boundary conditions x(0) = x(T) over T = 1/fs via solve_bvp."""
    F0 = params["F0"]
    fs = params["fs"]
    T = 1.0 / fs
    omega = 2.0 * np.pi * fs
    m = params["m"]
    c = params["c"]
    k1 = params["k1"]
    k3 = params["k3"] if nonlinear else 0.0
    psi0 = params["psi0"]
    sigma = params["sigma"]
    Lc = params["Lc"]
    Rt = params["Rc"] + params["RL"]

    def ode_tau(tau, X):
        y, v, curr = X
        t = tau * T
        FL = F0 * np.sin(omega * t)
        psi = coupling_psi(y, psi0, sigma, nonlinear=nonlinear)
        dydt = v
        dvdt = (FL - c * v - k1 * y - k3 * (y**3) - psi * curr) / m
        didt = (psi * v - Rt * curr) / Lc
        return T * np.vstack((dydt, dvdt, didt))

    def bc_periodic(Xa, Xb):
        # Periodic Boundary Conditions: y(0)=y(T), v(0)=v(T), i(0)=i(T)
        return Xa - Xb

    tau_mesh = np.linspace(0.0, 1.0, 250)
    A0 = amp_guess_mm * 1e-3
    y_guess = -A0 * np.cos(2.0 * np.pi * tau_mesh)
    v_guess = A0 * omega * np.sin(2.0 * np.pi * tau_mesh)
    i_guess = (psi0 / Rt) * v_guess
    X_guess = np.vstack((y_guess, v_guess, i_guess))

    sol = solve_bvp(ode_tau, bc_periodic, tau_mesh, X_guess, tol=1e-8, max_nodes=5000)
    tau_fine = np.linspace(0.0, 1.0, 500)
    X_fine = sol.sol(tau_fine)
    t_fine = tau_fine * T
    bc_residual = np.max(np.abs(X_fine[:, 0] - X_fine[:, -1]))
    return t_fine, X_fine[0], X_fine[1], X_fine[2], sol.success, bc_residual


# -----------------------------------------------------------------------------
# Sidebar Parameters (Table III Nominal Defaults)
# -----------------------------------------------------------------------------
st.title("⚡ Bladeless VIV Electromagnetic Harvester Simulator")
st.caption(
    "Coupled Newton–Faraday–Kirchhoff Nonlinear ODE Simulation | Initial Value (RK4) & Periodic Boundary Value (BVP) Solvers"
)

with st.sidebar:
    st.header("1. Simulation Mode")
    sim_mode = st.radio(
        "Select Formulation",
        [
            "Initial Condition (IVP - RK4)",
            "Periodic Boundary Condition (BVP)",
            "Wind-Speed Sweep (Off-Resonance)",
        ],
    )

    if sim_mode == "Initial Condition (IVP - RK4)":
        st.subheader("Initial Conditions at t = 0")
        y0_mm = st.number_input("Initial Displacement y(0) [mm]", value=0.0, step=1.0)
        v0_ms = st.number_input("Initial Velocity v(0) [m/s]", value=0.0, step=0.05)
        i0_ma = st.number_input("Initial Current i(0) [mA]", value=0.0, step=0.5)
        t_max = st.slider("Simulation Duration [s]", 5.0, 30.0, 20.0, 1.0)
        plot_window = st.slider("Display Window (Last N seconds)", 0.2, 5.0, 1.0, 0.2)
    elif sim_mode == "Periodic Boundary Condition (BVP)":
        st.subheader("Periodic BCs: x(0) = x(T)")
        st.info("Enforces y(0)=y(T), v(0)=v(T), i(0)=i(T) over T = 1/fs.")
        amp_guess_nl = st.slider(
            "Nonlinear Orbit Amplitude Guess [mm]", 1.0, 40.0, 15.5, 0.5
        )
        n_periods_show = st.slider("Periods to Plot", 1, 5, 3)

    st.header("2. Harvester Parameters (Table III)")
    fs = st.slider("Shedding Frequency fs [Hz]", 3.0, 7.5, 5.0, 0.1)
    F0 = st.number_input("Wake Force Amplitude F0 [N]", value=0.19, step=0.01, format="%.3f")
    m = st.number_input("Equivalent Mass m [kg]", value=0.05, step=0.005, format="%.3f")
    c = st.number_input("Mechanical Damping c [N·s/m]", value=0.19, step=0.01, format="%.3f")
    k1 = st.number_input("Linear Stiffness k1 [N/m]", value=49.3, step=0.5, format="%.1f")
    k3 = st.number_input("Cubic Stiffness k3 [N/m³]", value=60000.0, step=5000.0, format="%.0f")
    psi0 = st.number_input("Peak Coupling Ψ0 [N/A]", value=2.1, step=0.1, format="%.2f")
    sigma_mm = st.number_input("Coupling Width σ [mm]", value=15.0, step=1.0, format="%.1f")
    Lc = st.number_input("Coil Inductance Lc [H]", value=0.10, step=0.01, format="%.2f")
    Rc = st.number_input("Coil Resistance Rc [Ω]", value=125.0, step=5.0, format="%.1f")
    RL = st.number_input("Load Resistance RL [Ω]", value=125.0, step=5.0, format="%.1f")

params = {
    "F0": F0,
    "fs": fs,
    "m": m,
    "c": c,
    "k1": k1,
    "k3": k3,
    "psi0": psi0,
    "sigma": sigma_mm * 1e-3,
    "Lc": Lc,
    "Rc": Rc,
    "RL": RL,
}

# -----------------------------------------------------------------------------
# Mode 1: Initial Value Problem (IVP)
# -----------------------------------------------------------------------------
if sim_mode == "Initial Condition (IVP - RK4)":
    ic = [y0_mm * 1e-3, v0_ms, i0_ma * 1e-3]
    t_nl, y_nl, v_nl, i_nl = rk4_ivp_solve(params, ic, t_max=t_max, dt=0.0002, nonlinear=True)
    t_lin, y_lin, v_lin, i_lin = rk4_ivp_solve(params, ic, t_max=t_max, dt=0.0002, nonlinear=False)

    mask = t_nl >= (t_max - plot_window)
    P_nl = RL * (i_nl[mask] ** 2) * 1e3  # mW
    P_lin = RL * (i_lin[mask] ** 2) * 1e3  # mW

    amp_nl = np.max(np.abs(y_nl[mask])) * 1e3
    amp_lin = np.max(np.abs(y_lin[mask])) * 1e3
    mean_P_nl = np.mean(P_nl)
    mean_P_lin = np.mean(P_lin)
    ratio = mean_P_lin / mean_P_nl if mean_P_nl > 1e-9 else 0.0

    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Nonlinear Amplitude", f"{amp_nl:.2f} mm", f"{amp_nl - amp_lin:.2f} mm vs Linear")
    c2.metric("Linear Amplitude", f"{amp_lin:.2f} mm")
    c3.metric("Nonlinear Mean Power", f"{mean_P_nl:.2f} mW", f"Linear overestimates {ratio:.1f}x")
    c4.metric("Linear Mean Power", f"{mean_P_lin:.2f} mW")

    fig = make_subplots(
        rows=2,
        cols=2,
        subplot_titles=(
            "Displacement y(t) [mm]",
            "Phase Portrait (y vs dy/dt)",
            "Coil Current i(t) [mA]",
            "Instantaneous Load Power RL·i² [mW]",
        ),
    )

    # Displacement
    fig.add_trace(go.Scatter(x=t_nl[mask], y=y_nl[mask] * 1e3, name="Nonlinear", line=dict(color="#40c2e9", width=2.5)), row=1, col=1)
    fig.add_trace(go.Scatter(x=t_lin[mask], y=y_lin[mask] * 1e3, name="Linear", line=dict(color="#ff4b4b", dash="dash", width=2)), row=1, col=1)

    # Phase Portrait
    fig.add_trace(go.Scatter(x=y_nl[mask] * 1e3, y=v_nl[mask], name="Nonlinear Orbit", line=dict(color="#40c2e9", width=2.5), showlegend=False), row=1, col=2)
    fig.add_trace(go.Scatter(x=y_lin[mask] * 1e3, y=v_lin[mask], name="Linear Orbit", line=dict(color="#ff4b4b", dash="dash", width=2), showlegend=False), row=1, col=2)

    # Current
    fig.add_trace(go.Scatter(x=t_nl[mask], y=i_nl[mask] * 1e3, name="Nonlinear i(t)", line=dict(color="#40c2e9", width=2.5), showlegend=False), row=2, col=1)
    fig.add_trace(go.Scatter(x=t_lin[mask], y=i_lin[mask] * 1e3, name="Linear i(t)", line=dict(color="#ff4b4b", dash="dash", width=2), showlegend=False), row=2, col=1)

    # Power
    fig.add_trace(go.Scatter(x=t_nl[mask], y=P_nl, name="Nonlinear Power", line=dict(color="#40c2e9", width=2.5), showlegend=False), row=2, col=2)
    fig.add_trace(go.Scatter(x=t_lin[mask], y=P_lin, name="Linear Power", line=dict(color="#ff4b4b", dash="dash", width=2), showlegend=False), row=2, col=2)

    fig.update_layout(height=700, template="plotly_dark", paper_bgcolor="#0e1117", plot_bgcolor="#161b2e")
    st.plotly_chart(fig, use_container_width=True)

# -----------------------------------------------------------------------------
# Mode 2: Periodic Boundary Value Problem (BVP)
# -----------------------------------------------------------------------------
elif sim_mode == "Periodic Boundary Condition (BVP)":
    t1_nl, y1_nl, v1_nl, i1_nl, ok_nl, res_nl = periodic_bvp_solve(params, amp_guess_mm=amp_guess_nl, nonlinear=True)
    t1_lin, y1_lin, v1_lin, i1_lin, ok_lin, res_lin = periodic_bvp_solve(params, amp_guess_mm=29.0, nonlinear=False)

    T = 1.0 / fs
    t_nl = np.concatenate([t1_nl + k * T for k in range(n_periods_show)])
    y_nl = np.tile(y1_nl, n_periods_show)
    v_nl = np.tile(v1_nl, n_periods_show)
    i_nl = np.tile(i1_nl, n_periods_show)

    t_lin = np.concatenate([t1_lin + k * T for k in range(n_periods_show)])
    y_lin = np.tile(y1_lin, n_periods_show)
    v_lin = np.tile(v1_lin, n_periods_show)
    i_lin = np.tile(i1_lin, n_periods_show)

    P_nl = RL * (i_nl**2) * 1e3
    P_lin = RL * (i_lin**2) * 1e3

    c1, c2, c3, c4 = st.columns(4)
    c1.metric("BVP Convergence", "Converged" if ok_nl else "Check Guess", f"Residual: {res_nl:.2e}")
    c2.metric("Steady Amplitude (NL)", f"{np.max(np.abs(y1_nl))*1e3:.2f} mm")
    c3.metric("Steady Mean Power (NL)", f"{np.mean(RL*(i1_nl**2)*1e3):.2f} mW")
    c4.metric("Boundary Closure |x(T)-x(0)|", f"{res_nl:.2e}")

    fig = make_subplots(
        rows=1,
        cols=2,
        subplot_titles=(
            f"Periodic Steady-State Displacement ({n_periods_show} Periods)",
            "Exact Closed Phase-Plane Orbit (BVP)",
        ),
    )
    fig.add_trace(go.Scatter(x=t_nl, y=y_nl * 1e3, name="Nonlinear BVP", line=dict(color="#40c2e9", width=2.5)), row=1, col=1)
    fig.add_trace(go.Scatter(x=t_lin, y=y_lin * 1e3, name="Linear BVP", line=dict(color="#ff4b4b", dash="dash", width=2)), row=1, col=1)

    fig.add_trace(go.Scatter(x=y1_nl * 1e3, y=v1_nl, name="Nonlinear Orbit", line=dict(color="#40c2e9", width=3), showlegend=False), row=1, col=2)
    fig.add_trace(go.Scatter(x=y1_lin * 1e3, y=v1_lin, name="Linear Orbit", line=dict(color="#ff4b4b", dash="dash", width=2), showlegend=False), row=1, col=2)

    fig.update_layout(height=480, template="plotly_dark", paper_bgcolor="#0e1117", plot_bgcolor="#161b2e")
    st.plotly_chart(fig, use_container_width=True)

# -----------------------------------------------------------------------------
# Mode 3: Wind-Speed / Frequency Sweep (Reproducing Fig. 10)
# -----------------------------------------------------------------------------
else:
    st.subheader("Off-Resonance Wind-Speed Sweep: F₀ = 0.19 × (fs / 5)² N")
    freqs = np.linspace(3.0, 7.0, 41)
    p_nl_list, p_lin_list = [], []

    progress = st.progress(0)
    for idx, f_val in enumerate(freqs):
        p_sweep = params.copy()
        p_sweep["fs"] = f_val
        p_sweep["F0"] = 0.19 * ((f_val / 5.0) ** 2)

        t_n, _, _, i_n = rk4_ivp_solve(p_sweep, [0.0, 0.0, 0.0], t_max=15.0, dt=0.0003, nonlinear=True)
        t_l, _, _, i_l = rk4_ivp_solve(p_sweep, [0.0, 0.0, 0.0], t_max=15.0, dt=0.0003, nonlinear=False)

        m_n = t_n >= 13.0
        m_l = t_l >= 13.0
        p_nl_list.append(np.mean(RL * (i_n[m_n] ** 2)) * 1e3)
        p_lin_list.append(np.mean(RL * (i_l[m_l] ** 2)) * 1e3)
        progress.progress((idx + 1) / len(freqs))

    fig_sweep = go.Figure()
    fig_sweep.add_trace(go.Scatter(x=freqs, y=p_nl_list, name="Nonlinear (Hardening Jump)", line=dict(color="#40c2e9", width=3)))
    fig_sweep.add_trace(go.Scatter(x=freqs, y=p_lin_list, name="Linear Resonance", line=dict(color="#ff4b4b", dash="dash", width=2.5)))
    fig_sweep.add_vline(x=5.0, line_dash="dot", line_color="gray", annotation_text="fn = 5 Hz")
    fig_sweep.update_layout(
        title="Mean Load Power vs. Shedding Frequency fs (Fig. 10 Reproduction)",
        xaxis_title="Shedding Frequency fs [Hz]",
        yaxis_title="Mean Load Power [mW]",
        height=500,
        template="plotly_dark",
        paper_bgcolor="#0e1117",
        plot_bgcolor="#161b2e",
    )
    st.plotly_chart(fig_sweep, use_container_width=True)