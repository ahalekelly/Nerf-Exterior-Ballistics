#!/usr/bin/env python3
"""
Exterior ballistics with quadratic drag & humid-air density.
- Angles: 0°, 2°, 5°, 10°, 20°, 30°
- Height-only plot (no velocity line/axis)
- Equal-aspect on x vs y (1 ft vertical == 1 ft horizontal)
- Baseline at y = 0
- Stops each trajectory at y = -4 ft
- Prints x_ft, y_ft, v_fps at 1 ft increments for each angle
- Output: nerf-exterior-ballistics.png
"""

import csv
import math
from itertools import cycle
from typing import Dict, List, Tuple, Optional
import matplotlib.pyplot as plt

# ------------------- Thermo -------------------

def buck_sat_vapor_pressure_pa(T_C: float) -> float:
    """Buck (1981) saturation vapor pressure over liquid water (Pa)."""
    e_hPa = 6.1121 * math.exp((18.678 - T_C/234.5) * (T_C / (257.14 + T_C)))
    return e_hPa * 100.0

def moist_air_density(T_C: float, RH_percent: float, P_pa: float) -> float:
    """Ideal-gas mixture: rho = p_d/(R_d T) + p_v/(R_v T), p_v = phi * p_sat(T)."""
    T_K = T_C + 273.15
    phi = RH_percent / 100.0
    e = phi * buck_sat_vapor_pressure_pa(T_C)  # Pa
    Rd = 287.058   # J/(kg*K)
    Rv = 461.495   # J/(kg*K)
    rho = ((P_pa - e) / (Rd * T_K)) + (e / (Rv * T_K))
    return rho

# ------------------- Simulation -------------------

def simulate_trajectory(
    v0_fps: float = 200.0,        # ft/s
    diameter_mm: float = 12.7,    # mm
    mass_g: float = 1.0,          # g
    T_C: float = 20.0,            # °C
    RH_percent: float = 20.0,     # %RH
    P_pa: float = 101325.0,       # Pa (sea level)
    g: float = 9.80665,           # m/s^2
    CD: float = 0.2,              # dimensionless
    theta0_deg: float = 5.0,      # launch angle (deg)
    x_max_ft: float = 1000.0,     # ft (safety cap)
    y_stop_ft: float = -4.0       # ft (relative to launch)
) -> Tuple[List[Tuple[float, float, float]], dict]:
    """
    Returns:
      samples: list of (x_ft, y_ft, v_fps) at 1 ft increments up to (and including) the y_stop crossing.
      info: dict with density, area, drag factor, crossing position/time.
    """
    # Unit helpers
    fps_to_mps = 0.3048
    ft_to_m    = 0.3048
    mm_to_m    = 1e-3
    g_to_kg    = 1e-3
    m_to_ft    = 1.0 / ft_to_m
    mps_to_fps = 1.0 / fps_to_mps

    # Inputs -> SI
    v0 = v0_fps * fps_to_mps
    d  = diameter_mm * mm_to_m
    m  = mass_g * g_to_kg
    A  = math.pi * (d / 2.0) ** 2
    rho = moist_air_density(T_C, RH_percent, P_pa)

    # Drag factor k = (rho * Cd * A) / (2 m)
    k = 0.5 * rho * CD * A / m

    # Initial state
    theta0 = math.radians(theta0_deg)
    vx = v0 * math.cos(theta0)
    vy = v0 * math.sin(theta0)
    x  = 0.0
    y  = 0.0

    # Integration setup
    x_max_m  = x_max_ft * ft_to_m
    y_stop_m = y_stop_ft * ft_to_m
    t        = 0.0
    dt       = 0.0005  # s
    # path stores (x, y, vx, vy)
    path: List[Tuple[float, float, float, float]] = [(x, y, vx, vy)]
    x_at_y_stop_m: Optional[float] = None
    t_at_y_stop_s: Optional[float] = None
    x_at_y0_m: Optional[float] = None

    def acc(vx_local: float, vy_local: float):
        v = math.hypot(vx_local, vy_local)
        return (-k * v * vx_local, -g - k * v * vy_local)

    # Integrate until y hits y_stop or we run out of time/x
    while x < x_max_m and t < 60.0:
        x0, y0, vx0, vy0, t0 = x, y, vx, vy, t

        # RK4
        ax1, ay1 = acc(vx, vy)
        k1_vx, k1_vy = ax1, ay1
        k1_x,  k1_y  = vx, vy

        ax2, ay2 = acc(vx + 0.5*dt*k1_vx, vy + 0.5*dt*k1_vy)
        k2_vx, k2_vy = ax2, ay2
        k2_x,  k2_y  = vx + 0.5*dt*k1_vx, vy + 0.5*dt*k1_vy

        ax3, ay3 = acc(vx + 0.5*dt*k2_vx, vy + 0.5*dt*k2_vy)
        k3_vx, k3_vy = ax3, ay3
        k3_x,  k3_y  = vx + 0.5*dt*k2_vx, vy + 0.5*dt*k2_vy

        ax4, ay4 = acc(vx + dt*k3_vx, vy + dt*k3_vy)
        k4_vx, k4_vy = ax4, ay4
        k4_x,  k4_y  = vx + dt*k3_vx, vy + dt*k3_vy

        vx += (dt/6.0) * (k1_vx + 2*k2_vx + 2*k3_vx + k4_vx)
        vy += (dt/6.0) * (k1_vy + 2*k2_vy + 2*k3_vy + k4_vy)
        x  += (dt/6.0) * (k1_x  + 2*k2_x  + 2*k3_x  + k4_x )
        y  += (dt/6.0) * (k1_y  + 2*k2_y  + 2*k3_y  + k4_y )
        t  += dt

        # crossing detection (interpolate in the step)
        if (y0 > y_stop_m and y <= y_stop_m) or (y0 < y_stop_m and y >= y_stop_m) or (y == y_stop_m):
            dy = y - y0
            alpha = 1.0 if dy == 0.0 else max(0.0, min(1.0, (y_stop_m - y0)/dy))
            x_cross  = x0  + alpha * (x  - x0)
            vx_cross = vx0 + alpha * (vx - vx0)
            vy_cross = vy0 + alpha * (vy - vy0)
            t_cross  = t0  + alpha * (t  - t0)
            path.append((x_cross, y_stop_m, vx_cross, vy_cross))
            x_at_y_stop_m = x_cross
            t_at_y_stop_s = t_cross
            break

        path.append((x, y, vx, vy))

        if abs(vx) < 0.5:
            dt = min(0.005, dt * 1.5)

        if not (math.isfinite(vx) and math.isfinite(vy) and math.isfinite(x) and math.isfinite(y)):
            break

    # If we never hit y_stop, record last state
    if x_at_y_stop_m is None:
        x_at_y_stop_m = path[-1][0]
        t_at_y_stop_s = t

    # Find horizontal distance where trajectory crosses y = 0 (descending)
    for i in range(1, len(path)):
        prev = path[i-1]
        curr = path[i]
        y_prev = prev[1]
        y_curr = curr[1]
        if (y_prev >= 0.0 >= y_curr) or (y_prev <= 0.0 <= y_curr):
            if i == 1 and prev[0] == 0.0 and y_prev == 0.0:
                continue
            dy = y_curr - y_prev
            if dy == 0.0:
                x_at_y0_m = curr[0]
            else:
                alpha = max(0.0, min(1.0, (0.0 - y_prev) / dy))
                x_at_y0_m = prev[0] + alpha * (curr[0] - prev[0])
            break

    if x_at_y0_m is None:
        x_at_y0_m = 0.0

    # Resample at exactly 1 ft in x up to the crossing x
    samples: List[Tuple[float, float, float]] = []
    target_x = 0.0
    step = ft_to_m
    i = 1
    while target_x <= x_at_y_stop_m + 1e-12:  # include endpoint if on-grid
        while i < len(path) and path[i][0] < target_x:
            i += 1
        if i >= len(path):
            break
        X0, Y0, VX0, VY0 = path[i-1]
        X1, Y1, VX1, VY1 = path[i]
        if X1 == X0:
            Yt, VXt, VYt = Y1, VX1, VY1
        else:
            tau = (target_x - X0) / (X1 - X0)
            Yt  = Y0  + tau*(Y1  - Y0)
            VXt = VX0 + tau*(VX1 - VX0)
            VYt = VY0 + tau*(VY1 - VY0)
        Vt = math.hypot(VXt, VYt)
        samples.append((target_x * m_to_ft, Yt * m_to_ft, Vt * mps_to_fps))
        target_x += step

    info = {
        "rho_kg_per_m3": rho,
        "A_m2": A,
        "k_1_per_m": k,
        "initial_speed_mps": v0,
        "x_at_y_stop_ft": x_at_y_stop_m * (1.0 / ft_to_m),
        "t_at_y_stop_s": t_at_y_stop_s,
        "x_at_y0_ft": x_at_y0_m * (1.0 / ft_to_m) if x_at_y0_m is not None else None,
        "y_stop_ft": y_stop_ft,
    }
    return samples, info

# ------------------- Multi-angle run & plot -------------------

def main():
    # Common defaults
    v0_fps     = 200.0
    diameter_mm= 12.7
    masses_for_range = [1.0, 1.2]
    mass_g     = masses_for_range[0]
    base_mass_g = mass_g
    T_C        = 20.0
    RH_percent = 20.0
    P_pa       = 101325.0
    g          = 9.80665
    CD         = 0.3
    base_v0_fps = v0_fps
    x_max_ft   = 1000.0
    y_stop_ft  = -4.0

    # Angles to run (every degree from 0° through 45°)
    ANGLES = [float(theta) for theta in range(0, 46)]

    # Six distinct line styles (no explicit colors)
    STYLES = ['-', '--', '-.', ':', (0, (5, 2)), (0, (3, 2, 1, 2))]

    curves = []  # list of (angle_deg, samples)
    ranges_by_mass: Dict[float, List[Tuple[float, float]]] = {mass: [] for mass in masses_for_range}
    mass_launch_speeds: Dict[float, float] = {mass_g: base_v0_fps}

    style_cycle = cycle(STYLES)

    for theta in ANGLES:
        style = next(style_cycle)
        samples, info = simulate_trajectory(
            v0_fps, diameter_mm, mass_g,
            T_C, RH_percent, P_pa, g, CD, theta, x_max_ft, y_stop_ft
        )
        curves.append((theta, samples, info, style))

        x_at_y0_ft = info.get("x_at_y0_ft")
        if x_at_y0_ft is not None:
            ranges_by_mass[mass_g].append((theta, x_at_y0_ft))

        # Print a compact header + table for this angle
        print(f"# Angle {theta:.1f} deg | rho={info['rho_kg_per_m3']:.6f} kg/m^3 | A={info['A_m2']:.9f} m^2 | k={info['k_1_per_m']:.6f} 1/m")
        print(f"# y={y_stop_ft} ft at x={info['x_at_y_stop_ft']:.3f} ft (t={info['t_at_y_stop_s']:.3f} s)")
        print("# x_ft, y_ft, v_fps")
        for x_ft, y_ft, v_fps in samples:
            print(f"{x_ft:.0f}, {y_ft:.6f}, {v_fps:.6f}")
        print()

    # Build the plot: height-only, equal aspect, baseline y=0
    fig, ax = plt.subplots()

    for theta, samples, _, style in curves:
        x_vals = [row[0] for row in samples]
        y_vals = [row[1] for row in samples]
        ax.plot(x_vals, y_vals, linestyle=style, label=f"{theta:.0f}°")

    handles, labels = ax.get_legend_handles_labels()

    ax.set_xlabel("Horizontal distance x (ft)")
    ax.set_ylabel("Height relative to launch (ft)")
    ax.axhline(0.0, linewidth=1.0, linestyle='-', alpha=0.7, zorder=0)

    # Equal-aspect: 1 ft per pixel vertical == 1 ft per pixel horizontal
    ax.set_aspect('equal', adjustable='box')   # <-- changed line

    # No gridlines
    ax.grid(False)
    ax.minorticks_off()

    # Legend above the chart, figure-level to avoid crowding the axes
    fig.legend(
        handles, labels, title="Launch angle",
        loc="upper center", bbox_to_anchor=(0.5, 0.97),
        ncol=len(handles), frameon=False
    )

    ax.set_title("Exterior Ballistics (height only; equal aspect)")
    fig.tight_layout()
    # Leave headroom for the legend after tightening layout
    plt.subplots_adjust(top=0.84)
    out_path = "nerf-exterior-ballistics.png"
    fig.savefig(out_path, dpi=180)
    print(f"# Wrote {out_path}")

    # Compute ranges for additional masses (without full trajectory tables)
    for mass in masses_for_range:
        if mass == base_mass_g:
            continue
        scaled_v0_fps = base_v0_fps * math.sqrt(base_mass_g / mass)
        mass_launch_speeds[mass] = scaled_v0_fps
        for theta in ANGLES:
            _, info = simulate_trajectory(
                scaled_v0_fps, diameter_mm, mass,
                T_C, RH_percent, P_pa, g, CD, theta, x_max_ft, y_stop_ft
            )
            x_at_y0_ft = info.get("x_at_y0_ft")
            if x_at_y0_ft is not None:
                ranges_by_mass[mass].append((theta, x_at_y0_ft))

    if any(ranges_by_mass.values()):
        range_csv_path = "nerf-exterior-ballistics-range.csv"
        with open(range_csv_path, "w", newline="") as csvfile:
            writer = csv.writer(csvfile)
            header = ["angle_deg"] + [f"distance_ft_at_y0_mass_{mass:.1f}g" for mass in masses_for_range]
            writer.writerow(header)

            range_lookup = {mass: {angle: dist for angle, dist in data} for mass, data in ranges_by_mass.items()}
            for theta in ANGLES:
                row = [theta]
                for mass in masses_for_range:
                    dist = range_lookup.get(mass, {}).get(theta)
                    row.append(dist if dist is not None else "")
                writer.writerow(row)

        range_fig, range_ax = plt.subplots()
        for mass in masses_for_range:
            mass_data = ranges_by_mass.get(mass, [])
            if not mass_data:
                continue
            angles_series = [row[0] for row in mass_data]
            distances_series = [row[1] for row in mass_data]
            launch_speed = mass_launch_speeds.get(mass)
            label = f"mass = {mass:.1f} g"
            if launch_speed is not None:
                label += f" (v0 = {launch_speed:.1f} fps)"
            range_ax.plot(angles_series, distances_series, linestyle='-', label=label)
        range_ax.set_xlabel("Launch angle (deg)")
        range_ax.set_ylabel("Range (ft)")
        mass_label = ", ".join(
            f"{mass:.1f} g" if mass_launch_speeds.get(mass) is None
            else f"{mass:.1f} g @ {mass_launch_speeds[mass]:.1f} fps"
            for mass in masses_for_range
        )
        range_ax.set_title(
            f"Range at Muzzle Height vs Launch Angle (mass = {mass_label}; Cd = {CD})"
        )
        range_ax.grid(True)
        range_ax.set_xlim(left=0.0)
        range_ax.set_ylim(bottom=0.0)
        range_ax.legend(title="Mass")
        range_fig.tight_layout()
        range_plot_path = "nerf-exterior-ballistics-range.png"
        range_fig.savefig(range_plot_path, dpi=180)
        print(f"# Wrote {range_csv_path}")
        print(f"# Wrote {range_plot_path}")

if __name__ == "__main__":
    main()
