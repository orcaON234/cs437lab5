"""
Program 3 (Bonus): Sensor Data Analysis
Joins sensor_data.csv (pressure, temperature, humidity, vertical speed)
with gps_data.csv on time_s and checks the sensors against each other
and against the International Standard Atmosphere (ISA):

  1. Flight phases from vertical speed (ascent / float / descent).
  2. Temperature lapse rate dT/dz by least squares on GPS altitude.
  3. Barometric altitude from pressure (ISA and hypsometric forms)
     compared with GPS altitude.
  4. Reported vertical speed compared with the derivative of GPS altitude.
  5. Humidity profile and where the sensor saturates at 0 %.
  6. A 1-D Kalman filter fusing GPS altitude, barometric altitude and
     vertical speed (the improvement asked about in question 3).

Run:  uv run sensor_analysis.py
Outputs: sensor_timeseries.png, sensor_profiles.png, altitude_fusion.png,
and a metrics summary on stdout.
"""

import numpy as np
import matplotlib.pyplot as plt

# ISA constants (troposphere)
P0 = 1013.25       # sea-level pressure, hPa
T0 = 288.15        # sea-level temperature, K
L_ISA = 0.0065     # lapse rate, K/m
G = 9.80665        # gravity, m/s^2
R_D = 287.05       # specific gas constant of dry air, J/(kg K)


def rms(x):
    return np.sqrt(np.mean(x ** 2))


def linfit(x, y):
    """Least-squares line y = a x + b; returns (a, b, r^2)."""
    a, b = np.polyfit(x, y, 1)
    return a, b, 1.0 - (y - (a * x + b)).var() / y.var()


def isa_altitude(p_hpa, p_ref=P0):
    """Pressure altitude (m) from the ISA tropospheric formula."""
    return (T0 / L_ISA) * (1.0 - (p_hpa / p_ref) ** (R_D * L_ISA / G))


def hypsometric_altitude(p_hpa, t_c):
    """
    Altitude (m) above the first sample from the hypsometric equation
    dz = (R_d T / g) ln(p1 / p2), summed layer by layer with the measured
    layer-mean temperature instead of the ISA profile. Valid only while p
    is monotonic (ascent), since each layer's thickness comes from the
    pressure step.
    """
    t_mean = 0.5 * (t_c[1:] + t_c[:-1]) + 273.15
    dz = (R_D * t_mean / G) * np.log(p_hpa[:-1] / p_hpa[1:])
    return np.concatenate([[0.0], np.cumsum(dz)])


def kalman_altitude(t, z_gps, z_baro, vz, sigma_gps, sigma_baro,
                    sigma_acc, sigma_v=0.3):
    """
    1-D constant-velocity Kalman filter, state x = [z, v].
    Measurements each step: GPS altitude, barometric altitude and the
    vertical-speed sensor, with standard deviations sigma_gps,
    sigma_baro and sigma_v. Process noise is white acceleration with
    std sigma_acc. Returns the filtered [z, v] per sample.
    """
    H = np.array([[1.0, 0.0], [1.0, 0.0], [0.0, 1.0]])
    Rm = np.diag([sigma_gps, sigma_baro, sigma_v]) ** 2
    x, P = np.array([z_gps[0], 0.0]), np.diag([100.0, 1.0])
    out = [x]
    for k in range(1, len(t)):
        dt = t[k] - t[k - 1]
        F = np.array([[1.0, dt], [0.0, 1.0]])
        Q = sigma_acc ** 2 * np.array([[dt ** 4 / 4, dt ** 3 / 2],
                                       [dt ** 3 / 2, dt ** 2]])
        x, P = F @ x, F @ P @ F.T + Q
        K = P @ H.T @ np.linalg.inv(H @ P @ H.T + Rm)
        x = x + K @ (np.array([z_gps[k], z_baro[k], vz[k]]) - H @ x)
        P = (np.eye(2) - K @ H) @ P
        out.append(x)
    return np.array(out)


def shade_phases(ax, t_end):
    """Shade ascent / unstable float / descent (minutes, read off the plot)."""
    for a, b, c in ((0, 45, "tab:green"), (45, 100, "tab:orange"),
                    (100, t_end, "tab:blue")):
        ax.axvspan(a, b, color=c, alpha=0.08)


def main():
    s = np.genfromtxt("sensor_data.csv", delimiter=",", names=True)
    g = np.genfromtxt("gps_data.csv", delimiter=",", names=True)
    assert np.array_equal(s["time_s"], g["time_s"]), "time bases differ"

    t, z = s["time_s"], g["altitude_m"]
    p, temp = s["pressure_hPa"], s["temperature_C"]
    rh, vz = s["humidity_percent"], s["vertical_speed_mps"]
    print(f"samples: {len(t)}, dt = {np.diff(t).min():.0f}-{np.diff(t).max():.0f} s, "
          f"span = {t[-1] / 3600:.2f} h")

    # 1. Flight phases (boundaries picked from the vertical-speed plot)
    i_top = int(np.argmax(z))
    asc, flt, dsc = t <= 2700, (t > 2700) & (t <= 6000), t > 6600
    print("\n[phases]")
    print(f"  max GPS altitude {z[i_top]:.0f} m at t = {t[i_top]:.0f} s "
          f"(p = {p[i_top]:.1f} hPa, T = {temp[i_top]:.1f} C)")
    print(f"  steady ascent 0-2700 s: mean vz = {vz[asc][1:].mean():.2f} m/s, "
          f"std = {vz[asc][1:].std():.2f}")
    print(f"  2700-6000 s: mean vz = {vz[flt].mean():.2f} m/s, "
          f"std = {vz[flt].std():.2f}  (oscillating)")
    print(f"  after 6600 s: mean vz = {vz[dsc].mean():.2f} m/s, "
          f"final alt = {z[-1]:.0f} m")

    # 2. Lapse rate
    a, b, r2 = linfit(z, temp)
    t_isa = 15.0 - L_ISA * z
    print("\n[temperature]")
    print(f"  T = {b:.2f} C {a * 1000:+.2f} C/km * z   (r^2 = {r2:.5f})")
    print(f"  ISA lapse rate is -6.50 C/km, ISA surface 15.0 C")
    print(f"  max |T - T_ISA(z)| = {np.abs(temp - t_isa).max():.2f} C")

    # 3. Barometric altitude
    z_isa = isa_altitude(p, p_ref=p[0])
    d = z_isa - z
    a_p, _, r2_p = linfit(z, np.log(p))
    print("\n[pressure -> altitude]")
    print(f"  ISA altitude - GPS altitude: mean {d.mean():+.1f} m, "
          f"RMS {rms(d):.1f} m, max |.| {np.abs(d).max():.1f} m")
    print(f"  ascent only: RMS {rms(d[asc]):.1f} m; after 2700 s: RMS {rms(d[~asc]):.1f} m")
    print(f"  hypsometric (measured T), ascent: RMS "
          f"{rms(hypsometric_altitude(p[asc], temp[asc]) - z[asc]):.1f} m")
    print(f"  ln p vs z: scale height H = {-1 / a_p:.0f} m (r^2 = {r2_p:.5f})")

    # 4. Vertical speed vs GPS; integrating vz shows dead-reckoning drift
    vz_gps = np.gradient(z, t)
    z_int = np.concatenate([[0], np.cumsum(0.5 * (vz[1:] + vz[:-1]) * np.diff(t))])
    print("\n[vertical speed]")
    print(f"  sensor vs d(z_gps)/dt: corr = {np.corrcoef(vz, vz_gps)[0, 1]:.3f}, "
          f"RMS diff = {rms(vz - vz_gps):.2f} m/s")
    print(f"  integrated vz at end: {z_int[-1]:.0f} m vs GPS {z[-1]:.0f} m "
          f"(drift {z_int[-1] - z[-1]:+.0f} m)")

    # 5. Humidity
    wet = rh > 0
    i_dry = int(np.argmax(~wet))
    a_h, b_h, r2_h = linfit(z[wet], rh[wet])
    print("\n[humidity]")
    print(f"  RH = {b_h:.1f} % {a_h * 1000:+.2f} %/km * z (r^2 = {r2_h:.5f}) while > 0")
    print(f"  first 0 % reading at t = {t[i_dry]:.0f} s, z = {z[i_dry]:.0f} m, "
          f"T = {temp[i_dry]:.1f} C; {np.sum(~wet)} of {len(t)} samples are 0 %")

    # 6. Kalman fusion: GPS sigma is a typical receiver's vertical error,
    #    baro sigma comes from the ascent residual.
    z_kf = kalman_altitude(t, z, z_isa, vz, sigma_gps=15.0,
                           sigma_baro=rms(d[asc]), sigma_acc=0.05)[:, 0]
    rough = lambda x: rms(np.diff(x, 2))
    print("\n[kalman fusion]")
    print(f"  roughness (RMS 2nd difference): GPS {rough(z):.2f} m, "
          f"ISA-baro {rough(z_isa):.2f} m, fused {rough(z_kf):.2f} m")

    # Figures
    tm = t / 60
    fig, ax = plt.subplots(5, 1, figsize=(9, 11), sharex=True)
    for axi, y, lab in zip(ax, (z, p, temp, rh, vz),
                           ("GPS altitude (m)", "Pressure (hPa)", "Temperature (°C)",
                            "Humidity (%)", "Vertical speed (m/s)")):
        axi.plot(tm, y, lw=1.4)
        axi.set_ylabel(lab)
        axi.grid(alpha=0.4)
        shade_phases(axi, tm[-1])
    ax[4].plot(tm, vz_gps, lw=1, ls="--", label="d(GPS alt)/dt")
    ax[4].legend(loc="lower left")
    ax[-1].set_xlabel("Time (min)")
    ax[0].set_title("Sensor time series (shaded: ascent / unstable float / descent)")
    fig.tight_layout()
    fig.savefig("sensor_timeseries.png", dpi=150)
    plt.close(fig)

    zz = np.linspace(0, z.max(), 50)
    fig, ax = plt.subplots(1, 3, figsize=(13, 5), sharey=True)
    profiles = [
        (temp, z, "measured", t_isa, z, "ISA (-6.5 °C/km)", "Temperature (°C)"),
        (p, z, "GPS altitude", p, z_isa, "ISA pressure altitude", "Pressure (hPa)"),
        (rh, z, "measured", np.clip(a_h * zz + b_h, 0, None), zz,
         "linear fit (clipped)", "Relative humidity (%)"),
    ]
    for axi, (x, y, lab, xm, ym, mlab, xlab) in zip(ax, profiles):
        axi.scatter(x, y, s=8, label=lab)
        axi.plot(xm, ym, "r--", label=mlab)
        axi.set_xlabel(xlab)
        axi.legend()
        axi.grid(alpha=0.4)
    ax[0].set_ylabel("GPS altitude (m)")
    fig.suptitle("Vertical profiles vs GPS altitude")
    fig.tight_layout()
    fig.savefig("sensor_profiles.png", dpi=150)
    plt.close(fig)

    fig, ax = plt.subplots(2, 1, figsize=(9, 7), sharex=True)
    ax[0].plot(tm, z, lw=1, label="GPS")
    ax[0].plot(tm, z_isa, lw=1, label="Barometric (ISA)")
    ax[0].plot(tm, z_kf, lw=2, color="k", label="Kalman fused")
    ax[1].plot(tm, d, lw=1, label="Barometric - GPS")
    ax[1].plot(tm, z_kf - z, lw=1, label="Fused - GPS")
    ax[0].set_ylabel("Altitude (m)")
    ax[1].set(ylabel="Difference (m)", xlabel="Time (min)")
    for axi in ax:
        axi.legend()
        axi.grid(alpha=0.4)
    fig.tight_layout()
    fig.savefig("altitude_fusion.png", dpi=150)
    plt.close(fig)


if __name__ == "__main__":
    main()
