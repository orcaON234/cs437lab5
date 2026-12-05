import csv
import math
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import matplotlib.colors as mcolors
import matplotlib.cm as cm
import matplotlib.ticker as mticker


def load_gps(path):
    times, lats, lons = [], [], []
    with open(path, newline="") as f:
        reader = csv.DictReader(f)
        for row in reader:
            times.append(float(row["time_s"]))
            lats.append(float(row["latitude"]))
            lons.append(float(row["longitude"]))
    return times, lats, lons


def plot_wind_map(lats, lons, step, title, out_path):
    fig, ax = plt.subplots(figsize=(8, 6))

    # Build non-overlapping arrow segments (stride = 2 * step)
    segments = []
    speeds = []
    for i in range(0, len(lats) - step, 2 * step):
        lon_start, lat_start = lons[i], lats[i]
        lon_end, lat_end = lons[i + step], lats[i + step]
        du = lon_end - lon_start
        dv = lat_end - lat_start
        speed = math.sqrt(du ** 2 + dv ** 2)
        segments.append(((lon_start, lat_start), (lon_end, lat_end), speed))
        speeds.append(speed)

    norm = mcolors.Normalize(vmin=min(speeds), vmax=max(speeds))
    cmap = plt.get_cmap("viridis")

    for start, end, speed in segments:
        arrow = mpatches.FancyArrowPatch(
            start,
            end,
            arrowstyle="->",
            mutation_scale=18,
            linewidth=2.5,
            color=cmap(norm(speed)),
        )
        ax.add_patch(arrow)

    # Fit limits tightly around the drawn arrows with Matplotlib's default 5% margin
    xs = [pt[0] for seg in segments for pt in seg[:2]]
    ys = [pt[1] for seg in segments for pt in seg[:2]]
    lon_pad = (max(xs) - min(xs)) * 0.05 or 0.05
    lat_pad = (max(ys) - min(ys)) * 0.05 or 0.05
    ax.set_xlim(min(xs) - lon_pad, max(xs) + lon_pad)
    ax.set_ylim(min(ys) - lat_pad, max(ys) + lat_pad)
    ax.update_datalim(list(zip(xs, ys)))
    ax.margins(0.05)
    ax.autoscale_view()
    ax.set_aspect("equal", adjustable="datalim")
    ax.xaxis.set_major_formatter(mticker.ScalarFormatter(useOffset=False))
    ax.yaxis.set_major_formatter(mticker.ScalarFormatter(useOffset=False))

    # Optional: uncomment the next two lines to force exact 0.25-deg tick spacing
    # ax.xaxis.set_major_locator(mticker.MultipleLocator(0.25))
    # ax.yaxis.set_major_locator(mticker.MultipleLocator(0.25))

    sm = cm.ScalarMappable(norm=norm, cmap=cmap)
    sm.set_array([])
    cbar = fig.colorbar(sm, ax=ax)
    cbar.set_label("Step magnitude (deg) - proxy for wind speed")

    ax.set_xlabel("Longitude")
    ax.set_ylabel("Latitude")
    ax.set_title(f"{title} (step={step}, ~{len(segments)} arrows)")
    ax.grid(True, linestyle="--", alpha=0.5)

    plt.savefig(out_path, dpi=150, bbox_inches="tight")
    plt.close(fig)


def main():
    times, lats, lons = load_gps("gps_data.csv")
    plot_wind_map(
        lats,
        lons,
        step=10,
        title="Wind Direction Map",
        out_path="wind_map.png",
    )


if __name__ == "__main__":
    main()