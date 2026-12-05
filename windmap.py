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
    for i in range(0, len(lats) - step, 2 * step):
        du = lons[i + step] - lons[i]
        dv = lats[i + step] - lats[i]
        start, end = (lons[i], lats[i]), (lons[i + step], lats[i + step])
        segments.append((start, end, math.sqrt(du ** 2 + dv ** 2)))
    speeds = [speed for _, _, speed in segments]

    norm = mcolors.Normalize(vmin=min(speeds), vmax=max(speeds))
    cmap = plt.get_cmap("viridis")

    for start, end, speed in segments:
        ax.add_patch(mpatches.FancyArrowPatch(
            start, end, arrowstyle="->", mutation_scale=18,
            linewidth=2.5, color=cmap(norm(speed))))

    # Fit limits around the drawn arrows (add_patch does not autoscale) with
    # a 5% margin. The aspect makes 1 km look the same both ways: a degree
    # of longitude is cos(latitude) as long as a degree of latitude.
    # adjustable="box" shrinks the plot box to fit the track; "datalim"
    # would instead pad the narrow longitude range with empty space.
    xs = [pt[0] for seg in segments for pt in seg[:2]]
    ys = [pt[1] for seg in segments for pt in seg[:2]]
    ax.update_datalim(list(zip(xs, ys)))
    ax.margins(0.05)
    ax.autoscale_view()
    mean_lat = (min(ys) + max(ys)) / 2
    ax.set_aspect(1 / math.cos(math.radians(mean_lat)), adjustable="box")
    ax.xaxis.set_major_formatter(mticker.ScalarFormatter(useOffset=False))
    ax.yaxis.set_major_formatter(mticker.ScalarFormatter(useOffset=False))

    # Optional: uncomment the next two lines to force exact 0.25-deg tick spacing
    # ax.xaxis.set_major_locator(mticker.MultipleLocator(0.25))
    # ax.yaxis.set_major_locator(mticker.MultipleLocator(0.25))

    fig.colorbar(cm.ScalarMappable(norm=norm, cmap=cmap), ax=ax,
                 label="Step magnitude (deg) - proxy for wind speed")

    ax.set(xlabel="Longitude", ylabel="Latitude",
           title=f"{title} (step={step}, ~{len(segments)} arrows)")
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