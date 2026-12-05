"""
Program 1: Wind Direction Map
Reads gps_data.csv and plots the balloon's route with bold arrows
showing direction of travel. Arrows are colored by speed.
"""

import csv
import math
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import matplotlib.colors as mcolors
import matplotlib.cm as cm


def load_gps(path):
    """
    Load GPS data from a CSV file.
    Reads the file and extracts the times, latitude, and longitude
    columns into separate lists.

    Args:
        path (str): Path to the GPS CSV file.

    Returns:
        times (list): List of timestamps in seconds.
        lats (list): List of latitude values.
        lons (list): List of longitude values.
    """
    times, lats, lons = [], [], []
    with open(path, newline="") as f:
        reader = csv.DictReader(f)
        for row in reader:
            times.append(float(row["time_s"]))
            lats.append(float(row["latitude"]))
            lons.append(float(row["longitude"]))
    return times, lats, lons


def plot_wind_map(lats, lons, step, title, out_path):
    """
    Plot a wind direction map showing the balloon's route with arrows.

    Args:
        lats (list): List of latitude values from GPS data.
        lons (list): List of longitude values from GPS data.
        step (int): Number of rows between arrow start and end.
        title (str): Title for the plot.
        out_path (str): File path to save the output figure.
    """
    # Create a figure and axis
    fig, ax = plt.subplots(figsize=(8, 6))

    # Build non-overlapping arrow segments and compute speed magnitudes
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

    # Normalize speeds and get the "viridis" colormap
    norm = mcolors.Normalize(vmin=min(speeds), vmax=max(speeds))
    cmap = plt.get_cmap("viridis")

    # Draw each arrow using FancyArrowPatch
    for start, end, speed in segments:
        color = cmap(norm(speed))
        arrow = mpatches.FancyArrowPatch(
            start,
            end,
            arrowstyle="->",
            mutation_scale=15,
            linewidth=2.5,
            color=color,
        )
        ax.add_patch(arrow)

    # Set axis limits with padding (add_patch does not auto-scale axes)
    lon_pad = (max(lons) - min(lons)) * 0.1 or 0.05
    lat_pad = (max(lats) - min(lats)) * 0.1 or 0.05
    ax.set_xlim(min(lons) - lon_pad, max(lons) + lon_pad)
    ax.set_ylim(min(lats) - lat_pad, max(lats) + lat_pad)

    # Add a colorbar using ScalarMappable
    sm = cm.ScalarMappable(norm=norm, cmap=cmap)
    sm.set_array([])
    cbar = fig.colorbar(sm, ax=ax)
    cbar.set_label("Step magnitude (deg) - proxy for wind speed")

    # Set axis labels, title, aspect ratio, and grid
    ax.set_xlabel("Longitude")
    ax.set_ylabel("Latitude")
    ax.set_title(f"{title} (step={step}, {len(segments)} arrows)")
    ax.set_aspect("equal", adjustable="box")
    ax.grid(True, linestyle="--", alpha=0.5)

    # Save the figure
    plt.savefig(out_path, dpi=150, bbox_inches="tight")
    plt.close(fig)


def main():
    """
    Main function that loads GPS data and generates the wind map.
    """
    # Load GPS data from the provided CSV file
    times, lats, lons = load_gps("gps_data.csv")

    # Generate wind direction map
    plot_wind_map(
        lats,
        lons,
        step=10,
        title="Wind Direction Map",
        out_path="wind_map.png",
    )


if __name__ == "__main__":
    main()