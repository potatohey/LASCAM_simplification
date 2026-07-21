import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import math
from matplotlib.cm import ScalarMappable
import geopandas as gpd
from matplotlib.colors import LinearSegmentedColormap, Normalize, to_rgba


# Load Excel file
file = "LargeSample.xlsx"
xls = pd.ExcelFile(file)

# Store results
split_trotter_data = []
nse_bias_data = []
labels = []

# Loop through sheets
sheets = sorted(xls.sheet_names, reverse=True)  # 22pars → 12pars

for sheet in sheets:
    df = pd.read_excel(xls, sheet_name=sheet, header=0)
    
    # Get last two rows
    last_two = df.tail(2)
    
    # Row names assumed in first column
    split_row = last_two.iloc[0, 1:]  # Skip first column (parameter name)
    nse_row = last_two.iloc[1, 1:]
    
    # Convert to numeri
    split_trotter_data.append(split_row)
    nse_bias_data.append(nse_row)
    
    labels.append(sheet)

# -------------------
# Figure 1: Split-Trotter
# -------------------
plt.figure(figsize=(6,4))
plt.boxplot(split_trotter_data, labels=labels, 
            patch_artist=True, showfliers=False,
            boxprops=dict(facecolor=to_rgba("#1F77B4", alpha=0.65), edgecolor='k'),
            medianprops=dict(color='k'),
            whiskerprops=dict(color='k'),
            capprops=dict(color='k'),
            flierprops=dict(markeredgecolor='k'))
plt.title("76 SWWA catchments", fontsize=13)
plt.ylabel("Split-Trotter", fontsize=13)
plt.ylim(top=1)
plt.xticks(rotation=45)
plt.grid(axis="y", linestyle="--", alpha=0.3)
plt.tight_layout()
plt.show()

# -------------------
# Figure 2: NSE-Bias
# -------------------
plt.figure(figsize=(6,4))
plt.boxplot(nse_bias_data, labels=labels, 
            patch_artist=True, showfliers=False,
            boxprops=dict(facecolor=to_rgba("#FF7F0E", alpha=0.65), edgecolor='k'),
            medianprops=dict(color='k'),
            whiskerprops=dict(color='k'),
            capprops=dict(color='k'),
            flierprops=dict(markeredgecolor='k'))
plt.title("76 SWWA catchments", fontsize=13)
plt.ylabel("NSE-Bias", fontsize=13)
plt.ylim(top=1)
plt.xticks(rotation=45)
plt.grid(axis="y", linestyle="--", alpha=0.3)
plt.tight_layout()
plt.show()





#----------------------------one figure-------------------------------------
fig, axes = plt.subplots(2, 1, figsize=(6, 7), sharex=True)

# -------------------
# Top: Split-Trotter
# -------------------
axes[0].boxplot(
    split_trotter_data,
    patch_artist=True,
    showfliers=False,
    manage_ticks=False,
    boxprops=dict(facecolor=to_rgba("#1F77B4", alpha=0.65), edgecolor='k'),
    medianprops=dict(color='k'),
    whiskerprops=dict(color='k'),
    capprops=dict(color='k'),
    flierprops=dict(markeredgecolor='k')
)

axes[0].set_ylabel("Split-Trotter", fontsize=13)
axes[0].set_ylim(top=1)
axes[0].grid(axis="y", linestyle="--", alpha=0.3)
axes[0].set_title("76 SWWA catchments", fontsize=13)

# -------------------
# Bottom: NSE-Bias
# -------------------
axes[1].boxplot(
    nse_bias_data,
    labels=labels,
    patch_artist=True,
    showfliers=False,
    boxprops=dict(facecolor=to_rgba("#FF7F0E", alpha=0.65), edgecolor='k'),
    medianprops=dict(color='k'),
    whiskerprops=dict(color='k'),
    capprops=dict(color='k'),
    flierprops=dict(markeredgecolor='k')
)

axes[1].set_ylabel("NSE-Bias", fontsize=13)
axes[1].set_ylim(top=1)
axes[1].grid(axis="y", linestyle="--", alpha=0.3)

axes[1].tick_params(axis="x", labelrotation=45)
axes[0].text( 0.02, 0.04, "(a)", 
             transform=axes[0].transAxes, 
             fontsize=13, fontweight="bold", 
             ha="left", va="bottom" )
axes[1].text( 0.02, 0.04, "(b)", 
             transform=axes[1].transAxes, 
             fontsize=13, fontweight="bold", 
             ha="left", va="bottom" )
plt.tight_layout()
plt.show()



#-----------------------------------------Spatial plot----------------------------

gdf = gpd.read_file("spatial/UoM_Catchments_V1.shp")
xls = pd.ExcelFile("LargeSample.xlsx")
aus = gpd.read_file("spatial/Australia_boundaries.shp")
# make sure CRS matches
aus = aus.to_crs(gdf.crs)

vmin, vmax = -0.5, 1

# zero position in the colorbar
zero_pos = (0 - vmin) / (vmax - vmin)

# red below zero, white at zero, blue above zero
cmap = LinearSegmentedColormap.from_list(
    "red_white_blue_asymmetric",
    [
        (0.0, "#b2182b"),        # -0.5 = red
        (zero_pos, "#ffffff"),   # 0 = white
        (1.0, "#2166ac")         # 1 = blue
    ]
)

norm = Normalize(vmin=vmin, vmax=vmax)

sheets = ['22pars', '19pars', '17pars', '15pars', '14pars', '13pars']
n = len(sheets)

# --- layout (e.g. 3 columns) ---
ncols = 3
nrows = math.ceil(n / ncols)

fig, axes = plt.subplots(nrows, ncols, figsize=(3*ncols, 3*nrows))
axes = axes.flatten()

for i, sheet in enumerate(sheets):
    ax = axes[i]

    df = pd.read_excel(xls, sheet_name=sheet)

    row = df[df.iloc[:, 0].str.contains("Split", case=False)].iloc[0]

    values = {
        int(col.split("_")[1]): max(row[col], vmin)
        for col in df.columns[1:]
    }

    gdf["value"] = gdf["Id"].map(values)

    # --- background ---
    aus.plot(
        ax=ax,
        color="white",
        edgecolor="black",
        linewidth=0.6,
        zorder=0
    )

    # --- catchments ---
    gdf.plot(
        column="value",
        cmap=cmap,
        norm=norm,
        ax=ax,
        edgecolor="black",
        linewidth=0.3,
        zorder=1
    )

    # --- zoom ---
    xmin, ymin, xmax, ymax = gdf.total_bounds
    xpad = (xmax - xmin) * 0.05
    ypad = (ymax - ymin) * 0.05

    ax.set_xlim(xmin - xpad, xmax + xpad)
    ax.set_ylim(ymin - ypad, ymax + ypad)

    ax.set_title(sheet, fontsize=14)
    ax.axis("off")

# remove empty subplots
for j in range(i + 1, len(axes)):
    fig.delaxes(axes[j])

# --- shared colorbar ---
sm = ScalarMappable(norm=norm, cmap=cmap)
sm.set_array([])

cbar = fig.colorbar(
    sm,
    ax=axes,
    orientation='horizontal',
    fraction=0.03,
    pad=0.05,
    aspect=35,
    extend='min'
)

cbar.set_ticks([-0.5, 0, 0.5, 1])
cbar.ax.tick_params(labelsize=12)
cbar.set_label("Split Trotter", fontsize=15)

plt.tight_layout(rect=[0, 0.15, 1, 1])
plt.show()



#-------------------NSE Bias--------------------------

cmap = LinearSegmentedColormap.from_list(
    "purple_white_green_asymmetric",
    [
        (0.0, "#440154"),        # -0.5 = purple
        (zero_pos, "#ffffff"),   # 0 = white
        (1.0, "#1a9850")         # 1 = green
    ]
)

norm = Normalize(vmin=vmin, vmax=vmax)

sheets = ['22pars', '19pars', '17pars', '15pars', '14pars', '13pars']
n = len(sheets)

# --- layout (e.g. 3 columns) ---
ncols = 3
nrows = math.ceil(n / ncols)

fig, axes = plt.subplots(nrows, ncols, figsize=(3*ncols, 3*nrows))
axes = axes.flatten()

for i, sheet in enumerate(sheets):
    ax = axes[i]

    df = pd.read_excel(xls, sheet_name=sheet)

    row = df[df.iloc[:, 0].str.contains("NSE", case=False)].iloc[0]

    values = {
        int(col.split("_")[1]): max(row[col], vmin)
        for col in df.columns[1:]
    }

    gdf["value"] = gdf["Id"].map(values)

    # --- background ---
    aus.plot(
        ax=ax,
        color="white",
        edgecolor="black",
        linewidth=0.6,
        zorder=0
    )

    # --- catchments ---
    gdf.plot(
        column="value",
        cmap=cmap,
        norm=norm,
        ax=ax,
        edgecolor="black",
        linewidth=0.3,
        zorder=1
    )

    # --- zoom ---
    xmin, ymin, xmax, ymax = gdf.total_bounds
    xpad = (xmax - xmin) * 0.05
    ypad = (ymax - ymin) * 0.05

    ax.set_xlim(xmin - xpad, xmax + xpad)
    ax.set_ylim(ymin - ypad, ymax + ypad)

    ax.set_title(sheet, fontsize=14)
    ax.axis("off")

# remove empty subplots
for j in range(i + 1, len(axes)):
    fig.delaxes(axes[j])

# --- shared colorbar ---
sm = ScalarMappable(norm=norm, cmap=cmap)
sm.set_array([])

cbar = fig.colorbar(
    sm,
    ax=axes,
    orientation='horizontal',
    fraction=0.03,
    pad=0.05,
    aspect=35,
    extend='min'
)

cbar.set_ticks([-0.5, 0, 0.5, 1])
cbar.ax.tick_params(labelsize=12)
cbar.set_label("NSE Bias", fontsize=15)

plt.tight_layout(rect=[0, 0.15, 1, 1])
plt.show()