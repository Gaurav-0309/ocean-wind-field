import matplotlib
# CRITICAL FIX FOR APIs: We must set the backend to 'Agg'. 
# This tells Matplotlib to draw the image in the background instead of trying 
# to open a popup window on the server, which would crash the API!
matplotlib.use('Agg') 

import matplotlib.pyplot as plt
import cartopy.crs as ccrs
import cartopy.feature as cfeature
import numpy as np
import os
import uuid

def create_vector_map(df, output_dir="data/output"):
    """
    Takes a DataFrame of wind vectors, plots them on a Cartopy map,
    and saves the image for the API to serve.
    """
    print("Generating visual map output...")
    os.makedirs(output_dir, exist_ok=True)
    
   # Check if the dataframe is empty
    if df.empty:
        print("Error: Empty DataFrame received. Cannot plot map.")
        return None
        
    # CRITICAL FIX: Drop any rows that accidentally contain NaNs before plotting
    df = df.dropna()

    # Extract coordinates and math components
    X = df['lon'].values
    Y = df['lat'].values
    speed = df['wind_speed'].values
    direction = df['direction_deg'].values
    
    # Calculate vector components (U, V)
    dir_rad = np.radians(direction)
    U = speed * np.sin(dir_rad)
    V = speed * np.cos(dir_rad)
    
    # Build Map Figure
    fig = plt.figure(figsize=(12, 10), dpi=150)
    ax = plt.axes(projection=ccrs.PlateCarree())
    
    # Dynamically set the bounding box based on the data points
    # Dynamically set the bounding box (safely ignoring NaNs)
    buffer = 0.1
    ax.set_extent([np.nanmin(X) - buffer, np.nanmax(X) + buffer, np.nanmin(Y) - buffer, np.nanmax(Y) + buffer])

    # Z-ORDER LAND MASKING (The trick we perfected!)
    ax.add_feature(cfeature.LAND.with_scale('10m'), facecolor='black', zorder=5)
    ax.add_feature(cfeature.COASTLINE.with_scale('10m'), edgecolor='white', linewidth=0.5, zorder=6)

    # Gridline formatting
    gl = ax.gridlines(draw_labels=True, color='gray', alpha=0.5, linestyle='--')
    gl.top_labels = False
    gl.right_labels = False

    # Draw the wind direction arrows
    quiver = ax.quiver(X, Y, U, V, speed, 
                       cmap='jet', scale=200, width=0.003, headwidth=4, zorder=4, 
                       transform=ccrs.PlateCarree())

    # Legend
    cbar = plt.colorbar(quiver, ax=ax, orientation='horizontal', pad=0.06, aspect=40)
    cbar.set_label('Estimated Wind Velocity (m/s)', fontsize=12, fontweight='bold')

    # Main Heading
    plt.title(f"SAR Ocean Wind Field Estimation (Hybrid AI Model)", 
              fontsize=15, pad=20, fontweight='bold')

    # Generate a unique filename so multiple API requests don't overwrite each other
    unique_id = str(uuid.uuid4())[:8]
    output_filename = f"wind_map_{unique_id}.png"
    output_filepath = os.path.join(output_dir, output_filename)

    # Export the generated visual asset
    plt.savefig(output_filepath, bbox_inches='tight')
    plt.close(fig) # Clear memory after saving!

    print(f"Map successfully saved to {output_filepath}")
    
    return output_filepath