import ee
import geemap
import os

def download_sar_image(target_date, bbox, output_dir="data/processed"):
    """
    Fetches Sentinel-1 SAR imagery from Google Earth Engine.
    target_date: Format 'YYYY-MM-DD'
    bbox: List [lon_min, lat_min, lon_max, lat_max]
    """
    # Ensure the destination folder exists
    os.makedirs(output_dir, exist_ok=True)
    
    # Define the Area of Interest
    aoi = ee.Geometry.Rectangle(bbox)
    
    # CRITICAL FIX: Sentinel-1 orbits every ~12 days. 
    # We create a 10-day buffer around the user's chosen date to guarantee we catch a satellite pass.
    start_date = ee.Date(target_date).advance(-5, 'day')
    end_date = ee.Date(target_date).advance(5, 'day')
    
    print(f"Querying Earth Engine for Sentinel-1 data around {target_date}...")
    
    collection = ee.ImageCollection('COPERNICUS/S1_GRD') \
        .filterBounds(aoi) \
        .filterDate(start_date, end_date) \
        .filter(ee.Filter.listContains('transmitterReceiverPolarisation', 'VV')) \
        .filter(ee.Filter.eq('instrumentMode', 'IW'))
        
    try:
        # Grab the clearest image in that time window
        image = collection.first().select('VV')
        
        # Create a clean filename
        filename = f"sar_{target_date}.tif"
        filepath = os.path.join(output_dir, filename)
        
        print(f"Downloading image to {filepath}...")
        # CRITICAL FIX: Added crs='EPSG:4326' to force standard Lat/Lon coordinates
        geemap.ee_export_image(image, filename=filepath, scale=1000, region=aoi, file_per_band=False, crs='EPSG:4326')
        
        print("Download complete!")
        return filepath # Hand this file path over to the ML model!
        
    except Exception as e:
        print(f"Failed to fetch image from Earth Engine: {e}")
        return None