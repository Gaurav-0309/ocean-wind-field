from fastapi import FastAPI, HTTPException
from pydantic import BaseModel
from fastapi.responses import FileResponse
import ee
import os

# Import your custom pipeline modules!
import gee_fetcher
import resnet_predictor
import map_plotter

# 1. Initialize the API Server
app = FastAPI(
    title="SAR Ocean Wind Field API",
    description="End-to-end pipeline for predicting ocean wind vectors from Sentinel-1 SAR using ResNet-18 and CMOD5N.",
    version="1.0.0"
)

# Initialize Google Earth Engine on startup
try:
    # Replace 'your-gee-project' with your actual Google Cloud Project ID if needed
    ee.Initialize(project='wind-field-vector') 
    print("✅ Earth Engine Initialized Successfully")
except Exception as e:
    print(f"⚠️ Earth Engine Initialization Warning: {e}")

# 2. Define the exact input format the user must send
class WindRequest(BaseModel):
    target_date: str       # Format: YYYY-MM-DD
    lon_min: float         # e.g., 79.0
    lat_min: float         # e.g., 9.0
    lon_max: float         # e.g., 79.5
    lat_max: float         # e.g., 9.5

# 3. Define the API Endpoint
@app.post("/generate_map")
async def generate_wind_map(request: WindRequest):
    print(f"\n--- NEW REQUEST RECEIVED FOR {request.target_date} ---")
    
    # Step A: Fetch from Google Earth Engine
    bbox = [request.lon_min, request.lat_min, request.lon_max, request.lat_max]
    sar_image_path = gee_fetcher.download_sar_image(request.target_date, bbox)
    
    if not sar_image_path:
        raise HTTPException(status_code=404, detail="Could not find Sentinel-1 data for this date and location.")

    # Step B: Run the Deep Learning & CMOD5 Math
    df_vectors = resnet_predictor.predict_wind(sar_image_path)
    
    if df_vectors.empty:
        raise HTTPException(status_code=500, detail="AI prediction failed or returned empty data.")

    # Step C: Plot the Map
    final_map_path = map_plotter.create_vector_map(df_vectors)
    
    if not final_map_path:
        raise HTTPException(status_code=500, detail="Failed to generate the visual map.")

    # Step D: Return the success package!
    return {
        "status": "success",
        "message": "Wind field estimated and mapped successfully.",
        "input_date": request.target_date,
        "vectors_calculated": len(df_vectors),
        "download_url": f"/download_image/{os.path.basename(final_map_path)}"
    }

# 4. Create an endpoint so the user can actually download the generated image
@app.get("/download_image/{filename}")
async def get_image(filename: str):
    file_path = os.path.join("data/output", filename)
    if os.path.exists(file_path):
        return FileResponse(file_path)
    raise HTTPException(status_code=404, detail="Image not found.")