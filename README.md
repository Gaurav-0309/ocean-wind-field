# SAR Ocean Wind Field Estimation API

An end-to-end, API-driven software pipeline for estimating high-resolution ocean wind fields directly from Sentinel-1 Synthetic Aperture Radar (SAR) imagery. This project utilizes a hybrid approach, combining a Deep Learning architecture (ResNet-18) for wind direction retrieval with an empirical physical inversion model (CMOD5N) for wind speed calculation.

**Author:** Gaurav

## 🚀 Features

* **Automated Data Ingestion:** Dynamically fetches Sentinel-1 VV-polarized SAR imagery via the Google Earth Engine (GEE) Python API using a spatial bounding box and temporal window.
* **Deep Learning Inference:** Utilizes a custom ResNet-18 (M64RN4) convolutional neural network to bypass speckle noise and extract aliased macro-structural wind direction from 2km morphology patches.
* **Physics-Based Inversion:** Implements CMOD5N empirical math to calculate localized absolute wind velocity based on radar backscatter intensity ($\sigma_0$).
* **FastAPI Web Server:** Fully containerized logic within a high-performance, asynchronous web server featuring automated Swagger UI documentation.
* **Publication-Ready Mapping:** Automatically generates georeferenced Cartesian vector maps with Z-order landmass masking using Cartopy.

## 📂 Repository Structure

\`\`\`text
Ocean_Wind_API/
│
├── data/
│   ├── processed/          # Temporary storage for downloaded GEE .tif files
│   └── output/             # Generated Cartopy vector maps (.png)
│
├── models/
│   └── checkpoint_best.pt  # Pre-trained ResNet-18 M64RN4 weights
│
├── app.py                  # Main FastAPI application and routing
├── gee_fetcher.py          # Google Earth Engine data extraction module
├── resnet_predictor.py     # PyTorch ML inference and CMOD5N physics engine
├── map_plotter.py          # Matplotlib/Cartopy visualization generator
└── README.md               # Project documentation
\`\`\`

## 🛠️ Prerequisites

To run this API locally, you must have the following installed:
* Python 3.8+
* A registered Google Earth Engine Account

## ⚙️ Installation & Setup

**1. Clone or Download the Repository**
Navigate to your desired directory and open a terminal inside the project folder.

**2. Install Required Dependencies**
Install the necessary Python libraries for mapping, machine learning, and web serving:
\`\`\`bash
pip install fastapi uvicorn earthengine-api geemap pandas numpy matplotlib cartopy rasterio torch torchvision
\`\`\`

**3. Authenticate Google Earth Engine**
Before running the API for the first time, you must link your local environment to your Google Cloud account:
\`\`\`bash
earthengine authenticate
\`\`\`
*(Follow the prompt in your web browser to generate and paste the token).*

## 💻 Running the API

Start the Uvicorn ASGI server from your terminal:
\`\`\`bash
uvicorn app:app --reload
\`\`\`

Once the server initializes, open your web browser and navigate to the interactive Swagger UI dashboard:
**http://127.0.0.1:8000/docs**

## 🗺️ Usage Example

From the `/docs` dashboard, expand the `POST /generate_map` endpoint, click **Try it out**, and provide a JSON payload with your target date and Longitude/Latitude bounding box (e.g., the coast of Tamil Nadu):

\`\`\`json
{
  "target_date": "2025-10-01",
  "lon_min": 79.0,
  "lat_min": 9.0,
  "lon_max": 79.5,
  "lat_max": 9.5
}
\`\`\`

Click **Execute**. The API will silently fetch the data, process the AI predictions, and return a JSON response containing a download link to your newly generated, high-resolution wind vector map.

## 📚 Acknowledgments
* Sentinel-1 SAR data provided by the Copernicus Programme via Google Earth Engine.
* Neural Network architecture inspired by M64RN4 aliased wind direction retrieval studies.
* Coastline shapefiles provided by Natural Earth.