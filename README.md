# AI-Powered Pothhole Detection & Smart Road Analytics

A Streamlit demo app that detects potholes from aerial/drone imagery using YOLOv8, estimates severity, and visualizes hotspots via interactive maps and clustering.

## Features
- YOLOv8s inference on images/videos
- Severity estimation (Low/Medium/High)
- Folium heatmap visualization
- DBSCAN clustering and analytics
- PDF report generation

## Quickstart

1. Install dependencies (prefer a virtual environment):
```bash
pip install -r requirements.txt
```

2. Run the app:
```bash
streamlit run app.py
```

3. Open your browser at the URL shown (typically `http://localhost:8501`).

## Notes
- Uses the pre-trained `yolov8s.pt` model from the `ultralytics` package (downloaded at runtime).
- If no sample image exists, the app creates a simple placeholder at `assets/sample_aerial.jpg`. Replace it with your own aerial image for demos.
- Works on CPU; if a GPU is available and properly configured, Ultralytics will leverage it.

## Deploy on Streamlit Cloud
- Push this repo to GitHub
- Create a new Streamlit Cloud app pointing to `app.py`
- Set Python version to 3.10+ and add `requirements.txt`

## File Structure
```
.
├── app.py
├── requirements.txt
├── .streamlit/
│   └── config.toml
└── assets/
    └── README.txt
```

## License
For academic/demo purposes.


