import os
import io
import tempfile
from typing import List, Tuple, Dict, Any

import streamlit as st
import numpy as np
import pandas as pd
from PIL import Image
import cv2
from ultralytics import YOLO
import folium
from streamlit_folium import st_folium
from sklearn.cluster import DBSCAN
import plotly.express as px
from reportlab.lib.pagesizes import A4
from reportlab.lib import colors
from reportlab.pdfgen import canvas


# -----------------------------
# App Config
# -----------------------------
st.set_page_config(
    page_title="AI-Powered Pothole Detection & Smart Road Analytics",
    page_icon="🛣️",
    layout="wide",
)


# -----------------------------
# Utilities
# -----------------------------
@st.cache_resource(show_spinner=False)
def load_model(model_name: str = "yolov8s.pt") -> YOLO:
    """Load YOLOv8 model from ultralytics hub, cached across reruns.

    Falls back to CPU if GPU is not available automatically by ultralytics.
    """
    return YOLO(model_name)


def _image_from_bytes(file_bytes: bytes) -> Image.Image:
    image = Image.open(io.BytesIO(file_bytes)).convert("RGB")
    return image


def _annotate_image(original_bgr: np.ndarray, boxes: np.ndarray, scores: np.ndarray) -> np.ndarray:
    """Draw simple bounding boxes on a BGR image.
    boxes: xyxy format
    """
    annotated = original_bgr.copy()
    for (x1, y1, x2, y2), score in zip(boxes.astype(int), scores):
        color = (0, 180, 255)  # orange-ish
        cv2.rectangle(annotated, (x1, y1), (x2, y2), color, 2)
        label = f"pothole {score:.2f}"
        (tw, th), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.6, 2)
        cv2.rectangle(annotated, (x1, y1 - th - 6), (x1 + tw + 6, y1), color, -1)
        cv2.putText(annotated, label, (x1 + 3, y1 - 6), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 0), 2)
    return annotated


# -----------------------------
# Core Functions (as requested)
# -----------------------------
def detect_potholes(file: bytes, file_type: str) -> Tuple[pd.DataFrame, Dict[str, Any]]:
    """Run YOLOv8 on an image or a video and return detections and media outputs.

    Returns:
        detections_df: columns [id, x1, y1, x2, y2, width, height, area, confidence]
        media_out: dict containing keys depending on file_type:
            - image_original (np.ndarray BGR)
            - image_annotated (np.ndarray BGR)
            - video_original_path (str)
            - video_annotated_path (str)
    """
    model = load_model()
    media_out: Dict[str, Any] = {}

    if file_type in {"jpg", "jpeg", "png"}:
        img = _image_from_bytes(file)
        bgr = cv2.cvtColor(np.array(img), cv2.COLOR_RGB2BGR)
        results = model.predict(source=np.array(img), verbose=False)[0]

        if results.boxes is None or len(results.boxes) == 0:
            df = pd.DataFrame(columns=["id", "x1", "y1", "x2", "y2", "width", "height", "area", "confidence"])  # empty
            media_out["image_original"] = bgr
            media_out["image_annotated"] = bgr.copy()
            return df, media_out

        boxes_xyxy = results.boxes.xyxy.cpu().numpy()
        conf = results.boxes.conf.cpu().numpy()
        widths = boxes_xyxy[:, 2] - boxes_xyxy[:, 0]
        heights = boxes_xyxy[:, 3] - boxes_xyxy[:, 1]
        areas = widths * heights
        df = pd.DataFrame({
            "id": np.arange(len(boxes_xyxy)),
            "x1": boxes_xyxy[:, 0],
            "y1": boxes_xyxy[:, 1],
            "x2": boxes_xyxy[:, 2],
            "y2": boxes_xyxy[:, 3],
            "width": widths,
            "height": heights,
            "area": areas,
            "confidence": conf,
        })
        annotated = _annotate_image(bgr, boxes_xyxy, conf)
        media_out["image_original"] = bgr
        media_out["image_annotated"] = annotated
        return df, media_out

    elif file_type == "mp4":
        with tempfile.TemporaryDirectory() as tmpdir:
            input_path = os.path.join(tmpdir, "input.mp4")
            with open(input_path, "wb") as f:
                f.write(file)

            cap = cv2.VideoCapture(input_path)
            width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
            height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
            fps = cap.get(cv2.CAP_PROP_FPS) or 24

            fourcc = cv2.VideoWriter_fourcc(*"mp4v")
            annotated_path = os.path.join(tmpdir, "annotated.mp4")
            writer = cv2.VideoWriter(annotated_path, fourcc, fps, (width, height))

            all_boxes, all_conf = [], []
            frame_idx = 0
            while True:
                ret, frame = cap.read()
                if not ret:
                    break

                # Throttle for performance on Streamlit Cloud: process every 2nd frame
                if frame_idx % 2 == 0:
                    res = model.predict(source=frame[:, :, ::-1], verbose=False)[0]
                    if res.boxes is not None and len(res.boxes) > 0:
                        boxes_xyxy = res.boxes.xyxy.cpu().numpy()
                        conf = res.boxes.conf.cpu().numpy()
                        frame = _annotate_image(frame, boxes_xyxy, conf)
                        all_boxes.append(boxes_xyxy)
                        all_conf.append(conf)
                writer.write(frame)
                frame_idx += 1

            cap.release()
            writer.release()

            if all_boxes:
                boxes_xyxy = np.concatenate(all_boxes, axis=0)
                conf = np.concatenate(all_conf, axis=0)
                widths = boxes_xyxy[:, 2] - boxes_xyxy[:, 0]
                heights = boxes_xyxy[:, 3] - boxes_xyxy[:, 1]
                areas = widths * heights
                df = pd.DataFrame({
                    "id": np.arange(len(boxes_xyxy)),
                    "x1": boxes_xyxy[:, 0],
                    "y1": boxes_xyxy[:, 1],
                    "x2": boxes_xyxy[:, 2],
                    "y2": boxes_xyxy[:, 3],
                    "width": widths,
                    "height": heights,
                    "area": areas,
                    "confidence": conf,
                })
            else:
                df = pd.DataFrame(columns=["id", "x1", "y1", "x2", "y2", "width", "height", "area", "confidence"])  # empty

            # Persist video to a temp file for Streamlit to read from
            final_in = os.path.join(tempfile.gettempdir(), "pothole_input.mp4")
            final_out = os.path.join(tempfile.gettempdir(), "pothole_annotated.mp4")
            # Save copies to system temp so they persist beyond with-block
            with open(final_in, "wb") as f_in:
                with open(input_path, "rb") as f_src:
                    f_in.write(f_src.read())
            with open(final_out, "wb") as f_out:
                with open(annotated_path, "rb") as f_src:
                    f_out.write(f_src.read())

            media_out["video_original_path"] = final_in
            media_out["video_annotated_path"] = final_out
            return df, media_out

    else:
        raise ValueError("Unsupported file type.")


def estimate_severity(detections: pd.DataFrame) -> pd.DataFrame:
    """Assign severity scores based on bbox area (relative) and confidence.

    Composite score: s = 0.5 * normalized_area + 0.5 * confidence
    Then bucketize to Low (0.3), Medium (0.6), High (0.9)
    """
    if detections.empty:
        return detections.assign(severity_bucket=[], severity_score=[])

    df = detections.copy()
    # Normalize area to [0,1]
    area = df["area"].values.astype(float)
    if area.max() > 0:
        area_norm = (area - area.min()) / (area.max() - area.min() + 1e-9)
    else:
        area_norm = np.zeros_like(area)
    composite = 0.5 * area_norm + 0.5 * df["confidence"].values

    # Bucketize
    buckets = []
    scores = []
    for s in composite:
        if s < 0.45:
            buckets.append("Low")
            scores.append(0.3)
        elif s < 0.7:
            buckets.append("Medium")
            scores.append(0.6)
        else:
            buckets.append("High")
            scores.append(0.9)

    df["severity_bucket"] = buckets
    df["severity_score"] = scores
    return df


def generate_heatmap(detections: pd.DataFrame, base_location: Tuple[float, float]) -> folium.Map:
    """Create a Folium heatmap-like visualization using colored CircleMarkers by severity.

    This function synthesizes GPS by jittering around base_location for each detection.
    """
    m = folium.Map(location=base_location, zoom_start=16, control_scale=True)
    if detections.empty:
        folium.Marker(base_location, tooltip="No detections").add_to(m)
        return m

    rng = np.random.default_rng(42)
    lat0, lon0 = base_location
    lats = lat0 + rng.normal(0, 0.0005, size=len(detections))
    lons = lon0 + rng.normal(0, 0.0005, size=len(detections))

    # Choose colors: High=Red, Medium=Orange, Low=Green
    color_map = {"High": "#ff0000", "Medium": "#ffa500", "Low": "#00c853"}
    for i, row in detections.assign(lat=lats, lon=lons).iterrows():
        color = color_map.get(row["severity_bucket"], "#00c853")
        folium.CircleMarker(
            location=(row["lat"], row["lon"]),
            radius=max(4, min(12, int(4 + 8 * row["severity_score"]))),
            color=color,
            fill=True,
            fill_color=color,
            fill_opacity=0.7,
            tooltip=f"ID {row['id']} | Sev {row['severity_bucket']} | Conf {row['confidence']:.2f}",
        ).add_to(m)

    return m


def cluster_potholes(detections_with_coords: pd.DataFrame, eps_meters: float = 50.0, min_samples: int = 2) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """Cluster potholes using DBSCAN on lat/lon approximated as meters.

    Returns:
        detections_labeled: detections with cluster labels
        clusters_summary: per-cluster stats
    """
    if detections_with_coords.empty:
        return detections_with_coords.assign(cluster=-1), pd.DataFrame(columns=["cluster", "count", "avg_severity"]) 

    df = detections_with_coords.copy()

    # Approximate conversion: 1 deg lat ~= 111,320 m; 1 deg lon ~= 111,320 * cos(lat)
    lat_rad = np.deg2rad(df["lat"].values)
    meters_per_deg_lon = 111320.0 * np.cos(lat_rad)
    x = (df["lon"].values * meters_per_deg_lon)
    y = (df["lat"].values * 111320.0)
    coords_m = np.stack([x, y], axis=1)

    db = DBSCAN(eps=eps_meters, min_samples=min_samples)
    labels = db.fit_predict(coords_m)
    df["cluster"] = labels

    clusters = (
        df[df["cluster"] != -1]
        .groupby("cluster")
        .agg(count=("id", "count"), avg_severity=("severity_score", "mean"))
        .reset_index()
    )
    return df, clusters


def export_report(detections_with_coords: pd.DataFrame, clusters_summary: pd.DataFrame) -> bytes:
    """Generate a PDF summary report and return as bytes."""
    buf = io.BytesIO()
    c = canvas.Canvas(buf, pagesize=A4)
    width, height = A4

    c.setTitle("Pothole Detection Report")
    c.setFont("Helvetica-Bold", 16)
    c.drawString(40, height - 50, "AI-Powered Pothole Detection Report")

    c.setFont("Helvetica", 11)
    total = len(detections_with_coords)
    sev_counts = detections_with_coords["severity_bucket"].value_counts().to_dict() if total else {}
    high = sev_counts.get("High", 0)
    medium = sev_counts.get("Medium", 0)
    low = sev_counts.get("Low", 0)

    y = height - 90
    c.drawString(40, y, f"Total potholes detected: {total}")
    y -= 18
    c.drawString(40, y, f"Severity distribution - High: {high}, Medium: {medium}, Low: {low}")
    y -= 24

    # Top hotspots by severity score
    c.setFont("Helvetica-Bold", 12)
    c.drawString(40, y, "Top 5 hotspot coordinates (by severity):")
    y -= 18
    c.setFont("Helvetica", 11)
    if total:
        top5 = detections_with_coords.sort_values("severity_score", ascending=False).head(5)
        for _, r in top5.iterrows():
            c.drawString(48, y, f"ID {int(r['id'])}: ({r['lat']:.6f}, {r['lon']:.6f}) | Sev {r['severity_bucket']} | Conf {r['confidence']:.2f}")
            y -= 16
    else:
        c.drawString(48, y, "No detections available.")
        y -= 16

    # Cluster summary
    y -= 8
    c.setFont("Helvetica-Bold", 12)
    c.drawString(40, y, "Cluster summary:")
    y -= 18
    c.setFont("Helvetica", 11)
    if not clusters_summary.empty:
        for _, r in clusters_summary.iterrows():
            c.drawString(48, y, f"Cluster {int(r['cluster'])}: count={int(r['count'])}, avg_severity={r['avg_severity']:.2f}")
            y -= 16
            if y < 60:
                c.showPage()
                y = height - 60
    else:
        c.drawString(48, y, "No clusters identified.")

    c.showPage()
    c.save()
    buf.seek(0)
    return buf.read()


# -----------------------------
# UI Helpers
# -----------------------------
def _hero_section():
    st.markdown(
        """
        <div style="padding: 24px; background: linear-gradient(135deg, #0f172a, #1e293b); border-radius: 12px;">
          <h1 style="margin:0; color:#e2e8f0;">AI-Powered Pothole Detection & Smart Road Analytics</h1>
          <p style="color:#94a3b8; font-size:1.05rem; margin-top:8px;">Detect potholes from aerial imagery, estimate severity, and visualize hotspots for smarter maintenance planning.</p>
        </div>
        """,
        unsafe_allow_html=True,
    )


def _show_image_pair(col1, col2, original_bgr: np.ndarray, annotated_bgr: np.ndarray):
    col1.image(cv2.cvtColor(original_bgr, cv2.COLOR_BGR2RGB), caption="Original", use_container_width=True)
    col2.image(cv2.cvtColor(annotated_bgr, cv2.COLOR_BGR2RGB), caption="Detections", use_container_width=True)


# -----------------------------
# Pages
# -----------------------------
def page_home():
    _hero_section()
    st.write("")
    st.write("")
    col1, col2 = st.columns([2, 1])
    with col1:
        st.markdown("""
        - Upload aerial images or videos
        - Run YOLOv8 detection in the cloud
        - Estimate severity with interpretable scores
        - Visualize hotspots via interactive maps
        - Analyze clusters for maintenance prioritization
        """)
    with col2:
        if st.button("Get Started ▶", use_container_width=True, type="primary"):
            st.session_state["nav"] = "Detection"
            st.rerun()


def page_detection():
    _hero_section()
    st.subheader("Detection")
    st.caption("Upload .jpg/.png image or .mp4 video. Inference runs with YOLOv8s.")

    uploaded = st.file_uploader("Upload file", type=["jpg", "jpeg", "png", "mp4"])
    base_location = st.text_input("Base GPS (lat,lon) for mapping", value="37.4219999,-122.0840575")
    lat, lon = [float(x.strip()) for x in base_location.split(",")[:2]]

    if uploaded is not None:
        file_bytes = uploaded.read()
        file_suffix = uploaded.name.split(".")[-1].lower()

        with st.spinner("Running detection..."):
            detections, media = detect_potholes(file_bytes, file_suffix)
            detections = estimate_severity(detections)

        # Metrics
        total = len(detections)
        avg_conf = detections["confidence"].mean() if total else 0.0
        c1, c2, c3 = st.columns(3)
        c1.metric("Detected potholes", f"{total}")
        c2.metric("Avg confidence", f"{avg_conf:.2f}")
        if total:
            sev_counts = detections["severity_bucket"].value_counts()
            high = int(sev_counts.get("High", 0))
            c3.metric("High severity", f"{high}")
        else:
            c3.metric("High severity", "0")

        # Media display
        if file_suffix in {"jpg", "jpeg", "png"}:
            colA, colB = st.columns(2)
            _show_image_pair(colA, colB, media["image_original"], media["image_annotated"])
        else:
            st.write("Original video")
            st.video(media["video_original_path"])
            st.write("Detections video")
            st.video(media["video_annotated_path"])

        st.divider()
        st.subheader("Severity Summary")
        st.dataframe(
            detections[["id", "confidence", "severity_bucket", "severity_score", "width", "height", "area"]],
            use_container_width=True,
            height=300,
        )

        st.divider()
        st.subheader("Severity Heatmap")
        with st.spinner("Generating map..."):
            # add synthetic GPS
            heatmap_df = detections.copy()
            rng = np.random.default_rng(42)
            heatmap_df["lat"] = lat + rng.normal(0, 0.0005, size=len(heatmap_df)) if len(heatmap_df) else []
            heatmap_df["lon"] = lon + rng.normal(0, 0.0005, size=len(heatmap_df)) if len(heatmap_df) else []
            fmap = generate_heatmap(heatmap_df, (lat, lon))
        st_folium(fmap, height=500, width=None)

        st.divider()
        st.subheader("Download Report")
        with st.spinner("Preparing PDF..."):
            # For report, also compute clusters quickly to include
            labeled, clusters = cluster_potholes(heatmap_df)
            pdf_bytes = export_report(labeled, clusters)
        st.download_button(
            label="Download PDF Report",
            data=pdf_bytes,
            file_name="pothole_report.pdf",
            mime="application/pdf",
        )


def page_analytics():
    _hero_section()
    st.subheader("Analytics & Clustering")
    st.caption("Upload detections CSV or re-use synthetic detections.")

    # Option 1: allow user to upload a simple CSV with columns id,confidence,severity_bucket,severity_score,lat,lon
    csv_file = st.file_uploader("Upload detections CSV (optional)", type=["csv"])
    base_location = st.text_input("Base GPS (lat,lon) for synthetic data", value="37.4219999,-122.0840575")
    lat, lon = [float(x.strip()) for x in base_location.split(",")[:2]]

    if csv_file is not None:
        df = pd.read_csv(csv_file)
        required = {"id", "confidence", "severity_bucket", "severity_score", "lat", "lon"}
        if not required.issubset(df.columns):
            st.error(f"CSV missing required columns: {sorted(list(required))}")
            return
        det = df
    else:
        # Create a small synthetic set for demo
        rng = np.random.default_rng(7)
        n = st.slider("Number of synthetic detections", 10, 200, 60)
        det = pd.DataFrame({
            "id": np.arange(n),
            "confidence": rng.uniform(0.4, 0.95, size=n),
        })
        # Random severity bucket respecting required scoring
        sev_choices = np.array(["Low", "Medium", "High"]) 
        det["severity_bucket"] = rng.choice(sev_choices, size=n, p=[0.4, 0.4, 0.2])
        det["severity_score"] = det["severity_bucket"].map({"Low": 0.3, "Medium": 0.6, "High": 0.9})
        det["lat"] = lat + rng.normal(0, 0.0012, size=n)
        det["lon"] = lon + rng.normal(0, 0.0012, size=n)

    eps = st.slider("DBSCAN eps (meters)", 10, 150, 60)
    min_samples = st.slider("DBSCAN min_samples", 2, 10, 3)

    with st.spinner("Clustering detections..."):
        labeled, clusters = cluster_potholes(det, eps_meters=float(eps), min_samples=int(min_samples))

    c1, c2, c3 = st.columns(3)
    c1.metric("Total detections", f"{len(labeled)}")
    c2.metric("Total clusters", f"{len(clusters)}")
    c3.metric("Avg severity (clusters)", f"{clusters['avg_severity'].mean():.2f}" if not clusters.empty else "-")

    # Tabs for map and details
    tab1, tab2 = st.tabs(["Cluster Map", "Details"])
    with tab1:
        m = folium.Map(location=[det["lat"].mean(), det["lon"].mean()], zoom_start=15)
        # Color by cluster
        palette = px.colors.qualitative.Safe + px.colors.qualitative.Plotly + px.colors.qualitative.Set3
        label_to_color = {lbl: palette[i % len(palette)] for i, lbl in enumerate(sorted(labeled["cluster"].unique()))}
        for _, r in labeled.iterrows():
            color = "#666666" if r["cluster"] == -1 else label_to_color[r["cluster"]]
            folium.CircleMarker(
                location=(r["lat"], r["lon"]),
                radius=max(4, min(10, int(4 + 6 * r["severity_score"]))),
                color=color,
                fill=True,
                fill_color=color,
                fill_opacity=0.8,
                tooltip=f"ID {int(r['id'])} | cluster {int(r['cluster'])} | sev {r['severity_bucket']}",
            ).add_to(m)
        st_folium(m, height=520, width=None)

    with tab2:
        st.markdown("**Per-Cluster Summary**")
        st.dataframe(clusters, use_container_width=True, height=300)
        st.markdown("**Labeled Detections**")
        st.dataframe(labeled.head(500), use_container_width=True, height=350)


# -----------------------------
# Main Router
# -----------------------------
def main():
    with st.sidebar:
        st.markdown("""
        <div style="text-align:center;">
          <h3 style="margin-bottom:0;">🛣️ Smart Road Analytics</h3>
          <p style="color:#94a3b8; margin-top:4px;">YOLOv8-powered pothole detection demo</p>
        </div>
        """, unsafe_allow_html=True)
        nav = st.radio("Navigation", ["Home", "Detection", "Analytics"], index=["Home", "Detection", "Analytics"].index(st.session_state.get("nav", "Home")))
        st.session_state["nav"] = nav
        st.markdown("---")
        st.info("Tip: Use the Detection page to create data, then explore Analytics.")

    if st.session_state["nav"] == "Home":
        page_home()
    elif st.session_state["nav"] == "Detection":
        page_detection()
    else:
        page_analytics()


if __name__ == "__main__":
    # Ensure assets directory exists and optionally fetch a sample image
    os.makedirs("assets", exist_ok=True)
    sample_path = os.path.join("assets", "sample_aerial.jpg")
    if not os.path.exists(sample_path):
        # Create a tiny synthetic placeholder image to satisfy assets presence
        img = Image.new("RGB", (640, 360), color=(30, 30, 30))
        img.save(sample_path)
    main()



