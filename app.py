"""Streamlit dashboard for urban change detection visualization."""

import streamlit as st
import numpy as np

st.set_page_config(page_title="Urban Change Detection", page_icon="🏙️", layout="wide")

st.title("🏙️ Urban Change Detection Dashboard")
st.markdown("Visualize urban expansion and land cover changes from satellite imagery.")

# Sidebar
st.sidebar.header("Configuration")
threshold = st.sidebar.slider("Change Threshold", 0.0, 1.0, 0.5)
min_area = st.sidebar.number_input("Min Change Area (px)", 10, 1000, 50)

# Main content
col1, col2, col3 = st.columns(3)

with col1:
    st.subheader("📅 Time 1")
    st.info("Upload T1 satellite image")
    t1_file = st.file_uploader("T1 Image", type=["tif", "png", "jpg"], key="t1")

with col2:
    st.subheader("📅 Time 2")
    st.info("Upload T2 satellite image")
    t2_file = st.file_uploader("T2 Image", type=["tif", "png", "jpg"], key="t2")

with col3:
    st.subheader("🔄 Change Map")
    st.info("Detected changes will appear here")

# Statistics section
st.markdown("---")
st.subheader("📊 Change Statistics")

stat_cols = st.columns(4)
stat_cols[0].metric("Total Area Analyzed", "25.6 km²")
stat_cols[1].metric("Changed Area", "3.2 km²", "12.5%")
stat_cols[2].metric("New Buildings", "847", "+15%")
stat_cols[3].metric("Vegetation Loss", "1.1 km²", "-4.3%")

st.markdown("---")
st.markdown("*Built with PyTorch and Streamlit | Sentinel-2 imagery | © Maamar Arbouz 2026*")
