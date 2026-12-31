from pathlib import Path
import streamlit as st

st.set_page_config(page_title="LungLab | CT teaching lab", layout="wide")
st.iframe(Path(__file__).with_name("index.html"), height=960)
