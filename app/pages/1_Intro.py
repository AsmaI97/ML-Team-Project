import streamlit as st
import streamlit.components.v1 as components
from pathlib import Path

st.set_page_config(page_title="StressGuard — Intro", layout="wide")

APP_DIR = Path(__file__).parent.parent  # هذا يساوي app/
html_path = APP_DIR / "assets" / "intro.html"

html = html_path.read_text(encoding="utf-8")

components.html(html, height=1000, scrolling=True)
st.markdown("""
<style>
/* يشيل الفراغات حول الصفحة */
.block-container { padding-top: 0rem; padding-bottom: 0rem; padding-left: 0rem; padding-right: 0rem; }
/* يشيل المسافة فوق المحتوى */
header { visibility: hidden; height: 0px; }
/* خلي iframe ياخذ العرض كامل */
iframe { width: 100% !important; }
</style>
""", unsafe_allow_html=True)