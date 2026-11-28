"""Streamlit front end: `uv run streamlit run app.py` (the API must run: `make api`)."""
from __future__ import annotations

import os

import pandas as pd
import requests
import streamlit as st

API = os.getenv("API_URL", "http://localhost:8000")
st.set_page_config(page_title="HackerNews Intelligence", layout="wide")
st.title("HackerNews Intelligence")
tab1, tab2, tab3 = st.tabs(["Will it go viral?", "Last 14 days", "Live"])

with tab1:
    st.caption("Chance to pass 100 points, from what is known when you post. Most of what makes a post viral is not in the title.")
    c1, c2 = st.columns(2)
    for col, key in ((c1, "A"), (c2, "B")):
        with col:
            title = st.text_input(f"Title {key}", key=f"t{key}")
            url = st.text_input(f"URL {key}", key=f"u{key}")
            if title:
                r = requests.post(f"{API}/predict", json={"title": title, "url": url}, timeout=30)
                if r.ok:
                    p = r.json()
                    st.metric("chance of 100+ points", f"{p['probability']:.1%}", f"{p['times_base_rate']:.1f}x the average post")
                    st.write("helps:", ", ".join(p["words_up"]) or "–", " · hurts:", ", ".join(p["words_down"]) or "–")
                else:
                    st.error(r.text)

with tab2:
    r = requests.get(f"{API}/trends", timeout=30)
    if r.ok:
        t = r.json()
        st.subheader("Rising topics")
        st.dataframe(pd.DataFrame(t["rising"])[["keywords", "posts_14d", "rising_z", "viral_rate_14d"]], use_container_width=True)
        for rec in t.get("recaps", []):
            with st.expander(rec["question"]):
                st.markdown(rec["answer"] or "")
                st.caption(f"citations valid: {rec['check']['cited_valid']} of {rec['check']['cited']}")
    else:
        st.info("No trends yet: run `make trends`.")

with tab3:
    r = requests.get(f"{API}/live", timeout=30)
    if r.ok and r.json():
        st.dataframe(pd.DataFrame(r.json())[[c for c in ("title", "score", "comments", "age_min", "velocity", "probability") if c in r.json()[0]]],
                     use_container_width=True)
    else:
        st.info("No live data yet.")
