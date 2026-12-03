"""Edit the watchlist locations."""
import pandas as pd
import streamlit as st

from atom import ui, watchlist

RULES, PLACES = watchlist.load_rules(), watchlist.load_places()
ui.head("Edit locations", "Change, add or delete rows, then save.")
tab = pd.DataFrame([{**o, "ticker": ", ".join(o["ticker"])} for o in PLACES],
                   columns=["name", "lat", "lon", "category", "ground", "radius_km", "note"])
new_tab = st.data_editor(tab, num_rows="dynamic", width="stretch", hide_index=True, column_config={
    "name": "Name", "note": "Note",
    "lat": st.column_config.NumberColumn("Latitude", format="%.4f", min_value=-90, max_value=90),
    "lon": st.column_config.NumberColumn("Longitude", format="%.4f", min_value=-180, max_value=180),
    "category": st.column_config.SelectboxColumn("Category", options=list(RULES), required=True),
    "ground": st.column_config.SelectboxColumn("Ground", options=["normal", "desert"], default="normal", help="wueste: sand does not count as built-up"),
    "radius_km": st.column_config.NumberColumn("Radius (km)", min_value=0.5, max_value=15, step=0.5, default=2.0)})
if st.button("Save", type="primary"):
    new = []
    for _, z in new_tab.dropna(subset=["name", "lat", "lon", "category"]).iterrows():
        new.append({"name": str(z["name"]), "lat": float(z["lat"]), "lon": float(z["lon"]), "category": z["category"],
                    "ground": z["ground"] if pd.notna(z["ground"]) else "normal",
                    "radius_km": float(z["radius_km"]) if pd.notna(z["radius_km"]) else 2.0,
                    "ticker": next((o["ticker"] for o in PLACES if o["name"] == z["name"]), []),
                    "note": str(z["note"]) if pd.notna(z["note"]) else ""})
    watchlist.save_places(new)
    st.success(f"{len(new)} locations saved. Load new or moved locations in the watchlist afterwards.")
