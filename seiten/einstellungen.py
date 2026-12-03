"""Orte der Watchlist bearbeiten."""
import pandas as pd
import streamlit as st

from atom import ui, watchlist

REGELN, ORTE = watchlist.lade_regeln(), watchlist.lade_orte()
ui.kopf("Orte bearbeiten", "Zeilen ändern, hinzufügen oder löschen, dann speichern.")
tab = pd.DataFrame([{**o, "ticker": ", ".join(o["ticker"])} for o in ORTE],
                   columns=["name", "lat", "lon", "kategorie", "boden", "radius_km", "notiz"])
neu_tab = st.data_editor(tab, num_rows="dynamic", width="stretch", hide_index=True, column_config={
    "name": "Name", "notiz": "Notiz",
    "lat": st.column_config.NumberColumn("Breite", format="%.4f", min_value=-90, max_value=90),
    "lon": st.column_config.NumberColumn("Länge", format="%.4f", min_value=-180, max_value=180),
    "kategorie": st.column_config.SelectboxColumn("Kategorie", options=list(REGELN), required=True),
    "boden": st.column_config.SelectboxColumn("Boden", options=["normal", "wueste"], default="normal", help="wueste: Sand wird nicht als bebaut gezählt"),
    "radius_km": st.column_config.NumberColumn("Radius (km)", min_value=0.5, max_value=15, step=0.5, default=2.0)})
if st.button("Speichern", type="primary"):
    neu = []
    for _, z in neu_tab.dropna(subset=["name", "lat", "lon", "kategorie"]).iterrows():
        neu.append({"name": str(z["name"]), "lat": float(z["lat"]), "lon": float(z["lon"]), "kategorie": z["kategorie"],
                    "boden": z["boden"] if pd.notna(z["boden"]) else "normal",
                    "radius_km": float(z["radius_km"]) if pd.notna(z["radius_km"]) else 2.0,
                    "ticker": next((o["ticker"] for o in ORTE if o["name"] == z["name"]), []),
                    "notiz": str(z["notiz"]) if pd.notna(z["notiz"]) else ""})
    watchlist.speichere_orte(neu)
    st.success(f"{len(neu)} Orte gespeichert. Neue oder verschobene Orte danach in der Watchlist laden.")
