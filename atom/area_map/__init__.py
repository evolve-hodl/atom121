"""Map as a Streamlit component. Looks in area_map.css, behaviour in area_map.js, US aerial imagery in naip.js, radar and heat in overlays.js."""
from pathlib import Path

import streamlit as st

_FOLDER = Path(__file__).resolve().parent
_component = st.components.v2.component(
    "atom_area_map", html='<div class="k-frame"></div>', css=(_FOLDER / "area_map.css").read_text(),
    js=(_FOLDER / "naip.js").read_text() + (_FOLDER / "overlays.js").read_text() + (_FOLDER / "area_map.js").read_text(), isolate_styles=False)


def area_map(data: dict, key: str, on_select) -> None:
    """Shows the map. After a click the selection is in st.session_state[key].selection."""
    _component(data=data, key=key, on_selection_change=on_select)
