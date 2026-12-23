"""The finds must say no more than the scan can support. Runs without internet, models and the stored result."""
import json

import pytest

from atom import discover as d


def find(**new):
    f = {"id": "farm-22.60n31.42e", "kind": "farm", "kind_source": "map", "lat": 22.6, "lon": 31.42, "box": [31, 22, 32, 23], "half_km": 9.0, "km2": 70.0, "years": [10.0] * 7, "from": {"bare": .9, "range": .1},
         "town": {"name": "Abu Simbel", "km": 48.2, "way": "north-west", "pop": 2600}, "region": "Aswan", "region_id": 1, "a3": "EGY", "iso3": "EGY", "country": "Egypt", "continent": "Africa", "sub": "Northern Africa",
         "peers": {"rank": 1, "n": 9000, "density": 0, "cover": "bare"}, "rank": {"world": 40, "of": 900, "country": 1, "in_country": 12}, "sure": 3, "seen": 0, "second": {"inside": .4, "around": .02}, "score": 90.0}
    return {**f, **new}


@pytest.mark.parametrize("years, words", [
    ([0, 0, 0, 0, 9, 1, 0], "nearly all of it in 2023"),
    ([0, 0, 0, 0, 4, 5, 1], "most of it in 2023 and 2024"),
    ([1, 1, 1, 1, 1, 1, 1], "from 2019 on, still going on"),
    ([1, 1, 1, 1, 1, 3, 3], "speeding up since 2024"),
    ([3, 3, 3, 1, 0, 0, 0], "from 2019 to 2022, quiet since then"),
])
def test_timing(years, words):
    assert d.timing(find(years=years)) == words


def test_the_comparison_is_always_named():
    text = d.reasons(find(), {})[0]
    assert "Of 9,000 squares" in text and "Northern Africa" in text and "none changed more" in text


def test_no_comparison_with_too_few_squares():
    assert not any("squares" in r for r in d.reasons(find(peers={"rank": 1, "n": 40, "density": 0, "cover": "bare"}), {}))


def test_missing_comparison_is_no_problem():
    f = find()
    del f["peers"]
    assert d.why(f) and not any("squares" in r for r in d.reasons(f, {}))


def test_page_says_whether_the_images_were_compared():
    assert "Nobody has compared" in d.certainty(find(seen=0))["kind"]
    assert "AI model" in d.certainty(find(seen=1, kind_source="seen"))["kind"]
    assert "only on part" in d.certainty(find(seen=.5, kind_source="seen"))["kind"]


def test_change_of_a_whole_region_is_compared_with_the_wider_region():
    assert "wider region" in d.certainty(find(second={"inside": .4, "around": .1, "wide": True}))["text"]
    assert "land around it" in d.certainty(find())["text"]


def test_name_comes_from_a_source_or_is_the_place():
    assert d.name(find()) == "48 km north-west of Abu Simbel"
    assert d.name(find(project="Sudair Solar PV Project")) == "Sudair Solar PV Project"
    assert d.name(find(project="x", known={"name": "New Delta", "text": "", "url": "", "source": ""})) == "New Delta"


def test_start_is_the_year_of_a_sudden_change():
    assert d.started(find(years=[0, 1, 0, 0, 0, 1, 8])) == 2025
    assert d.started(find(years=[0, 1, 2, 2, 2, 2, 1])) == 2020


def test_share_of_correct_finds_is_stated():
    text = d.checked({"check": {"looked": 125, "real": 115, "partly": 4}, "finds": [find(seen=1), find(seen=.5), find(seen=0), find(seen=1)]})
    assert "115" in text and "92%" in text and "4 more only on part" in text and "first 2 finds" in text


def test_what_the_images_show_replaces_the_word_farmland():
    f = find(maybe="cover")
    assert d.title(f) == "New greenhouses or covered ponds" and d.headline(f) == "70 km² of new greenhouses or covered ponds"
    f = find(maybe="wood")
    r = d.readings(f)[0]
    assert d.title(f) == "New tree plantations" and "of new tree plantations" in r["seen"] and "plough" not in r["title"] and any("farmland" in a for a in r["against"])
    assert "farmland" in d.title(find(maybe="solar")) or "desert" in d.title(find(maybe="solar"))


def test_years_from_the_register_are_not_called_maps():
    c = d.certainty(find(kind="solar", kind_source="register", years_from="register"))
    assert "register of solar parks" in c["text"] and "maps" not in c["text"]
    assert "mid-2024" in d.CHART_NOTE["register"] and "maps" in d.certainty(find())["text"]


def test_low_certainty_shows_in_the_list():
    assert "less certain" in d.why(find(sure=1)) and "less certain" not in d.why(find(sure=3))


def test_last_year_alone_is_not_confirmed():
    r = d.readings(find(years=[0, 0, 0, 0, 0, 1, 9]))[0]
    assert any("not been confirmed" in a for a in r["against"])


@pytest.mark.parametrize("kind", d.KINDS)
def test_every_kind_has_words(kind):
    f = find(kind=kind)
    page = d.headline(f) + d.title(f) + d.ABOUT[kind] + " ".join(d.MEANING[kind])
    assert "{" not in page and "70 km²" in d.headline(f)
    assert not any(w in page.lower() for w in (" buy ", " sell ", "invest", "profit"))   # descriptions, no advice


def test_clusters_need_several_finds():
    finds = [find(id=str(i), country="Egypt") for i in range(4)] + [find(id="x", a3="LBY", country="Libya")]
    assert [p["a3"] for p in d.patterns(finds)] == ["EGY"]


@pytest.mark.skipif(not d.data(), reason="no stored result")
def test_stored_result_is_complete():
    data = d.data()
    ids = [f["id"] for f in data["finds"]]
    assert len(ids) == len(set(ids)) and all(f["kind"] in d.KINDS for f in data["finds"])
    assert [f["score"] for f in data["finds"]] == sorted((f["score"] for f in data["finds"]), reverse=True)
    for ident in ids:
        page = json.dumps(d.one(ident))   # every page can be built
        assert "{" not in d.one(ident)["headline"] and "None" not in page
    json.dumps(d.overview())


@pytest.mark.skipif(not d.data(), reason="no stored result")
def test_every_picture_and_mark_is_there():
    import zipfile
    finds = d.data()["finds"]
    marks = set(zipfile.ZipFile(d.FOLDER / "marks.zip").namelist())
    assert marks == {f["id"] + ".png" for f in finds}
    pictures = {p.name for p in (d.FOLDER / "pictures").glob("*.avif")}
    assert pictures == {f"{f['id']}-{y}.avif" for f in finds if f.get("picture") for y in (2018, 2025)}
