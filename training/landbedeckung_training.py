"""Landbedeckungs-Modell trainieren (U-Net mit ResNet-18).  Aufruf: landbedeckung_training.py sentinel2|landsat

Eingabe: 6 Bänder (blau, grün, rot, nahes Infrarot, 2x kurzwelliges Infrarot). Ausgabe: Wahrscheinlichkeit je Klasse und Pixel.
Lösung: von Fachleuten gezeichnete Karten (Dynamic World Expert). Geprüft am offiziellen Testteil (409 Orte, Mehrheitsurteil).
Landsat: dieselben Bilder auf 30 m vergröbert, dazu echte Landsat-Bilder mit ESA WorldCover als Lösung.
"""
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import segmentation_models_pytorch as smp
import torch
import torch.nn.functional as F

WURZEL = Path(__file__).resolve().parent.parent
DW, WC = WURZEL / "daten/training/dw", WURZEL / "daten/training/landbedeckung"
KLASSEN = ["Wald", "Gras und Busch", "Acker", "Bebaut", "Offener Boden", "Wasser"]
DW_ZU = np.full(256, 255, np.uint8)
DW_ZU[[1, 2, 3, 4, 5, 6, 7, 8]] = [5, 0, 1, 1, 2, 1, 3, 4]
WC_ZU = np.full(256, 255, np.uint8)
WC_ZU[[10, 20, 30, 90, 95, 100, 40, 50, 60, 80]] = [0, 1, 1, 1, 1, 1, 2, 3, 4, 5]
GERAET = "mps" if torch.backends.mps.is_available() else "cpu"


STOPP = WURZEL / "daten/training/laeufe/STOPP"  # liegt diese Datei da, speichern alle Läufe und hören auf


def zwischenstand(pfad, netz, opt, plan, schritt) -> None:
    """Erst vollständig schreiben, dann umbenennen. Geht der Mac mittendrin aus, bleibt der alte Stand heil."""
    tmp = pfad.with_suffix(".teil")
    torch.save({"netz": netz.state_dict(), "opt": opt.state_dict(), "plan": plan.state_dict(), "schritt": schritt}, tmp)
    tmp.replace(pfad)


def normieren(b: np.ndarray) -> np.ndarray:
    """Reflexion auf ungefähr -1 bis 3 bringen, Lücken auf 0."""
    return np.nan_to_num((np.clip(b.astype(np.float32), -0.05, 1.2) - 0.18) / 0.15, nan=0.0)


def lies_dw(p, sensor):
    d = np.load(p)
    b, s = d["bild"], DW_ZU[d["soll"]]
    s = np.where(np.isin(d["scl"], [0, 1, 3, 8, 9, 10]) | np.isnan(b[0]), 255, s).astype(np.uint8)
    if sensor == "landsat":  # 3x3 Pixel zusammenfassen: Mittelwert, Lösung = Wert in der Mitte, wenn der Block einheitlich ist
        b = np.nanmean(b.astype(np.float32).reshape(6, 170, 3, 170, 3), axis=(2, 4))
        bl = s.reshape(170, 3, 170, 3).transpose(0, 2, 1, 3).reshape(170, 170, 9)
        s = np.where((bl == bl[..., 4:5]).sum(-1) >= 6, bl[..., 4], 255).astype(np.uint8)
    return b, s


def lies_wc(p, z, sensor):
    d = np.load(p)
    k = [k for k in d.files if k.startswith(sensor + "_") and k[-1].isdigit()]
    return d[k[z.integers(len(k))]], WC_ZU[d[f"{sensor}_karte"]]


def zufall(b: torch.Tensor) -> torch.Tensor:
    """Helligkeit, Dunst und Bandunterschiede leicht verändern, damit andere Satelliten und Jahre auch funktionieren."""
    n = b.shape[0]
    g = 1 + 0.12 * torch.randn(n, 1, 1, 1, device=b.device) + 0.05 * torch.randn(n, b.shape[1], 1, 1, device=b.device)
    v = 0.15 * torch.randn(n, 1, 1, 1, device=b.device) + 0.06 * torch.randn(n, b.shape[1], 1, 1, device=b.device)
    return b * g + v + 0.03 * torch.randn_like(b)


def ausschnitt(b, s, n, z):
    i, j = (z.integers(0, s.shape[0] - n + 1) for _ in range(2))
    b, s = normieren(b[:, i:i + n, j:j + n]), s[i:i + n, j:j + n]
    k = z.integers(4)
    b, s = np.rot90(b, k, (1, 2)), np.rot90(s, k)
    return (b[:, :, ::-1].copy(), s[:, ::-1].copy()) if z.random() < 0.5 else (b.copy(), s.copy())


def matrix(netz, beispiele) -> np.ndarray:
    m = np.zeros((6, 6))
    netz.eval()
    with torch.no_grad():
        for b, s in beispiele:
            x = torch.from_numpy(normieren(b))[None]
            h, w = (-x.shape[2]) % 32, (-x.shape[3]) % 32
            ist = netz(F.pad(x, (0, w, 0, h), mode="reflect").to(GERAET))[0, :, :x.shape[2], :x.shape[3]].argmax(0).cpu().numpy()
            ok = s != 255
            m += np.bincount(s[ok].astype(int) * 6 + ist[ok], minlength=36).reshape(6, 6)
    netz.train()
    return m


def auswerten(m) -> dict:
    tp = np.diag(m)
    return {"richtig": round(tp.sum() / m.sum(), 3), "f1": dict(zip(KLASSEN, np.round(2 * tp / (m.sum(0) + m.sum(1)), 3).tolist())),
            "bebaut_praezision": round(tp[3] / m[:, 3].sum(), 3), "bebaut_gefunden": round(tp[3] / m[3].sum(), 3)}


def neues_netz(gewichte="imagenet"):
    return smp.Unet("resnet18", encoder_weights=gewichte, in_channels=6, classes=6, decoder_channels=(128, 96, 64, 48, 32))


if __name__ == "__main__":
    sensor, schritte = sys.argv[1], int(sys.argv[2]) if len(sys.argv) > 2 else 9000
    n, gr = (256, 16) if sensor == "sentinel2" else (128, 32)
    torch.manual_seed(0)
    dateien = sorted((DW / "train").glob("*.npz"))
    # Bilder mit Bebauung und offenem Boden öfter ziehen, darum geht es bei Veränderungen am meisten
    soll = {p.name: np.bincount(DW_ZU[np.load(p)["soll"][::4, ::4].ravel()], minlength=256)[:6] for p in dateien}
    gew = np.array([1.0 + 3 * (soll[p.name][3] > 150) + 1.0 * (soll[p.name][4] > 400) for p in dateien])
    gew /= gew.sum()
    wc = sorted(WC.glob("*.npz"))
    wc_pruef, wc = wc[::6], [p for i, p in enumerate(wc) if i % 6]
    val = [lies_dw(p, sensor) for p in sorted((DW / "val").glob("*.npz"))[::3]]
    print(sensor, len(dateien), "Expertenkarten,", len(wc), "Orte mit WorldCover, Prüfung", len(val), flush=True)

    def holen(samen):
        z = np.random.default_rng(samen)
        x, y = [], []
        for _ in range(gr):
            b, s = lies_wc(wc[z.integers(len(wc))], z, sensor) if z.random() < 0.4 else lies_dw(dateien[z.choice(len(dateien), p=gew)], sensor)
            b, s = ausschnitt(b, s, n, z)
            x.append(b)
            y.append(s)
        return torch.from_numpy(np.stack(x)), torch.from_numpy(np.stack(y)).long()

    netz = neues_netz()
    vor, rate = WURZEL / f"daten/training/laeufe/{sensor}_v1.pt", 6e-4
    if vor.exists():  # auf dem ersten Modell aufbauen, dann reicht ein kürzeres und vorsichtigeres Training
        netz.load_state_dict({k: v.float() if v.is_floating_point() else v for k, v in torch.load(vor, map_location="cpu").items()})
        rate = 3e-4
    netz = netz.to(GERAET).train()
    opt = torch.optim.AdamW(netz.parameters(), rate, weight_decay=1e-2)
    plan = torch.optim.lr_scheduler.OneCycleLR(opt, rate, schritte, pct_start=0.1)
    klassen_gew = torch.tensor([1, 1.2, 1, 1.3, 1.5, 1.0], device=GERAET)
    t0, start = time.time(), 0
    stand = WURZEL / f"daten/training/laeufe/land_{sensor}.pt"  # Zwischenstand, falls der Mac ausgeht
    stand.parent.mkdir(parents=True, exist_ok=True)
    if stand.exists():
        d = torch.load(stand, map_location="cpu")
        netz.load_state_dict(d["netz"])
        opt.load_state_dict(d["opt"])
        plan.load_state_dict(d["plan"])
        start = d["schritt"]
        print("weiter ab", start, flush=True)
    with ThreadPoolExecutor(5) as p:
        warten = [p.submit(holen, start + i) for i in range(10)]
        for i in range(start + 1, schritte + 1):
            x, y = warten.pop(0).result()
            warten.append(p.submit(holen, i + 10))
            x, y = zufall(x.to(GERAET)), y.to(GERAET)
            verlust = F.cross_entropy(netz(x), y, weight=klassen_gew, ignore_index=255, label_smoothing=0.05)
            opt.zero_grad()
            verlust.backward()
            torch.nn.utils.clip_grad_norm_(netz.parameters(), 1.0)
            opt.step()
            plan.step()
            halt = STOPP.exists()
            if i % 250 == 0 or halt:
                zwischenstand(stand, netz, opt, plan, i)
            if halt:
                print("angehalten bei", i, flush=True)
                sys.exit(3)
            if i % 1000 == 0 or i == 100:
                e = auswerten(matrix(netz, val))
                print(f"{i} {time.time() - t0:.0f}s Verlust {verlust.item():.3f}", e, flush=True)
    (WURZEL / "modelle").mkdir(exist_ok=True)
    torch.save({k: v.half().cpu() if v.is_floating_point() else v.cpu() for k, v in netz.state_dict().items()}, WURZEL / f"modelle/landbedeckung_{sensor}.pt")
    e = auswerten(matrix(netz, (lies_dw(q, sensor) for q in sorted((DW / "test").glob("*.npz")))))
    z = np.random.default_rng(1)
    f = auswerten(matrix(netz, (lies_wc(q, z, sensor) for q in wc_pruef)))
    print("TEST Experten:", e, flush=True)
    print("TEST WorldCover, andere Orte:", f, flush=True)
    import json
    pfad = WURZEL / "modelle/landbedeckung.json"
    alle = json.loads(pfad.read_text()) if pfad.exists() else {}
    alle[sensor] = {"pruefung": "399 Orte, von Fachleuten gezeichnet", **json.loads(json.dumps(e, default=float)), "worldcover": json.loads(json.dumps(f, default=float))}
    pfad.write_text(json.dumps(alle, ensure_ascii=False, indent=1))
