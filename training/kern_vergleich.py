"""Welches Grundmodell taugt als universeller Kern?   kern_vergleich.py unet|terramind_tiny|terramind_small|prithvi_tiny

Gleiche Bedingungen für alle: dieselben Expertenkarten, dieselbe Zahl Schritte, dieselbe Aufgabe (Landbedeckung, 6 Klassen).
Ausgewählt wird nach dem Prüfteil. Der offizielle Testteil (399 Orte) wird je Modell genau einmal am Ende gemessen.
Trainiert wird nur mit verkaufbaren Daten (Dynamic World Expert, CC BY 4.0). Das U-Net ist der Vergleichsmaßstab: gleicher Aufbau wie
das jetzige App-Modell, aber ohne ImageNet-Startgewichte, lernt also bei null.
"""
import json
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

W = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(W / "training"))
from landbedeckung_training import DW, GERAET, STOPP, auswerten, lies_dw, zwischenstand  # noqa: E402

N, GR, SCHRITTE = 224, 12, 3000
BAENDER = ["BLUE", "GREEN", "RED", "NIR_BROAD", "SWIR_1", "SWIR_2"]


class Aufsatz(nn.Module):
    """Macht aus den groben Merkmalen des Kerns (1 Wert je 16x16 Pixel) wieder eine scharfe Karte.

    Vier Ebenen des Kerns plus ein kleiner Faltungszweig direkt auf dem Bild für feine Kanten.
    """

    def __init__(self, kern, breite, ebenen, klassen=6, faktor=1.0):
        super().__init__()
        self.kern, self.ebenen = kern, ebenen
        self.register_buffer("faktor", torch.tensor(faktor))
        self.ein = nn.ModuleList([nn.Conv2d(breite, 96, 1) for _ in ebenen])

        def block(a, b, s=1):
            return nn.Sequential(nn.Conv2d(a, b, 3, s, 1), nn.GroupNorm(8, b), nn.GELU(), nn.Conv2d(b, b, 3, 1, 1), nn.GroupNorm(8, b), nn.GELU())
        self.fein1, self.fein2, self.fein4, self.fein8 = block(6, 32), block(32, 48, 2), block(48, 64, 2), block(64, 96, 2)
        self.mix = block(96 * len(ebenen), 128)
        self.auf8, self.auf4, self.auf2, self.auf1 = block(128 + 96, 96), block(96 + 64, 64), block(64 + 48, 48), block(48 + 32, 32)
        self.aus = nn.Conv2d(32, klassen, 1)

    def forward(self, x):
        o = self.kern(x)
        h = x.shape[-1] // 16
        g = []
        for i, e in zip(self.ebenen, self.ein):
            t = o[i]
            t = t[:, -h * h:]  # vorangestelltes Zusatz-Token weglassen, falls vorhanden
            g.append(e(t.transpose(1, 2).reshape(x.shape[0], -1, h, h)))
        a = self.fein1(x)
        b = self.fein2(a)
        c = self.fein4(b)
        d = self.fein8(c)

        def hoch(v, ziel):
            return torch.cat([F.interpolate(v, size=ziel.shape[-2:], mode="bilinear"), ziel], 1)
        v = self.mix(torch.cat(g, 1))
        return self.aus(self.auf1(hoch(self.auf2(hoch(self.auf4(hoch(self.auf8(hoch(v, d)), c)), b)), a)))


def bauen(name):
    """Gibt Netz und (Mittelwert, Streuung) in Reflexion zurück."""
    if name == "unet":
        import segmentation_models_pytorch as smp
        return smp.Unet("resnet18", encoder_weights=None, in_channels=6, classes=6, decoder_channels=(128, 96, 64, 48, 32)), ([0.18] * 6, [0.15] * 6)
    from terratorch.registry import BACKBONE_REGISTRY
    if name.startswith("terramind"):
        from terratorch.models.backbones.terramind.model import terramind_register as r
        k = BACKBONE_REGISTRY.build(f"terratorch_{name.replace('_', '_v1_')}", pretrained=True, modalities=["S2L2A"], bands={"S2L2A": BAENDER})
        s = statistik(r)
        return Aufsatz(k, k.out_channels[0], [2, 5, 8, 11]), s
    from terratorch.models.backbones import prithvi_vit as p
    k = BACKBONE_REGISTRY.build("terratorch_prithvi_eo_v2_tiny_tl", pretrained=True, num_frames=1, bands=["BLUE", "GREEN", "RED", "NIR_NARROW", "SWIR_1", "SWIR_2"])
    return Aufsatz(k, k.out_channels[0], [2, 5, 8, 11]), ([v / 1e4 for v in p.PRITHVI_V2_MEAN], [v / 1e4 for v in p.PRITHVI_V2_STD])


def statistik(r):
    """Mittelwert und Streuung, mit denen TerraMind vortrainiert wurde, für unsere 6 der 12 Bänder."""
    b = [1, 2, 3, 7, 10, 11]  # B02 B03 B04 B08 B11 B12 in der Reihenfolge B01 bis B12 (ohne B10)
    return tuple([d["untok_sen2l2a@224"][i] / 1e4 for i in b] for d in (r.v1_pretraining_mean, r.v1_pretraining_std))


def vorbereiten(b, m, s):
    return np.nan_to_num((np.clip(b.astype(np.float32), -0.05, 1.2) - m) / s, nan=0.0)


def matrix(netz, beispiele, m, s):
    """Ganze 510x510-Karte aus überlappenden 224er-Kacheln, damit alle Modelle gleich geprüft werden."""
    k = np.zeros((6, 6))
    netz.eval()
    start = [0, 143, 286]
    with torch.no_grad():
        for b, soll in beispiele:
            x = vorbereiten(b, m, s)
            p = np.zeros((6, *soll.shape), np.float32)
            t = torch.from_numpy(np.stack([x[:, i:i + N, j:j + N] for i in start for j in start])).to(GERAET)
            o = netz(t).softmax(1).cpu().numpy()
            for (i, j), v in zip([(i, j) for i in start for j in start], o):
                p[:, i:i + N, j:j + N] += v
            ist, ok = p.argmax(0), soll != 255
            k += np.bincount(soll[ok].astype(int) * 6 + ist[ok], minlength=36).reshape(6, 6)
    netz.train()
    return k


if __name__ == "__main__":
    name = sys.argv[1]
    torch.manual_seed(0)
    netz, (m, s) = bauen(name)
    m, s = (np.array(v, np.float32)[:, None, None] for v in (m, s))
    netz = netz.to(GERAET).train()
    kern = [p for n, p in netz.named_parameters() if n.startswith("kern.")]
    rest = [p for n, p in netz.named_parameters() if not n.startswith("kern.")]
    gruppen = [{"params": rest, "lr": 6e-4}] + ([{"params": kern, "lr": 8e-5}] if kern else [])
    opt = torch.optim.AdamW(gruppen, weight_decay=0.02)
    plan = torch.optim.lr_scheduler.OneCycleLR(opt, [g["lr"] for g in gruppen], SCHRITTE, pct_start=0.1)
    print(name, f"{sum(p.numel() for p in netz.parameters()) / 1e6:.1f} Mio. Parameter, davon Kern {sum(p.numel() for p in kern) / 1e6:.1f}", flush=True)
    dateien = sorted((DW / "train").glob("*.npz"))
    val = [lies_dw(p, "sentinel2") for p in sorted((DW / "val").glob("*.npz"))[::3]]
    stand, start = W / f"daten/training/laeufe/kern_{name}.pt", 0
    if stand.exists():
        d = torch.load(stand, map_location="cpu")
        netz.load_state_dict(d["netz"])
        opt.load_state_dict(d["opt"])
        plan.load_state_dict(d["plan"])
        start = d["schritt"]
        print("weiter ab", start, flush=True)

    def holen(i):
        z = np.random.default_rng(i)
        X, Y = [], []
        for _ in range(GR):
            b, y = lies_dw(dateien[z.integers(len(dateien))], "sentinel2")
            i0, j0, k = z.integers(0, 510 - N), z.integers(0, 510 - N), z.integers(4)
            b, y = np.rot90(b[:, i0:i0 + N, j0:j0 + N], k, (1, 2)), np.rot90(y[i0:i0 + N, j0:j0 + N], k)
            if z.random() < 0.5:
                b, y = b[:, :, ::-1], y[:, ::-1]
            b = b.astype(np.float32) * (1 + 0.1 * z.standard_normal() + 0.04 * z.standard_normal((6, 1, 1)))  # Helligkeit leicht verändern
            X.append(vorbereiten(b, m, s))
            Y.append(y.copy())
        return torch.from_numpy(np.stack(X).astype(np.float32)), torch.from_numpy(np.stack(Y)).long()
    t0 = time.time()
    with ThreadPoolExecutor(5) as p:
        warten = [p.submit(holen, start + i) for i in range(10)]
        for i in range(start + 1, SCHRITTE + 1):
            x, y = (v.to(GERAET) for v in warten.pop(0).result())
            warten.append(p.submit(holen, i + 10))
            v = F.cross_entropy(netz(x), y, ignore_index=255, label_smoothing=0.05)
            opt.zero_grad()
            v.backward()
            torch.nn.utils.clip_grad_norm_(netz.parameters(), 1.0)
            opt.step()
            plan.step()
            halt = STOPP.exists()
            if i % 250 == 0 or halt:
                zwischenstand(stand, netz, opt, plan, i)
            if halt:
                print("angehalten bei", i, flush=True)
                sys.exit(3)
            if i % 1000 == 0 or i == 50:
                print(f"{i} {time.time() - t0:.0f}s Verlust {v.item():.3f} Prüfteil", auswerten(matrix(netz, val, m, s)) if i > 50 else "", flush=True)
    e = auswerten(matrix(netz, (lies_dw(q, "sentinel2") for q in sorted((DW / "test").glob("*.npz"))), m, s))
    print("TEST", name, e, flush=True)
    pfad = W / "modelle/kern_vergleich.json"
    alle = json.loads(pfad.read_text()) if pfad.exists() else {}
    alle[name] = {"parameter_mio": round(sum(p.numel() for p in netz.parameters()) / 1e6, 1), "schritte": SCHRITTE, "test": json.loads(json.dumps(e, default=float))}
    pfad.write_text(json.dumps(alle, ensure_ascii=False, indent=1))
