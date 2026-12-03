"""Neubau-Modell: lernt aus Bildpaaren, in denen Menschen Veränderungen markiert haben (OSCD).

Grundlage ist das Landbedeckungs-Modell. Es sieht beide Bilder und vergleicht seine inneren Merkmale statt einzelner Farben.
Damit es Jahreszeiten nicht für Neubau hält, lernt es zusätzlich mit Bildpaaren desselben Ortes aus einem einzigen Jahr (Lösung: nichts gebaut).

  neubau_training.py kreuz    Einstellungen wählen, nur mit den 12 Trainingsstädten (3 Gruppen im Wechsel)
  neubau_training.py final    mit allen 12 Städten trainieren, dann EINMAL an den 9 Teststädten messen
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
import messen  # noqa: E402
from landbedeckung_training import GERAET, STOPP, WC, neues_netz, normieren, zufall  # noqa: E402


class Neubau(nn.Module):
    """Gemeinsames Netz für beide Bilder, kleiner Kopf für den Vergleich."""

    def __init__(self):
        super().__init__()
        self.netz = neues_netz(None)
        self.kopf = nn.Sequential(nn.Conv2d(96 + 12, 48, 3, padding=1), nn.GroupNorm(8, 48), nn.ReLU(), nn.Dropout2d(0.1), nn.Conv2d(48, 1, 1))

    def merkmale(self, x):
        f = self.netz.decoder(self.netz.encoder(x))
        return f, self.netz.segmentation_head(f)

    def forward(self, a, b):
        (fa, la), (fb, lb) = self.merkmale(a), self.merkmale(b)
        return self.kopf(torch.cat([(fa - fb).abs(), fa, fb, la.softmax(1), lb.softmax(1)], 1))[:, 0]


def lade_staedte(namen):
    aus = []
    for n in namen:
        d = messen.lade(n)
        if d:
            aus.append((d["b1"], d["b2"], d["maske"].astype(np.float32), messen.gueltig(d)))
    return aus


def vorhersage(netz, b1, b2) -> np.ndarray:
    """Wahrscheinlichkeit für Neubau, gemittelt über vier Drehungen."""
    h, w = b1.shape[1:]
    p = (0, (-w) % 32, 0, (-h) % 32)
    a, b = (F.pad(torch.from_numpy(normieren(x))[None], p, mode="reflect").to(GERAET) for x in (b1, b2))
    s = 0
    with torch.no_grad():
        for k in range(4):
            s = s + torch.rot90(netz(torch.rot90(a, k, (2, 3)), torch.rot90(b, k, (2, 3))).sigmoid(), -k, (1, 2))
    return (s / 4)[0, :h, :w].cpu().numpy()


def trainiere(staedte, schritte, ruhige, samen=0):
    torch.manual_seed(samen)
    netz = Neubau()
    netz.netz.load_state_dict({k: v.float() if v.is_floating_point() else v for k, v in torch.load(W / "modelle/landbedeckung_sentinel2.pt", map_location="cpu").items()})
    netz.to(GERAET).train()
    for m in netz.modules():  # wenige Beispiele: Statistik des Vortrainings behalten
        if isinstance(m, nn.BatchNorm2d):
            m.eval()
    opt = torch.optim.AdamW([{"params": netz.netz.parameters(), "lr": 5e-5}, {"params": netz.kopf.parameters(), "lr": 1e-3}], weight_decay=0.02)
    plan = torch.optim.lr_scheduler.OneCycleLR(opt, [5e-5, 1e-3], schritte, pct_start=0.1)
    groesse = np.array([s[2].size for s in staedte], float) ** 0.5
    groesse /= groesse.sum()

    def holen(i):
        z = np.random.default_rng(samen * 10**6 + i)
        A, B, Y, G = [], [], [], []
        while len(A) < 10:
            if ruhige and len(A) >= 7:
                d = np.load(ruhige[z.integers(len(ruhige))])
                k = [k for k in d.files if k.startswith("sentinel2_") and k[-1].isdigit()]
                if len(k) < 2:
                    continue
                k = z.choice(k, 2, replace=False)
                b1, b2 = (d[x].astype(np.float32) for x in k)
                m, g = np.zeros(b1.shape[1:], np.float32), ~(np.isnan(b1).any(0) | np.isnan(b2).any(0))
            else:
                b1, b2, m, g = staedte[z.choice(len(staedte), p=groesse)]
            n = 224
            if m.shape[0] < n or m.shape[1] < n:
                continue
            for _ in range(4):  # Ausschnitte mit Veränderung bevorzugen
                y, x = z.integers(0, m.shape[0] - n + 1), z.integers(0, m.shape[1] - n + 1)
                if m[y:y + n, x:x + n].sum() > 80:
                    break
            t = [normieren(b1[:, y:y + n, x:x + n]), normieren(b2[:, y:y + n, x:x + n]), m[y:y + n, x:x + n], g[y:y + n, x:x + n]]
            r, sp = z.integers(4), z.random() < 0.5
            t = [np.rot90(v, r, (-2, -1)) for v in t]
            t = [(v[..., ::-1] if sp else v).copy() for v in t]
            for l, v in zip((A, B, Y, G), t):
                l.append(v)
        return [torch.from_numpy(np.stack(v)) for v in (A, B, Y, G)]
    with ThreadPoolExecutor(4) as p:
        warten = [p.submit(holen, i) for i in range(8)]
        for i in range(schritte):
            if i % 50 == 0 and STOPP.exists():
                print("angehalten, diese Teilrunde beginnt später neu", flush=True)
                sys.exit(3)
            a, b, y, g = (v.to(GERAET) for v in warten.pop(0).result())
            warten.append(p.submit(holen, i + 8))
            o = netz(zufall(a), zufall(b))
            g = g.float()
            bce = (F.binary_cross_entropy_with_logits(o, y, reduction="none", pos_weight=torch.tensor(3.0, device=GERAET)) * g).sum() / g.sum()
            q = o.sigmoid() * g
            v = bce + 1 - (2 * (q * y).sum() + 1) / (q.sum() + (y * g).sum() + 1)
            opt.zero_grad()
            v.backward()
            torch.nn.utils.clip_grad_norm_(netz.parameters(), 1.0)
            opt.step()
            plan.step()
    return netz.eval()


def kurve(paare) -> dict:
    """F1 je Schwelle über alle Städte zusammen."""
    aus = {}
    for s in [0.03, 0.05, 0.08, 0.1, 0.12, 0.15, *np.round(np.arange(0.2, 0.86, 0.05), 2)]:
        z = np.zeros(3)
        for p, m, g in paare:
            ist = (p > s) & g
            z += [(ist & (m > 0)).sum(), (ist & (m == 0)).sum(), (~ist & (m > 0) & g).sum()]
        aus[float(s)] = messen.zahlen(*z)
    return aus


if __name__ == "__main__":
    ruhige = sorted(WC.glob("*.npz"))
    namen = [n for n in messen.TRAIN if (messen.O / f"{n}.npz").exists()]
    einst = W / "daten/training/laeufe/neubau_einstellung.json"
    if sys.argv[1] == "kreuz":
        besser = {}
        for schritte in (600, 1500):
            paare, t0 = [], time.time()
            for f in range(3):
                teil = W / f"daten/training/laeufe/kreuz_{schritte}_{f}.npz"  # jede Teilrunde merken (je rund 10 Minuten)
                if teil.exists():
                    d = np.load(teil)
                    paare += [(d[f"p{i}"], d[f"m{i}"], d[f"g{i}"]) for i in range(len(d.files) // 3)]
                    continue
                netz = trainiere(lade_staedte([n for i, n in enumerate(namen) if i % 3 != f]), schritte, ruhige, f)
                neu = [(vorhersage(netz, a, b), m, g) for a, b, m, g in lade_staedte([n for i, n in enumerate(namen) if i % 3 == f])]
                np.savez(teil, **{f"{k}{i}": v for i, t in enumerate(neu) for k, v in zip("pmg", t)})
                paare += neu
            k = kurve(paare)
            s = max(k, key=lambda x: k[x]["f1"])
            besser[schritte] = (k[s]["f1"], s)
            print(schritte, f"{time.time() - t0:.0f}s beste Schwelle {s}", {a: round(b, 3) for a, b in k[s].items()}, flush=True)
        n = max(besser, key=lambda x: besser[x][0])
        einst.write_text(json.dumps({"schritte": n, "schwelle": besser[n][1]}))
        print("gewählt", einst.read_text())
    else:
        # Schwelle aus den gespeicherten Teilrunden bestimmen, also nur mit Trainingsstädten
        besser = {}
        for schritte in (600, 1500):
            paare = []
            for f in range(3):
                d = np.load(W / f"daten/training/laeufe/kreuz_{schritte}_{f}.npz")
                paare += [(d[f"p{i}"], d[f"m{i}"], d[f"g{i}"]) for i in range(len(d.files) // 3)]
            k = kurve(paare)
            s = max(k, key=lambda x: k[x]["f1"])
            besser[schritte] = (k[s]["f1"], s)
            print("Auswahl", schritte, s, {a: round(float(b), 3) for a, b in k[s].items()}, flush=True)
        # Das längere Training muss klar besser sein. Sonst das kürzere, seine Schwelle liegt nicht am äußersten Rand.
        n = 1500 if besser[1500][0] > besser[600][0] + 0.01 else 600
        e = {"schritte": n, "schwelle": besser[n][1], "auswahl_f1": round(float(besser[n][0]), 3)}
        einst.write_text(json.dumps(e))
        netz = trainiere(lade_staedte(namen), e["schritte"], ruhige, 11)
        torch.save({k: v.half().cpu() if v.is_floating_point() else v.cpu() for k, v in netz.state_dict().items()}, W / "modelle/neubau_sentinel2.pt")
        print("TEST, 9 unbekannte Städte, Schwelle", e["schwelle"])
        r = messen.bewerte(lambda d: vorhersage(netz, d["b1"], d["b2"]) > e["schwelle"])
        print("Gesamt", {k: round(float(v), 3) for k, v in r.items()})
        (W / "modelle/neubau.json").write_text(json.dumps({**e, "test": {k: round(float(v), 3) for k, v in r.items()}}))
