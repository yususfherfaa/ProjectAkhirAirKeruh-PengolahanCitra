"""Uji tambahan untuk laporan project: Deteksi & Klasifikasi Tingkat Kekeruhan Air.

Skrip ini memakai modul water_core.py dan konfigurasi train.py (data sintetis,
seed 42, split 80/20 stratified, KNN dengan StandardScaler) tanpa mengubahnya.
Keluaran: hasil.json dan gambar pada folder fig/.

Jalankan dari folder yang sama dengan water_core.py:
    python uji_tambahan.py
"""
import json
import os

import cv2
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
from sklearn.model_selection import StratifiedKFold, cross_val_score, train_test_split
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from water_core import KELAS, LABEL_TAMPIL, NAMA_FITUR, buat_sintetis, ekstrak_fitur, proses

SEED = 42
N_PER_KELAS = 150
OUT = "fig"
os.makedirs(OUT, exist_ok=True)

plt.rcParams.update({
    "font.family": "Liberation Serif",
    "font.size": 9,
    "axes.titlesize": 9,
    "axes.labelsize": 9,
    "figure.dpi": 100,
    "savefig.dpi": 220,
    "axes.spines.top": False,
    "axes.spines.right": False,
})
WARNA = {"jernih": "#4C9BD6", "agak_keruh": "#D9A441", "keruh": "#8B5A2B"}
SKENARIO = {0: "Latar putih (gelas lab)", 1: "Latar gelap", 2: "Latar netral (close-up)"}


def skenario_dari_gambar(img):
    """Tentukan skenario dari kecerahan sudut kiri-atas (latar belakang)."""
    v = float(img[:6, :6].mean())
    if v < 60:
        return 1
    if v > 200:
        return 0
    return 2


# ---------------------------------------------------------------- data
rng = np.random.default_rng(SEED)
citra, label = [], []
for k in KELAS:
    for _ in range(N_PER_KELAS):
        citra.append(buat_sintetis(k, rng))
        label.append(k)
label = np.array(label)
skn = np.array([skenario_dari_gambar(c) for c in citra])

procs = [proses(c) for c in citra]
X = np.array([ekstrak_fitur(p) for p in procs])
fallback = np.array([p["fallback"] for p in procs])
luas = np.array([p["luas_mask"] for p in procs])
otsu_t = np.array([p["otsu_t"] for p in procs])

idx = np.arange(len(label))
tr_i, te_i = train_test_split(idx, test_size=0.2, stratify=label, random_state=SEED)
X_tr, X_te, y_tr, y_te = X[tr_i], X[te_i], label[tr_i], label[te_i]

hasil = {}

# ---- distribusi data
dist = {}
for k in KELAS:
    dist[k] = {str(s): int(((label == k) & (skn == s)).sum()) for s in range(3)}
hasil["distribusi_skenario"] = dist
hasil["split"] = {
    "n_latih": int(len(tr_i)), "n_uji": int(len(te_i)),
    "latih_per_kelas": {k: int((y_tr == k).sum()) for k in KELAS},
    "uji_per_kelas": {k: int((y_te == k).sum()) for k in KELAS},
    "uji_per_skenario": {str(s): int((skn[te_i] == s).sum()) for s in range(3)},
}

# ---- fallback & statistik segmentasi
fb = {}
for k in KELAS:
    fb[k] = {str(s): [int(fallback[(label == k) & (skn == s)].sum()),
                      int(((label == k) & (skn == s)).sum())] for s in range(3)}
hasil["fallback"] = fb
hasil["luas_mask_per_kelas"] = {k: [float(luas[label == k].mean()), float(luas[label == k].std())] for k in KELAS}
hasil["luas_mask_per_skenario"] = {str(s): [float(luas[skn == s].mean()), float(luas[skn == s].std())] for s in range(3)}
hasil["otsu_per_skenario"] = {str(s): [float(otsu_t[skn == s].mean()), float(otsu_t[skn == s].std())] for s in range(3)}
hasil["fallback_total"] = [int(fallback.sum()), int(len(fallback))]

# ---- statistik fitur per kelas
stat = {}
for j, nm in enumerate(NAMA_FITUR):
    stat[nm] = {k: [float(X[label == k, j].mean()), float(X[label == k, j].std())] for k in KELAS}
hasil["statistik_fitur"] = stat

# ---- CV untuk K (meniru train.py)
n_min = int(min((y_tr == k).sum() for k in KELAS))
n_folds = min(5, max(2, n_min))
cv = StratifiedKFold(n_folds, shuffle=True, random_state=SEED)
k_calon = [k for k in [1, 3, 5, 7, 9, 11] if k < len(X_tr)]
skor = {}
for k in k_calon:
    m = make_pipeline(StandardScaler(), KNeighborsClassifier(n_neighbors=k, weights="distance"))
    s = cross_val_score(m, X_tr, y_tr, cv=cv)
    skor[k] = [float(s.mean()), float(s.std())]
k_best = max(skor, key=lambda k: skor[k][0])
hasil["cv"] = {"n_folds": n_folds, "skor": {str(k): v for k, v in skor.items()}, "k_best": int(k_best)}


def buat_model(k):
    return make_pipeline(StandardScaler(),
                         KNeighborsClassifier(n_neighbors=k, weights="distance", metric="euclidean"))


model = buat_model(k_best).fit(X_tr, y_tr)
pred = model.predict(X_te)
hasil["uji"] = {
    "akurasi": float(accuracy_score(y_te, pred)),
    "cm": confusion_matrix(y_te, pred, labels=KELAS).tolist(),
    "laporan": classification_report(y_te, pred, labels=KELAS, digits=3, zero_division=0, output_dict=True),
}
hasil["uji_per_skenario"] = {
    str(s): float(accuracy_score(y_te[skn[te_i] == s], pred[skn[te_i] == s])) for s in range(3)
}
# akurasi pada seluruh data (resubstitusi) sebagai pembanding
hasil["resubstitusi_latih"] = float(accuracy_score(y_tr, model.predict(X_tr)))

# ---- margin keyakinan pada data uji
proba = model.predict_proba(X_te)
hasil["keyakinan_uji"] = {
    "rata": float(proba.max(axis=1).mean()),
    "min": float(proba.max(axis=1).min()),
    "kurang_60": int((proba.max(axis=1) < 0.6).sum()),
}

# ---- indeks kekeruhan (probabilitas berbobot)
bobot = np.array([{"jernih": 0.0, "agak_keruh": 50.0, "keruh": 100.0}[c] for c in model.classes_])
ind = proba @ bobot
hasil["indeks_kekeruhan"] = {k: [float(ind[y_te == k].mean()), float(ind[y_te == k].std())] for k in KELAS}

# ---------------------------------------------------------------- uji ketahanan
def gangguan(nama, img, r):
    f = img.astype(np.float32)
    if nama == "Kecerahan x0,7":
        return np.clip(f * 0.7, 0, 255).astype(np.uint8)
    if nama == "Kecerahan x1,3":
        return np.clip(f * 1.3, 0, 255).astype(np.uint8)
    if nama == "Derau Gauss sigma=10":
        return np.clip(f + r.normal(0, 10, f.shape), 0, 255).astype(np.uint8)
    if nama == "Derau Gauss sigma=25":
        return np.clip(f + r.normal(0, 25, f.shape), 0, 255).astype(np.uint8)
    if nama == "Blur 9x9 (tidak fokus)":
        return cv2.GaussianBlur(img, (9, 9), 0)
    if nama == "Kompresi JPEG Q=30":
        ok, buf = cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, 30])
        return cv2.imdecode(buf, cv2.IMREAD_COLOR)
    if nama == "Pergeseran warna (R x1,15; B x0,85)":
        g = f.copy()
        g[:, :, 2] *= 1.15
        g[:, :, 0] *= 0.85
        return np.clip(g, 0, 255).astype(np.uint8)
    if nama == "Zoom tengah 70%":
        h, w = img.shape[:2]
        dh, dw = int(h * 0.15), int(w * 0.15)
        return img[dh:h - dh, dw:w - dw]
    return img


daftar_gangguan = [
    "Tanpa gangguan", "Kecerahan x0,7", "Kecerahan x1,3", "Derau Gauss sigma=10", "Derau Gauss sigma=25",
    "Blur 9x9 (tidak fokus)", "Kompresi JPEG Q=30", "Pergeseran warna (R x1,15; B x0,85)", "Zoom tengah 70%",
]
rob = {}
for nm in daftar_gangguan:
    r = np.random.default_rng(SEED + 7)
    Xp = np.array([ekstrak_fitur(proses(gangguan(nm, citra[i], r))) for i in te_i])
    pr = model.predict(Xp)
    per = {k: float(accuracy_score(y_te[y_te == k], pr[y_te == k])) for k in KELAS}
    rob[nm] = {"akurasi": float(accuracy_score(y_te, pr)), "per_kelas": per}
hasil["ketahanan"] = rob

# ---------------------------------------------------------------- uji lintas-skenario
los = {}
for s in range(3):
    tr = skn != s
    te = skn == s
    baris = {}
    for k in (1, 5):
        m = buat_model(k).fit(X[tr], label[tr])
        p = m.predict(X[te])
        baris[str(k)] = {
            "akurasi": float(accuracy_score(label[te], p)),
            "per_kelas": {c: float(accuracy_score(label[te][label[te] == c], p[label[te] == c])) for c in KELAS},
            "n_uji": int(te.sum()),
        }
    los[str(s)] = baris
hasil["lintas_skenario"] = los

# ---------------------------------------------------------------- ablasi grup fitur
grup = {
    "Warna RGB (6)": list(range(0, 6)),
    "Warna RGB + HSV (12)": list(range(0, 12)),
    "RGB + HSV + gray (14)": list(range(0, 14)),
    "Tanpa Sobel (16)": list(range(0, 16)),
    "Semua fitur (17)": list(range(17)),
    "Hanya fitur turunan (15-17)": [14, 15, 16],
}
abl = {}
for nm, cols in grup.items():
    m = buat_model(k_best).fit(X_tr[:, cols], y_tr)
    abl[nm] = float(accuracy_score(y_te, m.predict(X_te[:, cols])))
hasil["ablasi"] = abl

with open("hasil.json", "w", encoding="utf8") as f:
    json.dump(hasil, f, indent=1, ensure_ascii=False)


# ================================================================= GAMBAR
def rgb(img):
    return cv2.cvtColor(img, cv2.COLOR_BGR2RGB) if img.ndim == 3 else img


# --- 1. contoh citra sintetis 3 kelas x 3 skenario
fig, ax = plt.subplots(3, 3, figsize=(5.6, 5.5))
for i, k in enumerate(KELAS):
    for s in range(3):
        cand = np.where((label == k) & (skn == s))[0]
        a = ax[i, s]
        a.imshow(rgb(citra[cand[0]]))
        a.set_xticks([]); a.set_yticks([])
        for sp in a.spines.values():
            sp.set_visible(True); sp.set_color("#999999"); sp.set_linewidth(0.5)
        if i == 0:
            a.set_title(SKENARIO[s], fontsize=8)
        if s == 0:
            a.set_ylabel(LABEL_TAMPIL[k], fontsize=9, fontweight="bold")
plt.tight_layout()
plt.savefig(f"{OUT}/contoh_citra.png", bbox_inches="tight")
plt.close()

# --- 2. hasil tiap tahap: pilih 4 sampel
def pilih(k, s):
    return np.where((label == k) & (skn == s))[0][0]


contoh = [("jernih", 0), ("agak_keruh", 0), ("keruh", 0), ("jernih", 1)]
kol = ["Resize 300×300", "Gaussian blur 5×5", "Grayscale", "Otsu (mask awal)", "Opening + closing", "Area air (hasil)"]
fig, ax = plt.subplots(len(contoh), 6, figsize=(6.4, 4.5))
info_tahap = []
for r_, (k, s) in enumerate(contoh):
    p = procs[pilih(k, s)]
    imgs = [rgb(p["img"]), rgb(p["blur"]), p["gray"], p["mask_awal"], p["mask"], rgb(p["hasil"])]
    for c_, im in enumerate(imgs):
        a = ax[r_, c_]
        a.imshow(im, cmap="gray" if im.ndim == 2 else None, vmin=0, vmax=255)
        a.set_xticks([]); a.set_yticks([])
        for sp in a.spines.values():
            sp.set_visible(True); sp.set_color("#999999"); sp.set_linewidth(0.5)
        if r_ == 0:
            a.set_title(kol[c_], fontsize=6.5)
        if c_ == 0:
            a.set_ylabel(f"{LABEL_TAMPIL[k]}\n({'latar putih' if s == 0 else 'latar gelap'})", fontsize=7)
    info_tahap.append({"kelas": k, "skenario": s, "otsu_t": p["otsu_t"], "luas_mask": p["luas_mask"],
                       "fallback": bool(p["fallback"])})
hasil["contoh_tahap"] = info_tahap
plt.tight_layout(pad=0.4)
plt.savefig(f"{OUT}/tahapan.png", bbox_inches="tight")
plt.close()

# --- 3. boxplot fitur terpilih
pilih_fitur = ["mean_V", "mean_S", "mean_gray", "saturasi_rel", "indeks_kejernihan", "gradien_tajam"]
judul_fitur = {
    "mean_V": "Rata-rata V (HSV)", "mean_S": "Rata-rata S (HSV)", "mean_gray": "Rata-rata grayscale",
    "saturasi_rel": "Saturasi relatif", "indeks_kejernihan": "Indeks kejernihan", "gradien_tajam": "Gradien Sobel",
}
fig, ax = plt.subplots(2, 3, figsize=(6.2, 4.2))
for a, nm in zip(ax.ravel(), pilih_fitur):
    j = NAMA_FITUR.index(nm)
    data = [X[label == k, j] for k in KELAS]
    bp = a.boxplot(data, patch_artist=True, widths=0.55, medianprops=dict(color="black"),
                   flierprops=dict(markersize=2))
    for patch, k in zip(bp["boxes"], KELAS):
        patch.set_facecolor(WARNA[k]); patch.set_alpha(0.85)
    a.set_xticklabels(["Jernih", "Agak\nkeruh", "Keruh"], fontsize=7)
    a.set_title(judul_fitur[nm], fontsize=8)
    a.tick_params(axis="y", labelsize=7)
plt.tight_layout()
plt.savefig(f"{OUT}/fitur_boxplot.png", bbox_inches="tight")
plt.close()

# --- 4. CV vs K
fig, a = plt.subplots(figsize=(4.6, 2.9))
ks = list(skor.keys())
mu = np.array([skor[k][0] for k in ks]) * 100
sd = np.array([skor[k][1] for k in ks]) * 100
a.errorbar(ks, mu, yerr=sd, marker="o", color="#2F5D8A", capsize=3, lw=1.4)
a.set_xlabel("Nilai K"); a.set_ylabel("Akurasi validasi silang (%)")
a.set_xticks(ks)
a.set_ylim(96, 100.8)
a.grid(axis="y", alpha=0.3)
plt.tight_layout()
plt.savefig(f"{OUT}/cv_k.png", bbox_inches="tight")
plt.close()

# --- 5. confusion matrix
cm = np.array(hasil["uji"]["cm"])
fig, a = plt.subplots(figsize=(3.9, 3.4))
a.imshow(cm, cmap="Blues", vmin=0, vmax=cm.max())
a.set_xticks(range(3)); a.set_yticks(range(3))
a.set_xticklabels([LABEL_TAMPIL[k] for k in KELAS], fontsize=8)
a.set_yticklabels([LABEL_TAMPIL[k] for k in KELAS], fontsize=8)
a.set_xlabel("Kelas prediksi"); a.set_ylabel("Kelas sebenarnya")
for i in range(3):
    for j in range(3):
        a.text(j, i, str(cm[i, j]), ha="center", va="center", fontsize=11,
               color="white" if cm[i, j] > cm.max() / 2 else "black")
for sp in a.spines.values():
    sp.set_visible(True)
plt.tight_layout()
plt.savefig(f"{OUT}/confusion.png", bbox_inches="tight")
plt.close()

# --- 6. ketahanan
fig, a = plt.subplots(figsize=(6.0, 3.3))
nm = list(rob.keys())
val = [rob[n]["akurasi"] * 100 for n in nm]
cols = ["#2F5D8A" if n == "Tanpa gangguan" else "#C97B3A" for n in nm]
yy = np.arange(len(nm))[::-1]
a.barh(yy, val, color=cols, height=0.62)
a.set_yticks(yy); a.set_yticklabels(nm, fontsize=7.5)
a.set_xlim(0, 108)
a.set_xlabel("Akurasi pada 90 citra uji (%)")
for y_, v in zip(yy, val):
    a.text(v + 1, y_, f"{v:.1f}", va="center", fontsize=7.5)
plt.tight_layout()
plt.savefig(f"{OUT}/ketahanan.png", bbox_inches="tight")
plt.close()

with open("hasil.json", "w", encoding="utf8") as f:
    json.dump(hasil, f, indent=1, ensure_ascii=False)
print("selesai")