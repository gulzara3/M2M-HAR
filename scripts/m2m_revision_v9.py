"""M2M revision notebook v9 (percent-format export of M2M_Revision_v9.ipynb)."""

# %% [markdown]
# # M2M revision notebook (v9, final) for KNOSYS-D-26-28149
#
# **What Is Harmonisation Metadata Worth? From Documentation to Model via Signal-Verified LLM Extraction for
# Cross-Dataset Human Activity Recognition**
#
# This notebook produces every new number requested by the two reviewers. It reuses the cached datasets,
# documentation bundles and LLM records of the submitted run (`WORK_DIR`), keeps the submitted training code
# unchanged, and adds the analyses below. Nothing is typed by hand: every table is written from result files.
#
# | ID | What it does | Reviewer comments | Cost |
# |---|---|---|---|
# | E3-R | Retrains the 15 E3 models with checkpoints and checks them against the submitted results | basis for X1, X2, X9 | 15 runs |
# | X1 | Scores every condition on the **same labelled 5-s intervals**; reports intervals a condition cannot process | R1.1, R2.W3, R2.RC3 | inference |
# | X2 | Varies **training-side and target-side** metadata separately (5 × 5 matrix; target-side single-factor defects) | R1.2, R2.RC3 | inference |
# | X3 | Splits the unit defect into **numerical scale** and **unit text** (training side and target side) | R1.2, R2.W3, R2.RC3 | 9 runs |
# | X4 | Crosses **physical normalisation × channel text**; adds the **probe-only normalisation** baseline | R1.2, R2.RC3 | 9 runs |
# | X5 | Repeats M2 and M3 with a **second extractor** | R1.6, R2.W5 | 6 runs |
# | X6 | **Matched context budget**, reranked retrieval, **deterministic parser**, evidence recall, probe-only baseline | R1.6, R1.7 | LLM minutes |
# | X7 | Trains with the **automatic label mappings** of E5, and with a human-review budget | R1.5, R2.W4, R2.RC4 | 9 runs |
# | X8 | **Realistic label errors**: transitions, over-broad categories, plausible misassignment | R2.RC3 | 9 runs |
# | X9 | **Leak-free few-shot**: subject-disjoint and temporally blocked splits, identical across conditions | R2.W2, R2.RC2 | inference |
# | X10 | **Gyroscope-unit validation** with a physics-based probe; abstention and false-correction rates | R1.4, R2.W4, R2.RC4 | CPU |
# | X11 | **Probe stress tests**: gravity removed, no rest, atypical motion, wrong channel grouping, bad timestamps | R2.RC5 | CPU |
# | X12 | **Time per dataset** for extraction, verification and compilation; fields needing human review | R1.6, R2.RC5 | CPU |
# | X13 | **Second annotator**: template, agreement, Cohen's kappa, disagreements for adjudication | R2.W4, R2.RC4 | human |
# | X14 | **Dataset-level outer folds** with the equivalence margin pre-registered in `prereg.json` | R1.3, R2.W1, R2.RC1 | 18 runs |
#
# All comparisons are also reported **at dataset level** (seed-averaged, with leave-one-dataset-out ranges).
#
# **This is the final notebook.** It is v8 with tier 3 (X14) switched on and a pre-flight check. The 57 runs of
# tiers 1 and 2 finished on 19 Dec 2026 and are on Google Drive in `WORK_DIR/revision/`. They are found and
# skipped, so only the **18 X14 outer-fold runs** are trained (9 folds × M3 and M4 × seed 0). Each fold trains on
# eight datasets, so a run takes longer than before: about 10–12 min on the GPU of the earlier session, about 3–4 h
# in total. The analyses of X1–X13 are recomputed from the saved predictions, which takes minutes.
#
# **How to run.**
# 1. Use the same Google account and the same `WORK_DIR` as the earlier run (My Drive → M2M). Do not move,
#    rename or delete `WORK_DIR/revision/`, and do not edit `revision/prereg.json`.
# 2. Choose a GPU runtime (the same type as before if possible; High-RAM helps for eight training datasets).
# 3. Paste the Hugging Face token into `HF_TOKEN` (cell 0). Clear it again before you save or share the notebook.
# 4. *Run all*. Cell 12.0 stops with an error if it cannot find the earlier runs, so nothing is retrained by
#    mistake. It then lists the runs still to train.
# 5. If Colab disconnects, run all again: every finished run, evaluation and table is cached and skipped.
# 6. Send back `WORK_DIR/M2M_revision_assets_FULL.zip` (written by the last cell). The new tables are
#    `X14_outer_fold_accuracy`, `X14_outer_fold_rows` and `X14_confirmatory_equivalence`.
#
# The second-annotator agreement (cell 8.6) is recomputed automatically if new files are placed in
# `WORK_DIR/annotator2/`.
#
# **Check first.** Run once with `MODE = "SMOKE"` (CPU, a few minutes, synthetic data) to check the environment.

# %% [markdown]
# **Changes to the submitted pipeline (v7), all disclosed in the response letter**
#
# 1. *Unchanged:* loaders, gold records, prompts, probes, reconciliation rule, harmonisation, encoder and training loop.
# 2. *Fixed:* the placement and axis defect generators used Python's salted `hash()`; new code uses `zlib.crc32`.
# 3. *Fixed:* cached records of gated models are now loaded even when no token is given.
# 4. *New:* reconciliation policies with review routing; a physics-based gyroscope probe; a rate check that does not
#    round measured rates to 10 Hz (the submitted rule is kept for the submitted analysis).
# 5. *Removed:* HHAR from the configuration. It failed to load in the submitted run and must not enter training now.
# 6. *Correction:* in the submitted E4, the unit defect changed the numerical scale only. The channel text kept
#    the true unit. X3 adds the text-only and joint arms.

# %% [markdown]
# ## 0. Configuration

# %%
# ======================= CONFIGURATION: edit this cell only =======================
MODE = "FULL"            # "SMOKE" (CPU, minutes, synthetic) or "FULL" (GPU, real datasets)
WORK_DIR = "/content/drive/MyDrive/M2M"   # the SAME folder as the submitted run (cached sessions, docs, records)
MOUNT_DRIVE = True       # mount Google Drive at /content/drive (Colab only)
KEEP_RAW_ON_DRIVE = True
HF_TOKEN = ""            # <<< paste your Hugging Face token at run time; never commit it

# Datasets: exactly those of the submitted study (HHAR removed on purpose, see the note above)
TRAIN_DATASETS = ["hapt", "pamap2", "wisdm19", "dsads", "realdisp"]
TEST_DATASETS  = ["mhealth", "uschad", "harth", "motionsense"]
INCLUDE_OPPORTUNITY = False
MAX_WINDOWS_PER_DATASET = 20000

# Extraction (E1), as submitted
LLM_MODELS = ["Qwen/Qwen2.5-7B-Instruct", "mistralai/Mistral-7B-Instruct-v0.3", "meta-llama/Llama-3.1-8B-Instruct",
              "google/gemma-2-9b-it", "Qwen/Qwen2.5-14B-Instruct"]
RETRIEVAL_TOPK = 6
EXTRACTION_VARIANTS = ["zeroshot", "retrieval"]
EXTRACTED_MODEL_FOR_M2 = "Qwen/Qwen2.5-7B-Instruct"

# Training, as submitted
SEEDS = [0, 1, 2]
EPOCHS = 25
BATCH_SIZE = 256
TARGET_HZ = 30
WINDOW_SEC = 5.0
STRIDE_SEC = 2.5
FEWSHOT_FRACS = [0.01, 0.10]
CONDITIONS = ["M0_none", "M1_generic", "M2_extracted", "M3_verified", "M4_gold"]
TEXT_ENCODER = "sentence-transformers/all-mpnet-base-v2"
FIG_DPI = 300

# ----------------------- Revision switches -----------------------
# Training tiers run in this order. Tiers 1-2 finished on 19 Dec 2026 (57 runs, about 6 min each on the GPU used);
# finished runs are found on Drive and skipped.
RUN_TIER1 = True    # E3 retrain (15) + X3 (9) + X4 (9) + X7 (9) = 42 runs: finished, skipped (kept True so that any gap is filled)
RUN_TIER2 = True    # X5 (6) + X8 (9) = 15 runs: finished, skipped
RUN_TIER3 = True    # X14 dataset-level outer folds: 9 folds x 2 conditions x 1 seed = 18 runs (the only runs left)
ALLOW_RETRAIN_ALL = False      # safety: True only if you really want to retrain tiers 1-2 from scratch (about 6 h)
STOP_AFTER_HOURS = None        # e.g. 10.5 to stop cleanly before a Colab limit; None = no limit
RUN_X6_EXTRACTION = True       # new extraction variants (needs the LLMs: about 40 min, mostly model downloads)
RUN_E5_LLM_MAPPING = True      # recompute the constrained-LLM label mapping (needs Qwen2.5-7B, about 5 min)

SECOND_EXTRACTOR = "mistralai/Mistral-7B-Instruct-v0.3"      # X5: highest E1 composite in the submitted run
X6_MODELS = list(LLM_MODELS)                                 # X6: models for the new context variants
MATCHED_CONTEXT_WORDS = RETRIEVAL_TOPK * 220                 # X6: zero-shot budget matched to retrieval (1,320 words)
RERANK_MODEL = "cross-encoder/ms-marco-MiniLM-L-6-v2"        # X6: passage reranker
RERANK_POOL = 20                                             # X6: bi-encoder candidates passed to the reranker
INTERVAL_SEC = 5.0                                           # X1: labelled evaluation intervals (non-overlapping)
MAX_EVAL_INTERVALS = 20000                                   # X1: per dataset, class-stratified, fixed for all runs
FEWSHOT_SUBJECT_SPLITS = 3                                   # X9: random subject splits (same for every condition)
ADAPT_SUBJECT_FRAC = 0.3                                     # X9: share of held-out subjects that supply labelled data
REVIEW_BUDGET = 0.25                                         # X7: share of least-confident label mappings a person reviews
X14_CONDS = ["M3_verified", "M4_gold"]
X14_SEEDS = [0]
# Pre-specified BEFORE any X14 run (see Section 10): equivalence margin for verified vs expert metadata.
EQUIV_MARGIN_PTS = 3.0
WINDOW_CACHE_GB = 4.0          # RAM budget for cached training windows (lower it if the runtime runs out of memory)
# ===================================================================================

# %% [markdown]
# ## 1. Environment

# %%
import os, sys, json, re, io, zipfile, zlib, time, math, random, hashlib, shutil, glob, warnings, subprocess, textwrap
from pathlib import Path
from dataclasses import dataclass, field, asdict
from typing import List, Dict, Optional, Tuple, Any

IN_COLAB = "google.colab" in sys.modules or os.path.exists("/content")
if MODE == "SMOKE":
    WORK_DIR = "./m2m_smoke"
    MOUNT_DRIVE = False
if IN_COLAB and MOUNT_DRIVE:
    from google.colab import drive
    drive.mount("/content/drive")
WORK = Path(WORK_DIR); WORK.mkdir(parents=True, exist_ok=True)
# Raw downloads stay on the ephemeral Colab disk (they are only needed until sessions/ and docs/ exist); Drive keeps the small derived files.
RAW_DIR = Path(str(WORK / "raw") if (KEEP_RAW_ON_DRIVE or not IN_COLAB) else "/content/m2m_raw"); RAW_DIR.mkdir(parents=True, exist_ok=True)
for sub in ["sessions", "docs", "gold", "extracted", "audit", "windows", "runs", "figures", "tables", "results"]:
    (WORK / sub).mkdir(exist_ok=True)
print("Work dir:", WORK.resolve(), "| raw dir:", RAW_DIR, "| mode:", MODE, "| colab:", IN_COLAB)

def pip_install(pkgs):
    cmd = [sys.executable, "-m", "pip", "install", "-q"] + pkgs
    r = subprocess.run(cmd, capture_output=True, text=True)
    if r.returncode != 0:
        print(r.stderr[-2000:])
if MODE == "FULL":
    pip_install(["transformers>=4.44", "accelerate", "bitsandbytes", "json-repair",
                 "pypdf", "beautifulsoup4", "requests", "scipy", "scikit-learn", "nltk", "pyarrow", "tqdm", "tabulate"])
else:
    pip_install(["json-repair", "scipy", "scikit-learn", "tqdm", "tabulate"])

import numpy as np, pandas as pd
import torch, torch.nn as nn, torch.nn.functional as F
from scipy import signal as spsignal
from sklearn.metrics import f1_score, accuracy_score
from sklearn.linear_model import LogisticRegression
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from tqdm.auto import tqdm
warnings.filterwarnings("ignore")
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
print("torch", torch.__version__, "| device", DEVICE,
      "|", torch.cuda.get_device_name(0) if DEVICE == "cuda" else "")

def set_seed(s):
    random.seed(s); np.random.seed(s); torch.manual_seed(s)
    if DEVICE == "cuda": torch.cuda.manual_seed_all(s)

def jdump(obj, path):
    Path(path).write_text(json.dumps(obj, indent=2, default=lambda o: o.tolist() if hasattr(o, "tolist") else str(o)))
def jload(path):
    return json.loads(Path(path).read_text())
def log_manifest(**kw):
    kw["time"] = time.strftime("%Y-%m-%d %H:%M:%S")
    with open(WORK / "runs" / "manifest.jsonl", "a") as f: f.write(json.dumps(kw, default=str) + "\n")

# ---- Publication plotting style (validated categorical palette; sequential = single hue) ----
PALETTE = ["#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#e87ba4", "#008300", "#6250d6", "#e34948"]
SEQ_CMAP = matplotlib.colors.LinearSegmentedColormap.from_list("seqblue", ["#eef4fc", "#9cc3ee", "#2a78d6", "#123d73"])
plt.rcParams.update({
    "figure.dpi": 110, "savefig.dpi": FIG_DPI, "font.family": "DejaVu Sans", "font.size": 9,
    "axes.titlesize": 10, "axes.labelsize": 9, "legend.fontsize": 8, "xtick.labelsize": 8, "ytick.labelsize": 8,
    "axes.spines.top": False, "axes.spines.right": False, "axes.grid": True, "grid.color": "#e6e6e3",
    "grid.linewidth": 0.6, "axes.axisbelow": True, "axes.edgecolor": "#52514e", "axes.linewidth": 0.8,
    "legend.frameon": False, "savefig.bbox": "tight", "pdf.fonttype": 42})
def savefig(fig, name):
    for ext in ("pdf", "png"):
        fig.savefig(WORK / "figures" / f"{name}.{ext}")
    print("saved figure", name)
def save_table(df, name, caption="", index=False, float_fmt="%.3f"):
    df.to_csv(WORK / "tables" / f"{name}.csv", index=index)
    (WORK / "tables" / f"{name}.md").write_text(df.to_markdown(index=index, floatfmt=float_fmt.replace("%", "")))
    (WORK / "tables" / f"{name}.tex").write_text(df.to_latex(index=index, caption=caption, label=f"tab:{name}",
                                                             float_format=float_fmt, escape=True))
    print("saved table", name)

# %% [markdown]
# ## 2. Data sets: registry, download, unified session format
#
# Every data set is parsed into the same structure — a list of **sessions** (one subject, one contiguous activity),
# each an `N × C` float array in *native* units, plus the channel list the loader used. Native units are kept on
# purpose: the verification probes (Section 5) must be able to catch documentation that says `g` when the data is
# in m/s². Harmonisation happens later, driven by a *record*, never hard-coded.

# %%
@dataclass
class Channel:
    modality: str      # accelerometer | gyroscope | magnetometer
    axis: str          # x | y | z
    placement: str     # body location, free text normalised later
    unit: str          # g | m/s^2 | rad/s | deg/s | milli-g | a.u.

@dataclass
class Session:
    subject: str
    label: str                 # raw label string as the data set names it
    data: np.ndarray           # [N, C] float32, native units
    rate_hz: Optional[float]   # per-session rate when measurable from timestamps, else None
    timestamps: Optional[np.ndarray] = None   # seconds, if the data set has them

def ch_block(placement, unit_acc, unit_gyro=None, modalities=("accelerometer", "gyroscope")):
    out = []
    for m in modalities:
        u = unit_acc if m == "accelerometer" else (unit_gyro or "rad/s")
        for ax in "xyz": out.append(Channel(m, ax, placement, u))
    return out

UCI = "https://archive.ics.uci.edu/static/public/{id}/{slug}.zip"
DATASET_REGISTRY = {
 "hapt":        dict(name="HAPT (UCI-HAR raw with postural transitions)", uci_id=341,
                     slug="smartphone+based+recognition+of+human+activities+and+postural+transitions", rate=50,
                     page="https://archive.ics.uci.edu/dataset/341/smartphone+based+recognition+of+human+activities+and+postural+transitions"),
 "pamap2":      dict(name="PAMAP2", uci_id=231, slug="pamap2+physical+activity+monitoring", rate=100,
                     page="https://archive.ics.uci.edu/dataset/231/pamap2+physical+activity+monitoring"),
 "mhealth":     dict(name="MHEALTH", uci_id=319, slug="mhealth+dataset", rate=50,
                     page="https://archive.ics.uci.edu/dataset/319/mhealth+dataset"),
 "wisdm19":     dict(name="WISDM 2019 (phone accelerometer)", uci_id=507,
                     slug="wisdm+smartphone+and+smartwatch+activity+and+biometrics+dataset", rate=20,
                     page="https://archive.ics.uci.edu/dataset/507/wisdm+smartphone+and+smartwatch+activity+and+biometrics+dataset"),
 "dsads":       dict(name="DSADS (Daily and Sports Activities)", uci_id=256, slug="daily+and+sports+activities", rate=25,
                     page="https://archive.ics.uci.edu/dataset/256/daily+and+sports+activities"),
 "realdisp":    dict(name="REALDISP (ideal placement)", uci_id=305, slug="realdisp+activity+recognition+dataset", rate=50,
                     page="https://archive.ics.uci.edu/dataset/305/realdisp+activity+recognition+dataset"),
 "hhar":        dict(name="HHAR (Heterogeneity HAR, phone accelerometer)", uci_id=344, slug="heterogeneity+activity+recognition", rate=None,
                     page="https://archive.ics.uci.edu/dataset/344/heterogeneity+activity+recognition"),
 "harth":       dict(name="HARTH", uci_id=779, slug="harth", rate=50,
                     page="https://archive.ics.uci.edu/dataset/779/harth"),
 "opportunity": dict(name="OPPORTUNITY", uci_id=226, slug="opportunity+activity+recognition", rate=30,
                     page="https://archive.ics.uci.edu/dataset/226/opportunity+activity+recognition"),
 "motionsense": dict(name="MotionSense", url="https://github.com/mmalekzadeh/motion-sense/raw/master/data/A_DeviceMotion_data.zip",
                     rate=50, page="https://raw.githubusercontent.com/mmalekzadeh/motion-sense/master/README.md"),
 "uschad":      dict(name="USC-HAD", url="http://sipi.usc.edu/had/USC-HAD.zip", rate=100,
                     page="http://sipi.usc.edu/had/"),
}
for k, v in DATASET_REGISTRY.items():
    if "uci_id" in v: v["url"] = UCI.format(id=v["uci_id"], slug=v["slug"])
if INCLUDE_OPPORTUNITY and "opportunity" not in TRAIN_DATASETS: TRAIN_DATASETS.append("opportunity")

def download(url, dest, retries=3):
    dest = Path(dest)
    if dest.exists() and dest.stat().st_size > 0: return dest
    import requests
    for i in range(retries):
        try:
            with requests.get(url, stream=True, timeout=120, headers={"User-Agent": "Mozilla/5.0"}) as r:
                r.raise_for_status(); tmp = dest.with_suffix(".part")
                with open(tmp, "wb") as f:
                    for chunk in r.iter_content(1 << 20): f.write(chunk)
                tmp.rename(dest); return dest
        except Exception as e:
            print(f"  download attempt {i+1} failed: {e}"); time.sleep(3)
    raise RuntimeError(f"could not download {url}")

def fetch_zip(key):
    """Download and extract (recursively, for zips-in-zips) into raw/<key>/. Returns the extraction root."""
    spec = DATASET_REGISTRY[key]; root = RAW_DIR / key
    if (root / ".done").exists(): return root
    root.mkdir(parents=True, exist_ok=True)
    z = download(spec["url"], root / "download.zip")
    with zipfile.ZipFile(z) as zf: zf.extractall(root)
    for inner in list(root.rglob("*.zip")):
        if inner.name == "download.zip": continue
        try:
            with zipfile.ZipFile(inner) as zf: zf.extractall(inner.parent)
        except zipfile.BadZipFile: pass
    (root / ".done").write_text("ok"); return root

def find(root, pattern):
    hits = sorted(Path(root).rglob(pattern)); return hits

def segments_from_labels(labels, min_len):
    """Yield (start, end, label) for contiguous runs of a label array, skipping None/'null'."""
    labels = np.asarray(labels, dtype=object); n = len(labels); i = 0
    while i < n:
        j = i
        while j < n and labels[j] == labels[i]: j += 1
        if labels[i] not in (None, "null", "0", 0, "nan") and (j - i) >= min_len:
            yield i, j, str(labels[i])
        i = j

def rate_from_timestamps(t):
    t = np.asarray(t, dtype=float); d = np.diff(t); d = d[(d > 0) & np.isfinite(d)]
    return float(1.0 / np.median(d)) if len(d) > 10 else None

# %% [markdown]
# ### 2.1 Loaders (one per data set). Each returns `(sessions, channels)`.

# %%
def load_hapt(root):
    base = find(root, "RawData")[0]
    acts = {int(l.split()[0]): l.split()[1].lower().replace("_", " ") for l in (base.parent / "activity_labels.txt").read_text().splitlines() if l.strip()}
    lab = np.loadtxt(base / "labels.txt", dtype=int)  # exp, user, act, start, end
    sessions = []
    for exp, user, act, s, e in lab:
        acc = np.loadtxt(base / f"acc_exp{exp:02d}_user{user:02d}.txt")
        gyr = np.loadtxt(base / f"gyro_exp{exp:02d}_user{user:02d}.txt")
        x = np.hstack([acc[s:e+1], gyr[s:e+1]]).astype(np.float32)
        if len(x) >= 50: sessions.append(Session(f"u{user}", acts[act], x, None))
    return sessions, ch_block("waist (smartphone)", "g", "rad/s")

PAMAP2_ACTS = {1:"lying",2:"sitting",3:"standing",4:"walking",5:"running",6:"cycling",7:"Nordic walking",9:"watching TV",
               10:"computer work",11:"car driving",12:"ascending stairs",13:"descending stairs",16:"vacuum cleaning",
               17:"ironing",18:"folding laundry",19:"house cleaning",20:"playing soccer",24:"rope jumping"}
def load_pamap2(root):
    files = find(root, "Protocol/subject*.dat"); sessions = []
    cols = {"hand": (4, 10), "chest": (21, 27), "ankle": (38, 44)}  # acc16 start, gyro start (0-indexed)
    for f in files:
        df = pd.read_csv(f, sep=r"\s+", header=None).interpolate(limit_direction="both")
        t = df[0].values; act = df[1].values.astype(int)
        parts = []
        for p, (a, g) in cols.items(): parts += [df.iloc[:, a:a+3].values, df.iloc[:, g:g+3].values]
        x = np.hstack(parts).astype(np.float32)
        for s, e, lab in segments_from_labels([PAMAP2_ACTS.get(a) for a in act], 200):
            sessions.append(Session(f.stem, lab, x[s:e], rate_from_timestamps(t[s:e]), t[s:e]))
    ch = ch_block("wrist (dominant arm)", "m/s^2") + ch_block("chest", "m/s^2") + ch_block("ankle (dominant side)", "m/s^2")
    return sessions, ch

MHEALTH_ACTS = {1:"standing still",2:"sitting and relaxing",3:"lying down",4:"walking",5:"climbing stairs",6:"waist bends forward",
                7:"frontal elevation of arms",8:"knees bending (crouching)",9:"cycling",10:"jogging",11:"running",12:"jump front and back"}
def load_mhealth(root):
    sessions = []
    for f in find(root, "mHealth_subject*.log"):
        a = np.loadtxt(f); lab = a[:, 23].astype(int)
        x = np.hstack([a[:, 0:3], a[:, 5:8], a[:, 8:11], a[:, 14:17], a[:, 17:20]]).astype(np.float32)
        for s, e, l in segments_from_labels([MHEALTH_ACTS.get(v) for v in lab], 100):
            sessions.append(Session(f.stem, l, x[s:e], None))
    ch = ch_block("chest", "m/s^2", modalities=("accelerometer",)) + ch_block("left ankle", "m/s^2", "deg/s") + ch_block("right lower arm", "m/s^2", "deg/s")
    return sessions, ch

WISDM_ACTS = {"A":"walking","B":"jogging","C":"stairs","D":"sitting","E":"standing","F":"typing","G":"brushing teeth","H":"eating soup",
              "I":"eating chips","J":"eating pasta","K":"drinking from cup","L":"eating sandwich","M":"kicking (soccer ball)",
              "O":"playing catch with tennis ball","P":"dribbling (basketball)","Q":"writing","R":"clapping","S":"folding clothes"}
def load_wisdm19(root):
    sessions = []
    for f in find(root, "raw/phone/accel/data_*_accel_phone.txt"):
        rows = [l.strip().rstrip(";").split(",") for l in f.read_text().splitlines() if l.strip()]
        df = pd.DataFrame(rows, columns=["subj", "act", "t", "x", "y", "z"])
        df[["t", "x", "y", "z"]] = df[["t", "x", "y", "z"]].astype(float)
        for act, g in df.groupby("act", sort=False):
            g = g.sort_values("t"); x = g[["x", "y", "z"]].values.astype(np.float32); t = g["t"].values / 1e9
            if len(x) >= 100 and act in WISDM_ACTS:
                sessions.append(Session(f"s{g.subj.iloc[0]}", WISDM_ACTS[act], x, rate_from_timestamps(t), t))
    return sessions, ch_block("front trouser pocket (smartphone)", "m/s^2", modalities=("accelerometer",))

DSADS_ACTS = ["sitting","standing","lying on back","lying on right side","ascending stairs","descending stairs","standing in elevator still",
              "moving around in elevator","walking in parking lot","walking on treadmill (flat, 4 km/h)","walking on treadmill (15 deg incline)",
              "running on treadmill (8 km/h)","exercising on stepper","exercising on cross trainer","cycling on exercise bike (horizontal)",
              "cycling on exercise bike (vertical)","rowing","jumping","playing basketball"]
def load_dsads(root):
    sessions = []; base = [p for p in find(root, "a01") if p.is_dir()][0].parent
    for a in range(1, 20):
        for p in range(1, 9):
            segs = sorted((base / f"a{a:02d}" / f"p{p}").glob("s*.txt"))
            if not segs: continue
            x = np.vstack([np.loadtxt(s, delimiter=",") for s in segs])
            keep = []
            for u in range(5): keep += list(range(u*9, u*9+6))   # acc3 + gyro3 per unit, drop mag
            sessions.append(Session(f"p{p}", DSADS_ACTS[a-1], x[:, keep].astype(np.float32), None))
    ch = []
    for pl in ["torso", "right arm", "left arm", "right leg", "left leg"]: ch += ch_block(pl, "m/s^2")
    return sessions, ch

REALDISP_ACTS = ["walking","jogging","running","jump up","jump front and back","jump sideways","jump legs/arms open/closed","jump rope",
 "trunk twist (arms outstretched)","trunk twist (elbows bent)","waist bends forward","waist rotation","waist bends (reach foot with opposite hand)",
 "reach heels backwards","lateral bend","lateral bend with arm up","repetitive forward stretching","upper trunk and lower body opposite twist",
 "lateral elevation of arms","frontal elevation of arms","frontal hand claps","frontal crossing of arms","shoulders high-amplitude rotation",
 "shoulders low-amplitude rotation","arms inner rotation","knees (alternating) to the breast","heels (alternating) to the backside",
 "knees bending (crouching)","knees (alternating) bending forward","rotation on the knees","rowing","elliptical bike","cycling"]
REALDISP_PLACES = ["right lower arm","right upper arm","back","left upper arm","left lower arm","right calf","right thigh","left thigh","left calf"]
def load_realdisp(root):
    sessions = []
    for f in find(root, "subject*_ideal.log"):
        a = np.loadtxt(f); t = a[:, 0] + a[:, 1] / 1e6; lab = a[:, 119].astype(int)
        keep = []
        for s in range(9): keep += list(range(2 + s*13, 2 + s*13 + 6))
        x = a[:, keep].astype(np.float32)
        for s, e, l in segments_from_labels([REALDISP_ACTS[v-1] if 1 <= v <= 33 else None for v in lab], 100):
            sessions.append(Session(f.stem.split("_")[0], l, x[s:e], rate_from_timestamps(t[s:e]), t[s:e]))
    ch = []
    for pl in REALDISP_PLACES: ch += ch_block(pl, "m/s^2")
    return sessions, ch

def load_hhar(root, max_rows=6_000_000):
    f = find(root, "Phones_accelerometer.csv")[0]
    parts = []
    for chunk in pd.read_csv(f, usecols=["Creation_Time", "x", "y", "z", "User", "Device", "gt"], nrows=max_rows, chunksize=500_000,
                             dtype={"x": "float32", "y": "float32", "z": "float32", "User": "category", "Device": "category", "gt": "category"}):
        parts.append(chunk[chunk.gt.notna() & (chunk.gt.astype(str) != "null")])
    df = pd.concat(parts, ignore_index=True); del parts
    sessions = []
    for (u, d, g), grp in df.groupby(["User", "Device", "gt"], sort=False):
        grp = grp.sort_values("Creation_Time"); t = grp.Creation_Time.values / 1e9
        x = grp[["x", "y", "z"]].values.astype(np.float32)
        if len(x) >= 200: sessions.append(Session(f"{u}_{d}", {"bike":"cycling","sit":"sitting","stand":"standing","walk":"walking",
                                                                "stairsup":"ascending stairs","stairsdown":"descending stairs"}[g],
                                                  x, rate_from_timestamps(t), t))
    return sessions, ch_block("waist (smartphone in pouch)", "m/s^2", modalities=("accelerometer",))

HARTH_ACTS = {1:"walking",2:"running",3:"shuffling",4:"ascending stairs",5:"descending stairs",6:"standing",7:"sitting",8:"lying",
              13:"cycling (sit)",14:"cycling (stand)",130:"cycling (sit, inactive)",140:"cycling (stand, inactive)"}
def load_harth(root):
    sessions = []
    for f in find(root, "S0*.csv"):
        df = pd.read_csv(f); t = pd.to_datetime(df["timestamp"]).astype("int64").values / 1e9
        x = df[["back_x","back_y","back_z","thigh_x","thigh_y","thigh_z"]].values.astype(np.float32)
        for s, e, l in segments_from_labels([HARTH_ACTS.get(v) for v in df["label"].values], 100):
            sessions.append(Session(f.stem, l, x[s:e], rate_from_timestamps(t[s:e]), t[s:e]))
    ch = ch_block("lower back", "g", modalities=("accelerometer",)) + ch_block("right thigh", "g", modalities=("accelerometer",))
    return sessions, ch

MS_ACTS = {"dws":"walking downstairs","ups":"walking upstairs","wlk":"walking","jog":"jogging","sit":"sitting","std":"standing"}
def load_motionsense(root):
    sessions = []
    for d in sorted([p for p in find(root, "*_*") if p.is_dir() and p.name[:3] in MS_ACTS]):
        for f in sorted(d.glob("sub_*.csv")):
            df = pd.read_csv(f)
            acc = df[["userAcceleration.x","userAcceleration.y","userAcceleration.z"]].values + df[["gravity.x","gravity.y","gravity.z"]].values
            gyr = df[["rotationRate.x","rotationRate.y","rotationRate.z"]].values
            sessions.append(Session(f.stem, MS_ACTS[d.name[:3]], np.hstack([acc, gyr]).astype(np.float32), None))
    return sessions, ch_block("front trouser pocket (smartphone)", "g", "rad/s")

USC_ACTS = {1:"walking forward",2:"walking left",3:"walking right",4:"walking upstairs",5:"walking downstairs",6:"running forward",
            7:"jumping up",8:"sitting",9:"standing",10:"sleeping",11:"elevator up",12:"elevator down"}
def load_uschad(root):
    from scipy.io import loadmat
    sessions = []
    for f in find(root, "Subject*/a*t*.mat"):
        m = loadmat(f); x = m["sensor_readings"].astype(np.float32)
        a = int(re.search(r"a(\d+)t", f.name).group(1))
        sessions.append(Session(f.parent.name, USC_ACTS[a], x, None))
    return sessions, ch_block("front right hip", "g", "deg/s")

def load_opportunity(root):
    sessions = []
    for f in find(root, "S*-ADL*.dat") + find(root, "S*-Drill.dat"):
        a = np.loadtxt(f); t = a[:, 0] / 1000.0
        keep = []
        for s in range(5): keep += list(range(37 + s*13, 37 + s*13 + 6))   # BACK, RUA, RLA, LUA, LLA: acc3 + gyro3
        x = a[:, keep]; x = pd.DataFrame(x).interpolate(limit_direction="both").values.astype(np.float32)
        loco = {1:"standing",2:"walking",4:"sitting",5:"lying"}
        for s, e, l in segments_from_labels([loco.get(int(v)) for v in a[:, 243]], 60):
            sessions.append(Session(f.name.split("-")[0], l, x[s:e], rate_from_timestamps(t[s:e]), t[s:e]))
    ch = []
    for pl in ["back", "right upper arm", "right lower arm", "left upper arm", "left lower arm"]: ch += ch_block(pl, "milli-g", "deg/s")
    return sessions, ch

LOADERS = dict(hapt=load_hapt, pamap2=load_pamap2, mhealth=load_mhealth, wisdm19=load_wisdm19, dsads=load_dsads, realdisp=load_realdisp,
               hhar=load_hhar, harth=load_harth, motionsense=load_motionsense, uschad=load_uschad, opportunity=load_opportunity)

# %% [markdown]
# ### 2.2 SMOKE-mode synthetic data sets (three "data sets" with known, deliberately heterogeneous metadata)

# %%
SYN_SPECS = {
  "syn_a": dict(rate=50, unit="g", gunit="rad/s", places=["wrist", "ankle"], acts=["walking", "running", "sitting", "standing", "ascending stairs"], n_subj=6),
  "syn_b": dict(rate=100, unit="m/s^2", gunit="deg/s", places=["chest"], acts=["walking", "jogging", "lying", "standing", "cycling"], n_subj=5),
  "syn_c": dict(rate=25, unit="m/s^2", gunit="rad/s", places=["waist", "thigh"], acts=["walking", "running", "sitting", "descending stairs"], n_subj=4),
}
CANON_FREQ = {"walking": 1.8, "running": 2.8, "jogging": 2.5, "sitting": 0.0, "standing": 0.0, "lying": 0.0, "ascending stairs": 1.4,
              "descending stairs": 1.6, "cycling": 1.2}
def make_synthetic(key, seed=0):
    """Physically consistent synthetic IMU: each sensor tilts about its x-axis, so the gravity direction seen by the
    accelerometer and the angular rate of the gyroscope agree (d g/dt = -omega x g). Deterministic."""
    rng = np.random.default_rng(seed + zlib.crc32(key.encode()) % 1000); sp = SYN_SPECS[key]
    scale = 9.81 if sp["unit"] == "m/s^2" else 1.0; gscale = 180 / np.pi if sp["gunit"] == "deg/s" else 1.0; with_ts = key != "syn_b"
    sessions = []
    for s in range(sp["n_subj"]):
        for act in sp["acts"]:
            n = int(sp["rate"] * rng.uniform(22, 36)); t = np.arange(n) / sp["rate"]; f0 = CANON_FREQ[act]; f = max(f0, 0.3); parts = []
            for pi, pl in enumerate(sp["places"]):
                amp = (0.5 if f0 > 0 else 0.01) * (1.4 if ("ankle" in pl or "thigh" in pl) else 1.0); tilt = 1.2 if act == "lying" else 0.1 * pi
                th = tilt + amp * np.sin(2 * np.pi * f * t + pi); thd = amp * 2 * np.pi * f * np.cos(2 * np.pi * f * t + pi)
                acc = np.stack([np.zeros(n), np.sin(th), np.cos(th)], 1) + (0.04 if f0 > 0 else 0.01) * rng.standard_normal((n, 3))
                acc[:, 0] += (0.1 * f0) * np.sin(4 * np.pi * f * t)
                gyr = np.stack([thd, np.zeros(n), np.zeros(n)], 1) + 0.02 * rng.standard_normal((n, 3))
                parts += [acc * scale, gyr * gscale]
            sessions.append(Session(f"s{s}", act, np.hstack(parts).astype(np.float32), rate_from_timestamps(t) if with_ts else None, t if with_ts else None))
    ch = []
    for pl in sp["places"]: ch += ch_block(pl, sp["unit"], sp["gunit"])
    return sessions, ch
SYN_DOCS = {
 "syn_a": "SynA data set. Six volunteers wore two inertial units, one on the wrist and one on the ankle. Each unit recorded tri-axial acceleration in g and angular velocity in rad/s at 50 Hz. Activities: walking, running, sitting, standing and ascending stairs, performed in a laboratory under a scripted protocol.",
 "syn_b": "SynB corpus. A single chest-mounted IMU sampled at 100 Hz. Acceleration is given in m/s^2, gyroscope in deg/s. Five subjects performed walking, jogging, lying, standing and cycling in a gym (experimental protocol).",
 "syn_c": "SynC. Four participants, sensors at the waist and the thigh, 25 Hz, acceleration in m/s^2 and gyroscope in rad/s. Labels: walking, running, sitting, descending stairs. Free-living observational recording.",
}

# %% [markdown]
# ### 2.3 Build the session store

# %%
def build_sessions(key):
    out = WORK / "sessions" / f"{key}.pkl"
    if out.exists():
        import pickle; return pickle.load(open(out, "rb"))
    print(f"[{key}] loading ...")
    if MODE == "SMOKE": sessions, channels = make_synthetic(key)
    else:
        root = fetch_zip(key); sessions, channels = LOADERS[key](root)
    store = dict(sessions=sessions, channels=[asdict(c) for c in channels])
    import pickle; pickle.dump(store, open(out, "wb"))
    print(f"[{key}] {len(sessions)} sessions, {len(channels)} channels, {len(set(s.label for s in sessions))} labels, "
          f"{len(set(s.subject for s in sessions))} subjects")
    return store

if MODE == "SMOKE":
    TRAIN_DATASETS, TEST_DATASETS = ["syn_a", "syn_b"], ["syn_c"]
    for k in SYN_SPECS: DATASET_REGISTRY[k] = dict(name=k, rate=SYN_SPECS[k]["rate"])
ALL_DATASETS = TRAIN_DATASETS + TEST_DATASETS
STORES = {}
for k in ALL_DATASETS:
    try: STORES[k] = build_sessions(k)
    except Exception as e:
        print(f"[{k}] FAILED: {e!r} — dropping this data set");
for k in list(ALL_DATASETS):
    if k not in STORES:
        if k in TRAIN_DATASETS: TRAIN_DATASETS.remove(k)
        if k in TEST_DATASETS: TEST_DATASETS.remove(k)
ALL_DATASETS = TRAIN_DATASETS + TEST_DATASETS
print("Data sets available:", ALL_DATASETS)

overview = pd.DataFrame([dict(dataset=k, name=DATASET_REGISTRY[k]["name"], sessions=len(v["sessions"]),
                              subjects=len(set(s.subject for s in v["sessions"])), labels=len(set(s.label for s in v["sessions"])),
                              channels=len(v["channels"]), placements=len(set(c["placement"] for c in v["channels"])),
                              hours=round(sum(len(s.data) for s in v["sessions"]) / (DATASET_REGISTRY[k]["rate"] or 100) / 3600, 1),
                              split="train" if k in TRAIN_DATASETS else "test") for k, v in STORES.items()])
save_table(overview, "T1_datasets_overview", "Data sets used in this study.")
overview

# %% [markdown]
# ## 3. Harmonisation records: schema, canonical activity taxonomy, gold records
#
# The **harmonisation record** is the paper's central object: the subset of a data set's metadata that a cross-data
# set model needs. Its fields are a projection of the canonical HAR metadata ontology onto what the model consumes.
# The gold records below were written by the authors from the official documentation of each data set; the data
# probes in Section 5 check them too, so author mistakes surface rather than hide.

# %%
RECORD_FIELDS = ["sampling_rate_hz", "n_participants", "devices", "sensor_placements", "modalities",
                 "accelerometer_unit", "gyroscope_unit", "activities", "protocol_type", "setting"]
FIELD_HELP = {
 "sampling_rate_hz": "Nominal sampling frequency of the inertial sensors in Hz (a number; use the modal value if several).",
 "n_participants": "Number of human subjects/participants/volunteers who contributed data (integer).",
 "devices": "Recording devices or sensor products (e.g. 'Samsung Galaxy S II smartphone', 'Xsens MTx', 'Shimmer2', 'Axivity AX3').",
 "sensor_placements": "Body locations where sensors were worn (e.g. 'waist', 'chest', 'right wrist', 'ankle', 'front trouser pocket').",
 "modalities": "Sensor modalities recorded, from: accelerometer, gyroscope, magnetometer, heart rate, ECG, temperature, other.",
 "accelerometer_unit": "Unit of the accelerometer values in the data files: one of 'g', 'm/s^2', 'milli-g', or null if not stated.",
 "gyroscope_unit": "Unit of the gyroscope values: one of 'rad/s', 'deg/s', or null if not stated / no gyroscope.",
 "activities": "The list of activity class names exactly as the data set labels them.",
 "protocol_type": "One of 'experimental' (scripted activities), 'observational' (free-living), 'survey', or null.",
 "setting": "One of 'laboratory', 'free-living', 'both', or null.",
}

CANONICAL_ACTIVITIES = ["walking","running","jogging","sitting","standing","lying","ascending stairs","descending stairs","cycling",
    "nordic walking","jumping","rope jumping","vacuum cleaning","ironing","folding laundry","house cleaning","computer work","watching tv",
    "car driving","playing sport","elevator","exercise (upper body)","exercise (lower body)","rowing","eating","drinking","writing/typing",
    "brushing teeth","clapping","transition","sleeping","shuffling","other"]

def _m(prefixes, canon):
    return {p: canon for p in prefixes}
CANON_MAP = {}   # dataset -> {raw label -> canonical}
CANON_MAP["hapt"] = {"walking":"walking","walking upstairs":"ascending stairs","walking downstairs":"descending stairs","sitting":"sitting",
    "standing":"standing","laying":"lying","stand to sit":"transition","sit to stand":"transition","sit to lie":"transition","lie to sit":"transition",
    "stand to lie":"transition","lie to stand":"transition"}
CANON_MAP["pamap2"] = {"lying":"lying","sitting":"sitting","standing":"standing","walking":"walking","running":"running","cycling":"cycling",
    "Nordic walking":"nordic walking","watching TV":"watching tv","computer work":"computer work","car driving":"car driving",
    "ascending stairs":"ascending stairs","descending stairs":"descending stairs","vacuum cleaning":"vacuum cleaning","ironing":"ironing",
    "folding laundry":"folding laundry","house cleaning":"house cleaning","playing soccer":"playing sport","rope jumping":"rope jumping"}
CANON_MAP["mhealth"] = {"standing still":"standing","sitting and relaxing":"sitting","lying down":"lying","walking":"walking","climbing stairs":"ascending stairs",
    "waist bends forward":"exercise (upper body)","frontal elevation of arms":"exercise (upper body)","knees bending (crouching)":"exercise (lower body)",
    "cycling":"cycling","jogging":"jogging","running":"running","jump front and back":"jumping"}
CANON_MAP["wisdm19"] = {"walking":"walking","jogging":"jogging","stairs":"ascending stairs","sitting":"sitting","standing":"standing","typing":"writing/typing",
    "brushing teeth":"brushing teeth","eating soup":"eating","eating chips":"eating","eating pasta":"eating","drinking from cup":"drinking",
    "eating sandwich":"eating","kicking (soccer ball)":"playing sport","playing catch with tennis ball":"playing sport","dribbling (basketball)":"playing sport",
    "writing":"writing/typing","clapping":"clapping","folding clothes":"folding laundry"}
CANON_MAP["dsads"] = {"sitting":"sitting","standing":"standing","lying on back":"lying","lying on right side":"lying","ascending stairs":"ascending stairs",
    "descending stairs":"descending stairs","standing in elevator still":"elevator","moving around in elevator":"elevator","walking in parking lot":"walking",
    "walking on treadmill (flat, 4 km/h)":"walking","walking on treadmill (15 deg incline)":"walking","running on treadmill (8 km/h)":"running",
    "exercising on stepper":"exercise (lower body)","exercising on cross trainer":"exercise (lower body)","cycling on exercise bike (horizontal)":"cycling",
    "cycling on exercise bike (vertical)":"cycling","rowing":"rowing","jumping":"jumping","playing basketball":"playing sport"}
CANON_MAP["realdisp"] = {a: ("walking" if a=="walking" else "jogging" if a=="jogging" else "running" if a=="running" else "rope jumping" if a=="jump rope"
    else "jumping" if a.startswith("jump") else "rowing" if a=="rowing" else "cycling" if a in ("cycling","elliptical bike")
    else "exercise (lower body)" if any(w in a for w in ("knees","heels","rotation on the knees")) else "exercise (upper body)") for a in REALDISP_ACTS}
CANON_MAP["hhar"] = {"cycling":"cycling","sitting":"sitting","standing":"standing","walking":"walking","ascending stairs":"ascending stairs","descending stairs":"descending stairs"}
CANON_MAP["harth"] = {"walking":"walking","running":"running","shuffling":"shuffling","ascending stairs":"ascending stairs","descending stairs":"descending stairs",
    "standing":"standing","sitting":"sitting","lying":"lying","cycling (sit)":"cycling","cycling (stand)":"cycling","cycling (sit, inactive)":"cycling","cycling (stand, inactive)":"cycling"}
CANON_MAP["motionsense"] = {"walking downstairs":"descending stairs","walking upstairs":"ascending stairs","walking":"walking","jogging":"jogging","sitting":"sitting","standing":"standing"}
CANON_MAP["uschad"] = {"walking forward":"walking","walking left":"walking","walking right":"walking","walking upstairs":"ascending stairs","walking downstairs":"descending stairs",
    "running forward":"running","jumping up":"jumping","sitting":"sitting","standing":"standing","sleeping":"sleeping","elevator up":"elevator","elevator down":"elevator"}
CANON_MAP["opportunity"] = {"standing":"standing","walking":"walking","sitting":"sitting","lying":"lying"}
for k in SYN_SPECS: CANON_MAP[k] = {a: a for a in SYN_SPECS[k]["acts"]}

GOLD_EXTRA = {   # fields the loader cannot know
 "hapt":        dict(n_participants=30, devices=["Samsung Galaxy S II smartphone"], protocol_type="experimental", setting="laboratory"),
 "pamap2":      dict(n_participants=9, devices=["Colibri wireless IMU", "BM-CS5SR heart-rate monitor"], protocol_type="experimental", setting="both"),
 "mhealth":     dict(n_participants=10, devices=["Shimmer2 wearable sensors"], protocol_type="experimental", setting="laboratory"),
 "wisdm19":     dict(n_participants=51, devices=["Google Nexus 5/5X or Samsung Galaxy S5 smartphone", "LG G Watch"], protocol_type="experimental", setting="laboratory"),
 "dsads":       dict(n_participants=8, devices=["Xsens MTx"], protocol_type="experimental", setting="both"),
 "realdisp":    dict(n_participants=17, devices=["Xsens MTx"], protocol_type="experimental", setting="laboratory"),
 "hhar":        dict(n_participants=9, devices=["LG Nexus 4", "Samsung Galaxy S3", "Samsung Galaxy S3 mini", "Samsung Galaxy S+", "LG G Watch", "Samsung Galaxy Gear"],
                     protocol_type="experimental", setting="laboratory", sampling_rate_hz=[50, 100, 150, 200]),
 "harth":       dict(n_participants=22, devices=["Axivity AX3"], protocol_type="observational", setting="free-living"),
 "motionsense": dict(n_participants=24, devices=["Apple iPhone 6s"], protocol_type="experimental", setting="laboratory"),
 "uschad":      dict(n_participants=14, devices=["MotionNode"], protocol_type="experimental", setting="laboratory"),
 "opportunity": dict(n_participants=4, devices=["Xsens MTx IMU", "InertiaCube3", "Sun SPOT", "Bluetooth accelerometers"], protocol_type="experimental", setting="laboratory"),
 "syn_a": dict(n_participants=6, devices=["generic IMU"], protocol_type="experimental", setting="laboratory"),
 "syn_b": dict(n_participants=5, devices=["generic IMU"], protocol_type="experimental", setting="laboratory"),
 "syn_c": dict(n_participants=4, devices=["generic IMU"], protocol_type="observational", setting="free-living"),
}

def gold_record(key):
    st = STORES[key]; ch = st["channels"]; extra = dict(GOLD_EXTRA[key])
    rec = dict(dataset=key, name=DATASET_REGISTRY[key]["name"],
               sampling_rate_hz=extra.pop("sampling_rate_hz", DATASET_REGISTRY[key]["rate"]),
               devices=extra["devices"], n_participants=extra["n_participants"],
               sensor_placements=sorted(set(c["placement"] for c in ch)),
               modalities=sorted(set(c["modality"] for c in ch)),
               accelerometer_unit=next((c["unit"] for c in ch if c["modality"] == "accelerometer"), None),
               gyroscope_unit=next((c["unit"] for c in ch if c["modality"] == "gyroscope"), None),
               activities=sorted(set(s.label for s in st["sessions"])),
               protocol_type=extra["protocol_type"], setting=extra["setting"],
               channels=ch, canonical_map={l: CANON_MAP[key].get(l, "other") for l in set(s.label for s in st["sessions"])})
    return rec

GOLD = {}
for k in ALL_DATASETS:
    GOLD[k] = gold_record(k); jdump(GOLD[k], WORK / "gold" / f"{k}.json")
print("Gold records written for", list(GOLD))

# %% [markdown]
# ## 4. Documentation bundles and LLM extraction (E1)

# %%
def html_to_text(html):
    try:
        from bs4 import BeautifulSoup
        soup = BeautifulSoup(html, "html.parser")
        for t in soup(["script", "style", "nav", "footer"]): t.decompose()
        return re.sub(r"\n\s*\n+", "\n\n", soup.get_text("\n"))
    except Exception: return re.sub(r"<[^>]+>", " ", html)

def pdf_to_text(path):
    try:
        from pypdf import PdfReader
        return "\n".join((p.extract_text() or "") for p in PdfReader(str(path)).pages)
    except Exception as e: return ""

def build_docs(key):
    out = WORK / "docs" / f"{key}.txt"
    if out.exists(): return out.read_text()
    if MODE == "SMOKE": out.write_text(SYN_DOCS[key]); return SYN_DOCS[key]
    parts, prov = [], []
    import requests
    page = DATASET_REGISTRY[key].get("page")
    if page:
        try:
            r = requests.get(page, timeout=60, headers={"User-Agent": "Mozilla/5.0"})
            txt = r.text if page.endswith(".md") else html_to_text(r.text)
            parts.append(f"=== LANDING PAGE: {page} ===\n{txt}"); prov.append(page)
        except Exception as e: print("  landing page failed:", e)
    root = RAW_DIR / key
    for f in sorted(root.rglob("*")):
        if f.is_file() and f.stat().st_size < 400_000 and (re.search(r"readme|description|info|about|documentation", f.name, re.I)
                                                         or f.suffix.lower() in (".pdf",) ):
            txt = pdf_to_text(f) if f.suffix.lower() == ".pdf" else f.read_text(errors="ignore")
            if len(txt.strip()) > 100:
                parts.append(f"=== FILE: {f.relative_to(root)} ===\n{txt}"); prov.append(str(f.relative_to(root)))
    text = "\n\n".join(parts) if parts else f"(no documentation found for {key})"
    out.write_text(text); jdump(prov, WORK / "docs" / f"{key}.provenance.json")
    return text

DOCS = {k: build_docs(k) for k in ALL_DATASETS}
# Raw downloads are no longer needed from here on: sessions/ and docs/ hold everything. Free the disk.
if MODE == "FULL" and not KEEP_RAW_ON_DRIVE and all((WORK / "docs" / f"{k}.txt").exists() and (WORK / "sessions" / f"{k}.pkl").exists() for k in ALL_DATASETS):
    shutil.rmtree(RAW_DIR, ignore_errors=True); print("raw downloads removed from the ephemeral disk (sessions and docs are cached on Drive)")
pd.DataFrame([dict(dataset=k, doc_chars=len(v), doc_words=len(v.split())) for k, v in DOCS.items()])

# %%
# ---- Text embeddings (sentence-transformers; deterministic hashed fallback keeps SMOKE mode offline) ----
class TextEncoder:
    """Sentence embeddings with plain `transformers` (mean pooling + L2 norm = what SentenceTransformer does for
    MiniLM/mpnet). Avoids the sentence-transformers / transformers version clash. Deterministic hashed fallback
    keeps SMOKE mode offline."""
    def __init__(self, name=TEXT_ENCODER):
        self.dim = 384; self.model = None; self.cache = {}
        if MODE == "FULL":
            try:
                from transformers import AutoTokenizer, AutoModel
                self.tok = AutoTokenizer.from_pretrained(name); self.model = AutoModel.from_pretrained(name).to(DEVICE).eval()
                self.dim = self.model.config.hidden_size
            except Exception as e: print("text encoder unavailable, using hashed fallback:", e)
    @torch.no_grad()
    def _encode(self, texts, bs=64):
        out = []
        for i in range(0, len(texts), bs):
            enc = self.tok(texts[i:i+bs], padding=True, truncation=True, max_length=128, return_tensors="pt").to(DEVICE)
            h = self.model(**enc).last_hidden_state; m = enc["attention_mask"].unsqueeze(-1).float()
            z = (h * m).sum(1) / m.sum(1).clamp(min=1e-9); out.append(F.normalize(z, dim=-1).float().cpu().numpy())
        return np.concatenate(out)
    def __call__(self, texts):
        texts = [str(t) for t in texts]
        if self.model is not None:
            todo = [t for t in dict.fromkeys(texts) if t not in self.cache]
            if todo:
                for t, z in zip(todo, self._encode(todo)): self.cache[t] = z
            return np.stack([self.cache[t] for t in texts]).astype(np.float32)
        out = np.zeros((len(texts), self.dim), np.float32)
        for i, t in enumerate(texts):
            for w in re.findall(r"[a-z0-9/^]+", t.lower()):
                h = int(hashlib.md5(w.encode()).hexdigest(), 16); out[i, h % self.dim] += 1.0 if (h >> 8) % 2 else -1.0
            n = np.linalg.norm(out[i]); out[i] = out[i] / n if n > 0 else out[i]
        return out
TEXT = TextEncoder()

def chunk_text(text, words=220, overlap=40):
    w = text.split(); chunks = []
    for i in range(0, max(1, len(w)), words - overlap):
        chunks.append(" ".join(w[i:i + words]))
        if i + words >= len(w): break
    return chunks

FIELD_GROUPS = {
 "acquisition": ["sampling_rate_hz", "n_participants", "devices", "modalities"],
 "placement_units": ["sensor_placements", "accelerometer_unit", "gyroscope_unit"],
 "activities": ["activities"],
 "protocol": ["protocol_type", "setting"],
}
GROUP_QUERIES = {
 "acquisition": "sampling rate Hz frequency number of subjects participants volunteers device sensor model accelerometer gyroscope magnetometer",
 "placement_units": "sensor worn on body location wrist chest ankle waist pocket placement units g m/s^2 rad/s deg/s acceleration gyroscope values",
 "activities": "activities performed list of activity classes labels walking sitting standing",
 "protocol": "data collection protocol scripted free-living laboratory experiment observational",
}

def retrieve(doc_text, group, k=RETRIEVAL_TOPK):
    chunks = chunk_text(doc_text)
    if len(chunks) <= k: return chunks
    q = TEXT([GROUP_QUERIES[group]]); e = TEXT(chunks)
    idx = np.argsort(-(e @ q[0]))[:k]
    return [chunks[i] for i in sorted(idx)]

def build_prompt(group, context):
    schema = {f: FIELD_HELP[f] for f in FIELD_GROUPS[group]}
    return (f"You extract metadata about a human activity recognition (HAR) data set from its documentation.\n"
            f"Return ONLY a JSON object with exactly these keys (use null when the documentation does not say):\n"
            f"{json.dumps(schema, indent=1)}\n\nDOCUMENTATION:\n\"\"\"\n{context}\n\"\"\"\n\nJSON:")

# ---- LLM backend ----
class LLM:
    def __init__(self, name):
        self.name = name
        from transformers import AutoTokenizer, AutoModelForCausalLM, BitsAndBytesConfig
        tok_kw = dict(token=HF_TOKEN or None)
        self.tok = AutoTokenizer.from_pretrained(name, **tok_kw)
        if self.tok.pad_token_id is None: self.tok.pad_token = self.tok.eos_token
        bnb = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_compute_dtype=torch.bfloat16, bnb_4bit_quant_type="nf4", bnb_4bit_use_double_quant=True)
        import gc; gc.collect(); torch.cuda.empty_cache()
        self.model = AutoModelForCausalLM.from_pretrained(name, quantization_config=bnb, device_map="auto",
                                                          max_memory={0: "21GiB", "cpu": "24GiB"} if DEVICE == "cuda" else None, **tok_kw)
        self.model.eval()
    @torch.no_grad()
    def generate(self, prompt, max_new_tokens=400):
        # tokenize=False → plain string → ordinary tokenisation: stable across transformers 4.x and 5.x
        text = self.tok.apply_chat_template([{"role": "user", "content": prompt}], add_generation_prompt=True, tokenize=False)
        enc = self.tok(text, return_tensors="pt", add_special_tokens=False).to(self.model.device)
        out = self.model.generate(**enc, max_new_tokens=max_new_tokens, do_sample=False, pad_token_id=self.tok.pad_token_id)
        return self.tok.decode(out[0, enc["input_ids"].shape[1]:], skip_special_tokens=True)
    def close(self):
        import gc; del self.model; gc.collect(); torch.cuda.empty_cache()

def parse_json(text):
    m = re.search(r"\{.*\}", text, re.S)
    raw = m.group(0) if m else text
    try: return json.loads(raw)
    except Exception:
        try:
            from json_repair import repair_json; return json.loads(repair_json(raw))
        except Exception: return {}

def normalise_record(rec):
    out = {}
    for f in RECORD_FIELDS:
        v = rec.get(f)
        if f == "sampling_rate_hz":
            if isinstance(v, str):
                nums = re.findall(r"\d+(?:\.\d+)?", v); v = float(nums[0]) if nums else None
            elif isinstance(v, list): v = [float(x) for x in v if isinstance(x, (int, float))] or None
        if f == "n_participants":
            if isinstance(v, str):
                nums = re.findall(r"\d+", v); v = int(nums[0]) if nums else None
            elif isinstance(v, float): v = int(v)
        if f in ("devices", "sensor_placements", "modalities", "activities"):
            if isinstance(v, str): v = [x.strip() for x in re.split(r"[,;\n]", v) if x.strip()]
            v = [str(x).strip().lower() for x in (v or [])]
        if f in ("accelerometer_unit", "gyroscope_unit", "protocol_type", "setting") and isinstance(v, str):
            v = v.strip().lower().replace("m/s2", "m/s^2").replace("m/s²", "m/s^2").replace("meters per second squared", "m/s^2")
            v = {"degrees per second": "deg/s", "°/s": "deg/s", "radians per second": "rad/s", "mg": "milli-g"}.get(v, v)
        out[f] = v
    return out

def mock_extract(gold, variant, seed=0):
    """SMOKE-mode stand-in for an LLM: copies gold and injects realistic errors (worse for 'zeroshot')."""
    rng = np.random.default_rng(seed); p = 0.35 if variant == "zeroshot" else 0.15; rec = {}
    for f in RECORD_FIELDS:
        v = gold[f]
        if rng.random() < p:
            if f == "sampling_rate_hz": v = (v or 50) * rng.choice([0.5, 2.0])
            elif f == "n_participants": v = (v or 5) + int(rng.integers(1, 4))
            elif f in ("devices", "sensor_placements", "modalities", "activities"): v = list(v)[:-1] if len(v) > 1 else v
            elif f == "accelerometer_unit": v = "g" if v == "m/s^2" else "m/s^2"
            elif f == "gyroscope_unit": v = "deg/s" if v == "rad/s" else "rad/s"
            else: v = None
        rec[f] = v
    return normalise_record(rec)

def context_for(k, group, variant):
    words = DOCS[k].split()
    if variant == "retrieval": return "\n...\n".join(retrieve(DOCS[k], group))
    if variant == "zeroshot": return " ".join(words[:5000])
    if variant == "zeroshot1320": return " ".join(words[:MATCHED_CONTEXT_WORDS])         # X6: same budget as retrieval, no selection
    if variant == "rerank": return "\n...\n".join(retrieve_rerank(DOCS[k], group))      # X6: cross-encoder reranking
    raise ValueError(variant)

def extract_all(models, variants):
    """(model, variant) -> {dataset: record}. Cached records are always used; only missing ones are extracted."""
    results = {}
    if MODE == "SMOKE":
        for mi, model in enumerate(["mock-llm-A", "mock-llm-B"]):
            for variant in variants:
                results[(model, variant)] = {k: mock_extract(GOLD[k], variant, seed=mi * 10 + zlib.crc32(k.encode()) % 7 + 100 * (len(variant) % 5)) for k in ALL_DATASETS}
        return results
    for model in models:
        gated = any(s in model for s in ("meta-llama", "mistralai", "google/gemma")); tag = model.replace("/", "__")
        todo = [(v, k) for v in variants for k in ALL_DATASETS if not (WORK / "extracted" / f"{tag}__{v}__{k}.json").exists()]
        if todo and gated and not HF_TOKEN:
            print(f"no HF_TOKEN: {len(todo)} records of the gated model {model} cannot be extracted (cached records are still used)"); todo = []
        if todo:
            print(f"loading {model} ...")
            try: llm = LLM(model)
            except Exception as e: print("  failed to load:", e); llm = None
            if llm is not None:
                for variant, k in tqdm(todo, desc=tag):
                    rec, raw_outputs = {}, {}; t0 = time.time()
                    for group in FIELD_GROUPS:
                        out = llm.generate(build_prompt(group, context_for(k, group, variant))); raw_outputs[group] = out
                        rec.update(parse_json(out))
                    rec = normalise_record(rec); rec["_raw"] = raw_outputs
                    jdump(rec, WORK / "extracted" / f"{tag}__{variant}__{k}.json")
                    log_manifest(stage="extraction", model=model, variant=variant, dataset=k, seconds=time.time() - t0)
                llm.close()
        for variant in variants:
            got = {k: jload(WORK / "extracted" / f"{tag}__{variant}__{k}.json") for k in ALL_DATASETS if (WORK / "extracted" / f"{tag}__{variant}__{k}.json").exists()}
            if got: results[(model, variant)] = got
    return results

EXTRACTED = extract_all(LLM_MODELS, EXTRACTION_VARIANTS)
print("extraction runs:", [f"{m} / {v}: {len(r)} data sets" for (m, v), r in EXTRACTED.items()])

# %% [markdown]
# ### 4.1 Scoring extraction against gold (field-level)

# %%
PLACE_SYNONYMS = {"hand": "wrist", "arm": "wrist", "forearm": "lower arm", "lower back": "back", "hip": "waist", "belt": "waist",
                  "pocket": "trouser pocket", "trousers": "trouser", "leg": "thigh", "shin": "calf", "torso": "chest"}
def norm_tokens(s):
    s = re.sub(r"\(.*?\)", " ", str(s).lower()); s = re.sub(r"[^a-z0-9/^ ]", " ", s)
    toks = [PLACE_SYNONYMS.get(t, t) for t in s.split() if t not in ("the", "a", "an", "on", "of", "and", "sensor", "sensors", "mounted", "worn")]
    return " ".join(toks)
def fuzzy_set_f1(pred, gold, thr=0.75):
    import difflib
    pred = [norm_tokens(p) for p in (pred or []) if str(p).strip()]; gold = [norm_tokens(g) for g in (gold or [])]
    if not pred and not gold: return 1.0
    if not pred or not gold: return 0.0
    def match(a, b): return a == b or a in b or b in a or difflib.SequenceMatcher(None, a, b).ratio() >= thr
    tp_p = sum(any(match(p, g) for g in gold) for p in pred); tp_g = sum(any(match(g, p) for p in pred) for g in gold)
    prec, rec = tp_p / len(pred), tp_g / len(gold)
    return 0.0 if prec + rec == 0 else 2 * prec * rec / (prec + rec)
def score_field(f, pred, gold):
    if f == "sampling_rate_hz":
        gs = gold if isinstance(gold, list) else [gold]; ps = pred if isinstance(pred, list) else [pred]
        ps = [p for p in ps if isinstance(p, (int, float))]
        if not ps: return 0.0
        return float(np.mean([any(abs(p - g) / max(g, 1e-6) <= 0.10 for g in gs) for p in ps]))
    if f == "n_participants": return float(pred == gold) if pred is not None else 0.0
    if f in ("devices", "sensor_placements", "modalities", "activities"): return fuzzy_set_f1(pred, gold)
    return float(pred == gold) if pred is not None else 0.0

def score_run(records):
    rows = []
    for k, rec in records.items():
        for f in RECORD_FIELDS:
            rows.append(dict(dataset=k, field=f, score=score_field(f, rec.get(f), GOLD[k][f])))
    return pd.DataFrame(rows)

E1 = []
for (model, variant), recs in EXTRACTED.items():
    df = score_run(recs); df["model"] = model.split("/")[-1]; df["variant"] = variant; E1.append(df)
E1 = pd.concat(E1, ignore_index=True)
T2 = E1.pivot_table(index=["model", "variant"], columns="field", values="score", aggfunc="mean")[RECORD_FIELDS]
T2["composite"] = T2.mean(axis=1); T2 = T2.reset_index()
save_table(T2, "T2_extraction_field_scores", "E1: field-level extraction accuracy (mean over data sets) by model and prompting variant.")
T2.round(3)

# %% [markdown]
# ## 5. Data-grounded verification probes and the documentation–data audit (E2)
#
# Each probe reads the raw files and returns a *data value*; a field is **confirmed** if the record agrees,
# **contradicted** if it does not, **unverifiable** if the data cannot speak to it. Confident contradictions are
# auto-corrected to produce the *verified* record (condition M3).

# %%
def probe_rate(store):
    rates = [s.rate_hz for s in store["sessions"] if s.rate_hz]
    return (float(np.median(rates)), sorted(set(round(r / 10) * 10 for r in rates))) if rates else (None, None)

def probe_acc_unit(store):
    ch = store["channels"]; groups = {}
    for i, c in enumerate(ch):
        if c["modality"] == "accelerometer": groups.setdefault(c["placement"], []).append(i)
    mags = []
    for s in store["sessions"][: 400]:
        for pl, idx in groups.items():
            if len(idx) != 3: continue
            v = s.data[:, idx]; n = min(len(v), 2000); v = v[:n]
            norm = np.linalg.norm(v, axis=1)
            w = max(10, n // 20); stds = pd.Series(norm).rolling(w).std().values; means = pd.Series(norm).rolling(w).mean().values
            ok = ~np.isnan(stds)
            if ok.sum() > 0: mags.append(float(means[ok][np.argmin(stds[ok])]))
    if not mags: return None, None
    m = float(np.median(mags))
    unit = "g" if 0.6 < m < 1.5 else "m/s^2" if 6 < m < 14 else "milli-g" if 600 < m < 1500 else None
    return unit, m

def probe_gyro_unit(store):
    idx = [i for i, c in enumerate(store["channels"]) if c["modality"] == "gyroscope"]
    if not idx: return None, None
    q = [np.percentile(np.abs(s.data[:, idx]), 99) for s in store["sessions"][:400]]
    p99 = float(np.median(q)); return ("deg/s" if p99 > 20 else "rad/s"), p99

def probe_placements(store): return sorted(set(c["placement"] for c in store["channels"]))
def probe_modalities(store): return sorted(set(c["modality"] for c in store["channels"]))
def probe_labels(store): return sorted(set(s.label for s in store["sessions"]))
def probe_participants(store): return len(set(s.subject for s in store["sessions"]))

def verify_record(key, rec):
    """Returns (verified_record, audit_rows)."""
    st = STORES[key]; ver = dict(rec); rows = []
    def row(field, status, doc, data, conf, corrected=False):
        rows.append(dict(dataset=key, field=field, status=status, documented=doc, data=data, confidence=conf, corrected=corrected))
    # sampling rate
    r_med, r_set = probe_rate(st); doc = rec.get("sampling_rate_hz")
    if r_med is None: row("sampling_rate_hz", "unverifiable", doc, None, "none")
    else:
        docs = doc if isinstance(doc, list) else [doc]; docs = [d for d in docs if isinstance(d, (int, float))]
        ok = bool(docs) and all(any(abs(d - r) / r <= 0.10 for r in (r_set or [r_med])) for d in docs)
        if ok: row("sampling_rate_hz", "confirmed", doc, r_med, "high")
        else:
            ver["sampling_rate_hz"] = r_set if (r_set and len(r_set) > 1) else r_med; row("sampling_rate_hz", "contradicted", doc, r_med, "high", True)
    # accelerometer unit
    u, m = probe_acc_unit(st); doc = rec.get("accelerometer_unit")
    if u is None: row("accelerometer_unit", "unverifiable", doc, m, "none")
    elif doc == u: row("accelerometer_unit", "confirmed", doc, f"{u} (|a|≈{m:.2f})", "high")
    else: ver["accelerometer_unit"] = u; row("accelerometer_unit", "contradicted", doc, f"{u} (|a|≈{m:.2f})", "high", True)
    # gyroscope unit (weak probe: amplitude heuristic)
    u, p = probe_gyro_unit(st); doc = rec.get("gyroscope_unit")
    if u is None: row("gyroscope_unit", "unverifiable", doc, None, "none")
    elif doc == u: row("gyroscope_unit", "confirmed", doc, f"{u} (p99≈{p:.1f})", "medium")
    else: ver["gyroscope_unit"] = u; row("gyroscope_unit", "contradicted", doc, f"{u} (p99≈{p:.1f})", "medium", True)
    # participants
    n = probe_participants(st); doc = rec.get("n_participants")
    if doc == n: row("n_participants", "confirmed", doc, n, "high")
    else: ver["n_participants"] = n; row("n_participants", "contradicted", doc, n, "high", True)
    # placements / modalities (channel layout)
    for f, probe in (("sensor_placements", probe_placements), ("modalities", probe_modalities)):
        data = probe(st); f1 = fuzzy_set_f1(rec.get(f), data)
        if f1 >= 0.8: row(f, "confirmed", rec.get(f), data, "medium")
        else: ver[f] = data; row(f, "contradicted", rec.get(f), data, "medium", True)
    # label set
    data = probe_labels(st); f1 = fuzzy_set_f1(rec.get("activities"), data)
    if f1 >= 0.9: row("activities", "confirmed", len(rec.get("activities") or []), len(data), "high")
    else: ver["activities"] = data; row("activities", "contradicted", len(rec.get("activities") or []), len(data), "high", True)
    for f in ("devices", "protocol_type", "setting"): row(f, "unverifiable", rec.get(f), None, "none")
    return ver, rows

AUDIT_GOLD = []; VERIFIED_GOLD = {}
for k in ALL_DATASETS:
    VERIFIED_GOLD[k], rows = verify_record(k, GOLD[k]); AUDIT_GOLD += rows
AUDIT_GOLD = pd.DataFrame(AUDIT_GOLD)
AUDIT_GOLD.to_csv(WORK / "audit" / "audit_gold.csv", index=False)

AUDIT_EXTRACTED = []; VERIFIED_EXTRACTED = {}
for (model, variant), recs in EXTRACTED.items():
    VERIFIED_EXTRACTED[(model, variant)] = {}
    for k, rec in recs.items():
        v, rows = verify_record(k, rec); VERIFIED_EXTRACTED[(model, variant)][k] = v
        for r in rows: r.update(model=model.split("/")[-1], variant=variant)
        AUDIT_EXTRACTED += rows
AUDIT_EXTRACTED = pd.DataFrame(AUDIT_EXTRACTED); AUDIT_EXTRACTED.to_csv(WORK / "audit" / "audit_extracted.csv", index=False)

verifiable = AUDIT_GOLD[AUDIT_GOLD.status != "unverifiable"]
T3 = (AUDIT_GOLD.groupby("field").status.value_counts().unstack(fill_value=0).reindex(RECORD_FIELDS).fillna(0).astype(int).reset_index())
save_table(T3, "T3_audit_gold_by_field", "E2: documentation–data audit of the gold (author-written) records, by field.")
n_contra_ds = AUDIT_GOLD[AUDIT_GOLD.status == "contradicted"].dataset.nunique()
print(f"Gold records: {n_contra_ds}/{len(ALL_DATASETS)} data sets have at least one documentation–data contradiction; "
      f"{(verifiable.status=='contradicted').mean():.1%} of verifiable fields contradicted.")

# How much does verification repair extraction errors?  (score before vs after, verifiable fields only)
def score_records(recs):
    return score_run(recs).assign(model="x")
E2_REPAIR = []
for key_mv, recs in EXTRACTED.items():
    before = score_run(recs); after = score_run(VERIFIED_EXTRACTED[key_mv])
    vf = ["sampling_rate_hz", "accelerometer_unit", "gyroscope_unit", "n_participants", "sensor_placements", "modalities", "activities"]
    E2_REPAIR.append(dict(model=key_mv[0].split("/")[-1], variant=key_mv[1],
                          before=before[before.field.isin(vf)].score.mean(), after=after[after.field.isin(vf)].score.mean()))
E2_REPAIR = pd.DataFrame(E2_REPAIR); E2_REPAIR["gain"] = E2_REPAIR.after - E2_REPAIR.before
save_table(E2_REPAIR, "T4_verification_repair", "E2: accuracy of extracted records on verifiable fields before and after data-grounded verification.")
E2_REPAIR.round(3)

# %% [markdown]
# ### 5.1 X6: matched context budget, reranked retrieval, deterministic parser, evidence recall
#
# *Reviewer 1, comments 6 and 7.* The submitted comparison gave the zero-shot variant 5,000 words and the
# retrieval variant six 220-word chunks. Here every model is also run with
#
# - `zeroshot1320`: the first 1,320 words, the same budget as retrieval, with no selection;
# - `rerank`: the 20 best chunks of the bi-encoder, reordered by a cross-encoder, top six kept.
#
# A **deterministic regular-expression parser** (no language model) gives a floor. Its rules were written before
# any documentation bundle was read against them. **Evidence recall** asks, for each physical field, whether the
# gold value is stated at all in each context. It shows where unit and rate statements sit in long documents.

# %%
GROUP_QUESTIONS = {   # natural-language queries for the cross-encoder (fixed in advance)
 "acquisition": "What is the sampling rate in Hz, how many participants took part, and which devices and sensors recorded the data?",
 "placement_units": "Where on the body were the sensors worn, and in which units are the accelerometer and gyroscope values given?",
 "activities": "Which activities or activity classes were performed and labelled?",
 "protocol": "Was the data collected with a scripted laboratory protocol or in free-living conditions?",
}
class Reranker:
    def __init__(self, name=RERANK_MODEL):
        self.model = None
        if MODE == "FULL":
            try:
                from transformers import AutoTokenizer, AutoModelForSequenceClassification
                self.tok = AutoTokenizer.from_pretrained(name)
                self.model = AutoModelForSequenceClassification.from_pretrained(name).to(DEVICE).eval()
            except Exception as e: print("reranker unavailable; the 'rerank' variant falls back to bi-encoder order:", e)
    @torch.no_grad()
    def score(self, query, chunks, bs=16):
        if self.model is None: return None
        out = []
        for i in range(0, len(chunks), bs):
            part = chunks[i:i + bs]
            enc = self.tok([query] * len(part), part, padding=True, truncation=True, max_length=512, return_tensors="pt").to(DEVICE)
            out.append(self.model(**enc).logits.reshape(-1).float().cpu().numpy())
        return np.concatenate(out)
_RERANKER = None
RERANK_ACTIVE = None
def retrieve_rerank(doc_text, group, k=RETRIEVAL_TOPK, pool=RERANK_POOL):
    global _RERANKER, RERANK_ACTIVE
    chunks = chunk_text(doc_text)
    if len(chunks) <= k: return chunks
    if _RERANKER is None: _RERANKER = Reranker(); RERANK_ACTIVE = _RERANKER.model is not None
    q = TEXT([GROUP_QUERIES[group]]); e = TEXT(chunks); cand = np.argsort(-(e @ q[0]))[:pool]
    sc = _RERANKER.score(GROUP_QUESTIONS[group], [chunks[i] for i in cand])
    top = cand[:k] if sc is None else cand[np.argsort(-sc)[:k]]
    return [chunks[i] for i in sorted(top)]

X6_VARIANTS = ["zeroshot1320", "rerank"]
if RUN_X6_EXTRACTION:
    EXTRACTED.update(extract_all(X6_MODELS, X6_VARIANTS))
    print("extraction runs now:", len(EXTRACTED), "| reranker active:", RERANK_ACTIVE)

# ---------------- deterministic parser (rules fixed in advance; no language model) ----------------
RX = re.I
ACC_PAT = {"m/s^2": r"m\s*/\s*s\s*(?:\^\s*2|2|²)|m\s*s\s*\^?\s*-\s*2|m\.s-2|met(?:er|re)s? per second squared|m/sec\s*\^?\s*2",
           "g": r"(?:\bin|\bof|\bunits?:?)\s+'?g'?(?![\w/'])|\[\s*g\s*\]|\(\s*g\s*\)|\bg-force|\bgravit(?:y|ational) units?|\bstandard gravity",
           "milli-g": r"\bmg\b|\bmilli-?g\b"}
GYR_PAT = {"rad/s": r"rad\s*/\s*s(?:ec)?|rad\s*s\s*\^?\s*-\s*1|radians? per second",
           "deg/s": r"deg(?:rees?)?\s*/\s*s(?:ec)?|°\s*/\s*s|degrees? per second|\bdps\b"}
RATE_RX = r"(\d+(?:\.\d+)?)\s*-?\s*(?:hz|hertz)\b"
PART_RX = r"(\d+)\s+(?:healthy |different |young |adult |male |female |human |test )*(?:subjects|participants|volunteers|users|persons|people|individuals)\b"
PLACE_VOCAB = ["wrist", "chest", "ankle", "waist", "hip", "thigh", "pocket", "upper arm", "lower arm", "forearm", "back", "calf", "shin",
               "head", "foot", "hand", "torso", "belt", "trunk", "leg", "arm"]
MOD_PAT = {"accelerometer": r"acceleromet|acceleration", "gyroscope": r"gyroscop|angular (?:velocity|rate)", "magnetometer": r"magnetomet|magnetic field",
           "heart rate": r"heart[- ]rate", "ecg": r"\becg\b|electrocardiogra", "temperature": r"temperature"}
def _mode_first(vals):
    if not vals: return None
    c = pd.Series(vals).value_counts(); top = c[c == c.max()].index.tolist()
    return next(v for v in vals if v in top)
def regex_parse(doc):
    """A fixed-rule parser over the whole documentation bundle. Returns a harmonisation record."""
    rates = [float(x) for x in re.findall(RATE_RX, doc, RX)]; parts = [int(x) for x in re.findall(PART_RX, doc, RX)]
    def unit(pats):
        n = {u: len(re.findall(p, doc, RX)) for u, p in pats.items()}; best = max(n, key=n.get)
        return best if n[best] > 0 else None
    low = doc.lower()
    exp = bool(re.search(r"scripted|protocol|instructed|were asked to|laborator", low)); obs = bool(re.search(r"free-living|free living|daily life|naturalistic|unscripted|in the wild", low))
    lab = bool(re.search(r"laborator|controlled environment|controlled setting", low)); free = bool(re.search(r"free-living|free living|at home|daily li(?:fe|ving)|in the wild|naturalistic|outdoor", low))
    return normalise_record(dict(
        sampling_rate_hz=_mode_first(rates), n_participants=_mode_first(parts), devices=[],
        sensor_placements=[p for p in PLACE_VOCAB if re.search(r"\b" + p + r"\b", low)],
        modalities=[m for m, p in MOD_PAT.items() if re.search(p, low)],
        accelerometer_unit=unit(ACC_PAT), gyroscope_unit=unit(GYR_PAT), activities=[],
        protocol_type="experimental" if exp else "observational" if obs else None,
        setting="both" if (lab and free) else "laboratory" if lab else "free-living" if free else None))
PARSER = ("regex-parser", "fulldoc")
EXTRACTED[PARSER] = {k: regex_parse(DOCS[k]) for k in ALL_DATASETS}

# ---------------- evidence recall: is the gold value stated in each context? ----------------
def evidence_in(field, gold, text):
    if gold is None: return None
    if field == "sampling_rate_hz":
        gs = gold if isinstance(gold, list) else [gold]
        return any(abs(float(x) - g) / g <= 0.10 for x in re.findall(RATE_RX, text, RX) for g in gs)
    if field == "n_participants": return any(int(x) == gold for x in re.findall(PART_RX, text, RX))
    pats = ACC_PAT if field == "accelerometer_unit" else GYR_PAT
    return bool(re.search(pats[gold], text, RX)) if gold in pats else None
EV_FIELDS = {"sampling_rate_hz": "acquisition", "n_participants": "acquisition", "accelerometer_unit": "placement_units", "gyroscope_unit": "placement_units"}
rows = []
for k in ALL_DATASETS:
    words = DOCS[k].split()
    for f, grp in EV_FIELDS.items():
        g = GOLD[k][f]
        if g is None: continue
        ctx = {"full_doc": DOCS[k], "first_5000_words": " ".join(words[:5000]), "first_1320_words": " ".join(words[:MATCHED_CONTEXT_WORDS]),
               "retrieved_top6": "\n".join(retrieve(DOCS[k], grp)), "reranked_top6": "\n".join(retrieve_rerank(DOCS[k], grp))}
        rows.append(dict(dataset=k, field=f, doc_words=len(words), **{c: evidence_in(f, g, t) for c, t in ctx.items()}))
EVIDENCE = pd.DataFrame(rows)
EVIDENCE.to_csv(WORK / "tables" / "X6_evidence_recall_rows.csv", index=False)
print("X6 evidence recall (share of datasets whose gold value is stated in the context; 'reranked' equals 'retrieved' when the reranker is not active):")
print((EVIDENCE.groupby("field")[["full_doc", "first_5000_words", "first_1320_words", "retrieved_top6", "reranked_top6"]].mean() * 100).round(1))

# ---------------- E1 table over all runs (submitted variants + X6 variants + parser) ----------------
E1X = []
for (model, variant), recs in EXTRACTED.items():
    df = score_run(recs); df["model"] = model.split("/")[-1]; df["variant"] = variant; E1X.append(df)
E1X = pd.concat(E1X, ignore_index=True)
E1X.to_csv(WORK / "tables" / "X6_extraction_scores_rows.csv", index=False)
T2X = E1X.pivot_table(index=["model", "variant"], columns="field", values="score", aggfunc="mean")[RECORD_FIELDS]
T2X["composite"] = T2X.mean(axis=1)
T2X["composite_excl_doc_only"] = T2X[[f for f in RECORD_FIELDS if f not in ("devices", "protocol_type", "setting")]].mean(axis=1)
T2X = T2X.reset_index(); save_table(T2X, "X6_extraction_all_variants", "E1 with matched context budgets, reranking and a deterministic parser.")
T2X.round(3)

# %% [markdown]
# ## 6. Harmonisation driven by a record: units → resampling → windows → channel descriptions
#
# Nothing here is data set specific. Whatever the record says is what the model gets — which is exactly how a wrong
# record hurts.

# %%
ACC_FACTOR = {"g": 1.0, "m/s^2": 1 / 9.81, "milli-g": 1e-3, None: 1 / 9.81}        # → g
GYR_FACTOR = {"rad/s": 1.0, "deg/s": np.pi / 180, None: 1.0}                      # → rad/s
DEFAULT_RATE = 50.0

def resample_to(x, src_hz, dst_hz):
    if src_hz is None or abs(src_hz - dst_hz) < 1e-6: return x
    n_out = int(round(len(x) * dst_hz / src_hz))
    if n_out < 2: return None
    t_src = np.arange(len(x)) / src_hz; t_dst = np.arange(n_out) / dst_hz
    return np.stack([np.interp(t_dst, t_src, x[:, c]) for c in range(x.shape[1])], 1).astype(np.float32)

def harmonise_windows(key, acc_unit, gyr_unit, rate, cap=MAX_WINDOWS_PER_DATASET, seed=0, use_session_rate=False):
    """Returns X [N, C, T], labels list, subjects list. `rate` may be a number, a list (→ use per-session measured rate), or None."""
    st = STORES[key]; ch = st["channels"]; T = int(WINDOW_SEC * TARGET_HZ); S = int(STRIDE_SEC * TARGET_HZ)
    scale = np.array([ACC_FACTOR.get(acc_unit, 1/9.81) if c["modality"] == "accelerometer" else GYR_FACTOR.get(gyr_unit, 1.0) / 5.0
                      if c["modality"] == "gyroscope" else 1.0 for c in ch], np.float32)
    Xs, ys, subs = [], [], []
    for s in st["sessions"]:
        if isinstance(rate, list) or use_session_rate: src = s.rate_hz or (float(np.median(rate)) if isinstance(rate, list) else (float(rate) if rate else DEFAULT_RATE))  # v6 fix: fall back to the record's rate, not 50 Hz
        else: src = float(rate) if rate else DEFAULT_RATE
        x = resample_to(s.data * scale, src, TARGET_HZ)
        if x is None or len(x) < T: continue
        for i in range(0, len(x) - T + 1, S):
            Xs.append(x[i:i+T].T); ys.append(s.label); subs.append(s.subject)
    X = np.stack(Xs).astype(np.float32); ys = np.array(ys); subs = np.array(subs)
    X = np.nan_to_num(np.clip(X, -20, 20))
    if len(X) > cap:
        rng = np.random.default_rng(seed); keep = []
        for lab in np.unique(ys):
            idx = np.where(ys == lab)[0]; k = max(20, int(cap * len(idx) / len(ys))); keep += list(rng.choice(idx, min(k, len(idx)), replace=False))
        keep = np.array(sorted(keep)); X, ys, subs = X[keep], ys[keep], subs[keep]
    return X, ys, subs

def channel_descriptions(key, condition, rec=None, defect=None):
    """Per-channel natural-language descriptions under a metadata condition (+ optional defect spec)."""
    ch = [dict(c) for c in STORES[key]["channels"]]
    if condition == "M0_none": return ["IMU channel"] * len(ch)
    if condition == "M1_generic": return [f"{c['modality']} {c['axis']}-axis" for c in ch]
    if condition in ("M2_extracted", "M3_verified"):
        places = rec.get("sensor_placements") or []; acc_u = rec.get("accelerometer_unit") or "unknown unit"; gyr_u = rec.get("gyroscope_unit") or "unknown unit"
        import difflib
        def best(p):
            cands = [(difflib.SequenceMatcher(None, norm_tokens(p), norm_tokens(q)).ratio(), q) for q in places]
            return max(cands)[1] if cands and max(cands)[0] >= 0.5 else "unknown body location"
        return [f"{c['modality']} {c['axis']}-axis, {best(c['placement'])}, {acc_u if c['modality']=='accelerometer' else gyr_u}" for c in ch]
    # M4 gold (optionally with a defect)
    if defect:
        kind, sev, rng = defect["kind"], defect["severity"], defect["rng"]
        n = len(ch); idx = rng.choice(n, int(round(sev * n)), replace=False)
        if kind == "placement":
            pool = [p for p in ["wrist", "chest", "ankle", "waist", "thigh", "upper arm", "back", "head", "front trouser pocket"]]
            for i in idx: ch[i]["placement"] = rng.choice([p for p in pool if p not in ch[i]["placement"]])
        if kind == "axis":
            for i in idx: ch[i]["axis"] = rng.choice([a for a in "xyz" if a != ch[i]["axis"]])
    return [f"{c['modality']} {c['axis']}-axis, {c['placement']}, {c['unit']}" for c in ch]

def record_for(key, condition, rec_source=None):
    if condition == "M4_gold": return GOLD[key]
    if condition == "M3_verified": return rec_source[key] if rec_source and key in rec_source else VERIFIED_GOLD[key]
    if condition == "M2_extracted": return rec_source[key] if rec_source and key in rec_source else GOLD[key]
    return dict(GOLD[key], accelerometer_unit=None, gyroscope_unit=None, sampling_rate_hz=None)   # M0/M1: model knows nothing

# %% [markdown]
# ## 7. The metadata-conditioned encoder (compact, HALO-style channel conditioning)

# %%
class ChannelTokenEncoder(nn.Module):
    def __init__(self, text_dim, d=128, n_tokens=10, layers=3, heads=4):
        super().__init__()
        self.stem = nn.Sequential(nn.Conv1d(1, 64, 7, stride=2, padding=3), nn.GELU(), nn.Conv1d(64, d, 5, stride=2, padding=2), nn.GELU())
        self.pool = nn.AdaptiveAvgPool1d(n_tokens); self.n_tokens = n_tokens
        self.pos = nn.Parameter(torch.randn(n_tokens, d) * 0.02); self.chan_proj = nn.Linear(text_dim, d)
        enc = nn.TransformerEncoderLayer(d, heads, dim_feedforward=2 * d, dropout=0.1, batch_first=True, norm_first=True)
        self.tr = nn.TransformerEncoder(enc, layers); self.out = nn.Linear(d, text_dim)
        self.logit_scale = nn.Parameter(torch.tensor(math.log(1 / 0.07)))
    def forward(self, x, cemb, cmask):
        B, C, T = x.shape
        h = self.stem(x.reshape(B * C, 1, T)); h = self.pool(h).transpose(1, 2)            # [B*C, n_tok, d]
        h = h.reshape(B, C, self.n_tokens, -1) + self.pos[None, None] + self.chan_proj(cemb)[:, :, None, :]
        h = h.reshape(B, C * self.n_tokens, -1); kpm = ~cmask.repeat_interleave(self.n_tokens, dim=1)
        h = self.tr(h, src_key_padding_mask=kpm)
        m = (~kpm).float()[..., None]; z = (h * m).sum(1) / m.sum(1).clamp(min=1)
        return F.normalize(self.out(z), dim=-1)

@dataclass
class DSBundle:
    key: str; X: np.ndarray; y: np.ndarray; subjects: np.ndarray; cemb: np.ndarray; canon: np.ndarray

def build_bundle(key, condition, rec_source=None, defect=None, seed=0):
    rec = record_for(key, condition, rec_source)
    acc_u, gyr_u, rate = rec.get("accelerometer_unit"), rec.get("gyroscope_unit"), rec.get("sampling_rate_hz")
    if defect and defect["kind"] == "unit" and defect["hit"]: acc_u = "g" if acc_u == "m/s^2" else "m/s^2"
    if defect and defect["kind"] == "rate" and defect["hit"] and isinstance(rate, (int, float)): rate = rate * 2 if rate < 60 else rate / 2
    X, y, subs = harmonise_windows(key, acc_u, gyr_u, rate, seed=seed, use_session_rate=(condition == "M3_verified"))
    desc = channel_descriptions(key, condition, rec, defect if defect and defect["kind"] in ("placement", "axis") else None)
    cemb = TEXT(desc)
    canon = np.array([GOLD[key]["canonical_map"].get(l, "other") for l in y])
    return DSBundle(key, X, y, subs, cemb, canon)

def collate(bundles_batch):
    """bundles_batch: list of (X[C,T], cemb[C,D], target_idx) with possibly different C."""
    Cmax = max(b[0].shape[0] for b in bundles_batch); T = bundles_batch[0][0].shape[1]; D = bundles_batch[0][1].shape[1]
    X = np.zeros((len(bundles_batch), Cmax, T), np.float32); E = np.zeros((len(bundles_batch), Cmax, D), np.float32)
    M = np.zeros((len(bundles_batch), Cmax), bool); Y = np.zeros(len(bundles_batch), np.int64)
    for i, (x, e, yi) in enumerate(bundles_batch):
        c = x.shape[0]; X[i, :c] = x; E[i, :c] = e; M[i, :c] = True; Y[i] = yi
    return torch.from_numpy(X), torch.from_numpy(E), torch.from_numpy(M), torch.from_numpy(Y)

@torch.no_grad()
def embed(model, bundle, bs=512):
    model.eval(); out = []
    for i in range(0, len(bundle.X), bs):
        X = torch.from_numpy(bundle.X[i:i+bs]).to(DEVICE); C = X.shape[1]
        E = torch.from_numpy(bundle.cemb)[None].repeat(len(X), 1, 1).to(DEVICE); M = torch.ones(len(X), C, dtype=torch.bool, device=DEVICE)
        out.append(model(X, E, M).cpu().numpy())
    return np.concatenate(out)

def bootstrap_ci(y_true, y_pred, n=1000, seed=0):
    rng = np.random.default_rng(seed); accs, f1s = [], []
    y_true = np.asarray(y_true); y_pred = np.asarray(y_pred); N = len(y_true)
    for _ in range(n):
        idx = rng.integers(0, N, N); accs.append(accuracy_score(y_true[idx], y_pred[idx])); f1s.append(f1_score(y_true[idx], y_pred[idx], average="macro"))
    return (np.percentile(accs, 2.5), np.percentile(accs, 97.5)), (np.percentile(f1s, 2.5), np.percentile(f1s, 97.5))

def evaluate(model, test_bundle, seed=0, boot=True):
    """Zero-shot (prototypes = the test data set's own label names) and few-shot linear probes."""
    Z = embed(model, test_bundle); labels = sorted(set(test_bundle.y)); P = TEXT(labels)
    pred = np.array(labels)[np.argmax(Z @ P.T, 1)]
    acc = accuracy_score(test_bundle.y, pred); f1 = f1_score(test_bundle.y, pred, average="macro"); (acc_ci, f1_ci) = bootstrap_ci(test_bundle.y, pred) if boot else ((np.nan, np.nan), (np.nan, np.nan))
    res = dict(zeroshot_acc=acc, zeroshot_f1=f1, zeroshot_acc_lo=acc_ci[0], zeroshot_acc_hi=acc_ci[1], zeroshot_f1_lo=f1_ci[0], zeroshot_f1_hi=f1_ci[1], n_windows=len(Z))
    rng = np.random.default_rng(seed)
    for frac in FEWSHOT_FRACS:
        tr = []
        for lab in labels:
            idx = np.where(test_bundle.y == lab)[0]; k = max(2, int(round(frac * len(idx)))); tr += list(rng.choice(idx, min(k, len(idx)), replace=False))
        tr = np.array(tr); te = np.setdiff1d(np.arange(len(Z)), tr)
        if len(set(test_bundle.y[tr])) < 2: continue
        clf = LogisticRegression(max_iter=2000, C=1.0).fit(Z[tr], test_bundle.y[tr]); p = clf.predict(Z[te])
        res[f"fewshot{int(frac*100)}_acc"] = accuracy_score(test_bundle.y[te], p); res[f"fewshot{int(frac*100)}_f1"] = f1_score(test_bundle.y[te], p, average="macro")
    return res, Z, pred

# %%
if MODE == "SMOKE": EPOCHS, SEEDS, BATCH_SIZE = 1, [0, 1], 64
# The training loop of the submitted run, unchanged.
def train_encoder(train_bundles, label_texts, seed, epochs=EPOCHS, tag="run"):
    set_seed(seed); protos = torch.from_numpy(TEXT(label_texts)).to(DEVICE)
    model = ChannelTokenEncoder(protos.shape[1]).to(DEVICE); opt = torch.optim.AdamW(model.parameters(), 1e-3, weight_decay=1e-2)
    items = [(b.X[i], b.cemb, int(b.canon[i])) for b in train_bundles for i in range(len(b.X))]
    steps = max(1, len(items) // BATCH_SIZE); sched = torch.optim.lr_scheduler.OneCycleLR(opt, 1e-3, total_steps=epochs * steps)
    rng = np.random.default_rng(seed); losses = []
    pbar = tqdm(range(epochs), desc=f"train {tag}", leave=False)
    for ep in pbar:
        model.train(); order = rng.permutation(len(items)); tot = 0
        for s in range(steps):
            batch = [items[j] for j in order[s * BATCH_SIZE:(s + 1) * BATCH_SIZE]]
            if not batch: continue
            X, E, M, Y = [t.to(DEVICE) for t in collate(batch)]
            logits = model.logit_scale.exp() * model(X, E, M) @ protos.T
            loss = F.cross_entropy(logits, Y); opt.zero_grad(); loss.backward(); nn.utils.clip_grad_norm_(model.parameters(), 1.0); opt.step(); sched.step()
            tot += loss.item()
        losses.append(tot / steps); pbar.set_postfix(loss=f"{losses[-1]:.3f}")
    return model, losses

# %% [markdown]
# ## 8. Probe validation and reconciliation policies (X10, X11, X12, X13)
#
# These cells need no GPU. They answer Reviewer 1 (comment 4) and Reviewer 2 (weak aspect 4, changes 4 and 5).
#
# ### 8.1 X10: a physics-based gyroscope-unit probe
#
# The submitted gyroscope probe thresholds the size of the angular rate, so it depends on how much people moved.
# The probe below rests on rigid-body kinematics instead. For a sensor that rotates with angular velocity ω, the
# direction of gravity seen by its accelerometer, ĝ, changes as dĝ/dt = −ω × ĝ. The left side comes from the
# accelerometer in 1/s (radians per second), whatever the accelerometer unit. The right side comes from the
# gyroscope in its own unit. Their ratio is about 1 for rad/s and about 57.3 for deg/s. The probe uses quasi-static
# samples only and **abstains** when it finds too few, when the two sides are not correlated, or when the ratio
# falls outside both bands.

# %%
import zlib, itertools
from scipy import stats as spstats
def crc(s): return zlib.crc32(str(s).encode()) & 0xffffffff
R8 = WORK / "revision"; EVALS = R8 / "evals"; RUNS8 = R8 / "runs"; TABLES8 = R8 / "tables"; CI_DIR = R8 / "ci"; ANN2 = WORK / "annotator2"
for d in (R8, EVALS, RUNS8, TABLES8, CI_DIR, ANN2): d.mkdir(parents=True, exist_ok=True)
def save8(df, name, index=False):
    (df if df.shape[1] else pd.DataFrame({"note": ["no rows"]})).to_csv(TABLES8 / f"{name}.csv", index=index); print(f"[table] {name}: {df.shape[0]} rows"); return df
# The three signal probes are deterministic, so their value on an unmodified dataset is computed once.
_raw_probes = dict(rate=probe_rate, acc=probe_acc_unit, gyr=probe_gyro_unit); _STORE_IDS = {id(STORES[k]): k for k in STORES}
def _memo(name):
    fn = _raw_probes[name]; cache = {}
    def w(store):
        k = _STORE_IDS.get(id(store))
        if k is None or store is not STORES[k]: return fn(store)          # filtered or transformed copies are always recomputed
        if k not in cache: cache[k] = fn(store)
        return cache[k]
    return w
probe_rate, probe_acc_unit, probe_gyro_unit = _memo("rate"), _memo("acc"), _memo("gyr")
def gold_rate(key):
    r = GOLD[key]["sampling_rate_hz"]; return float(np.median(r)) if isinstance(r, list) else float(r)

def _movavg(x, k):
    if k <= 1: return x
    c = np.cumsum(np.vstack([np.zeros((1, x.shape[1])), x]), 0); return (c[k:] - c[:-k]) / k
def gyro_physics_pairs(acc, gyr, rate, max_samples=6000):
    """Per-sample pairs (|d g_hat/dt| in rad/s, |omega x g_hat| in gyroscope units) on quasi-static samples."""
    a = np.asarray(acc[:max_samples], float); w = np.asarray(gyr[:max_samples], float)
    k = max(3, int(round(0.25 * rate)))
    if len(a) < 4 * k or not (np.isfinite(a).all() and np.isfinite(w).all()): return None
    a = _movavg(a, k); w = _movavg(w, k)
    nrm = np.linalg.norm(a, axis=1); med = float(np.median(nrm))
    if not np.isfinite(med) or med <= 0: return None
    g = a / np.maximum(nrm, 1e-9)[:, None]
    dg = np.linalg.norm(g[2:] - g[:-2], axis=1) * rate / 2.0
    cr = np.linalg.norm(np.cross(w[1:-1], g[1:-1]), axis=1)
    quasi = np.abs(nrm / med - 1) < 0.10; q = quasi[2:] & quasi[:-2] & quasi[1:-1]
    m = q & (dg > 0.2) & (dg < 6.0) & np.isfinite(cr)
    return dg[m], cr[m]
PHYS_RAD = (0.4, 2.5); PHYS_DEG = (0.4 * 180 / np.pi, 2.5 * 180 / np.pi); PHYS_MIN_PAIRS = 200; PHYS_MIN_RHO = 0.3
def decide_gyro_physics(dg, cr):
    """Returns (unit or None, median ratio, number of pairs, Spearman rho). None = the probe abstains."""
    if len(dg) < PHYS_MIN_PAIRS: return None, None, int(len(dg)), None
    ratio = float(np.median(cr / dg))
    sub = np.arange(len(dg)) if len(dg) <= 20000 else np.random.default_rng(0).choice(len(dg), 20000, replace=False)
    rho = float(spstats.spearmanr(dg[sub], cr[sub])[0]); unit = None
    if np.isfinite(rho) and rho >= PHYS_MIN_RHO:
        if PHYS_RAD[0] <= ratio <= PHYS_RAD[1]: unit = "rad/s"
        elif PHYS_DEG[0] <= ratio <= PHYS_DEG[1]: unit = "deg/s"
    return unit, ratio, int(len(dg)), rho
def placement_triads(store):
    g = {}
    for i, c in enumerate(store["channels"]): g.setdefault((c["placement"], c["modality"]), []).append(i)
    return [(pl, g[(pl, "accelerometer")], g[(pl, "gyroscope")]) for (pl, m) in list(g) if m == "accelerometer"
            and len(g[(pl, m)]) == 3 and len(g.get((pl, "gyroscope"), [])) == 3]
def probe_gyro_physics(store, rate_hint=None, max_sessions=400):
    tri = placement_triads(store)
    if not tri: return None, None, 0, None
    D, C = [], []
    for s in store["sessions"][:max_sessions]:
        rate = float(s.rate_hz or rate_hint or DEFAULT_RATE)
        for pl, ai, gi in tri:
            r = gyro_physics_pairs(s.data[:, ai], s.data[:, gi], rate)
            if r is not None and len(r[0]): D.append(r[0]); C.append(r[1])
    if not D: return None, None, 0, None
    return decide_gyro_physics(np.concatenate(D), np.concatenate(C))

# ---- self-test on simulated rigid-body motion with known units (runs in seconds) ----
def simulate_imu(n=6000, rate=50.0, seed=0, deg=False, acc_scale=1.0, lin=0.05):
    rng = np.random.default_rng(seed); t = np.arange(n) / rate
    w = np.stack([sum(a * np.sin(2 * np.pi * f * t + p) for a, f, p in zip(rng.uniform(0.3, 1.2, 3), rng.uniform(0.2, 1.5, 3), rng.uniform(0, 6.28, 3)))
                  for _ in range(3)], 1)                                   # angular velocity, rad/s, sensor frame
    g = np.zeros((n, 3)); g[0] = [0, 0, 1.0]
    for i in range(1, n):
        gi = g[i - 1] - np.cross(w[i - 1], g[i - 1]) / rate; g[i] = gi / np.linalg.norm(gi)
    acc = (g + lin * rng.standard_normal((n, 3))) * acc_scale
    gyr = (w + 0.02 * rng.standard_normal((n, 3))) * (180 / np.pi if deg else 1.0)
    return acc, gyr
rows = []
for deg in (False, True):
    for rate in (25.0, 50.0, 100.0):
        for acc_scale, acc_unit in ((1.0, "g"), (9.81, "m/s^2")):
            for hint_factor in (1.0, 0.5, 2.0):                               # a wrong rate hint by a factor of two
                for seed in range(3):
                    a, w = simulate_imu(rate=rate, seed=seed, deg=deg, acc_scale=acc_scale)
                    u, ratio, n, rho = decide_gyro_physics(*gyro_physics_pairs(a, w, rate * hint_factor))
                    rows.append(dict(true="deg/s" if deg else "rad/s", rate=rate, acc_unit=acc_unit, rate_hint_factor=hint_factor, seed=seed,
                                     decided=u, ratio=ratio, pairs=n, rho=rho))
a, w = simulate_imu(seed=9); u_bad = decide_gyro_physics(*gyro_physics_pairs(a, np.random.default_rng(1).standard_normal(w.shape), 50.0))[0]
PHYS_SELFTEST = pd.DataFrame(rows); PHYS_SELFTEST["correct"] = PHYS_SELFTEST.decided == PHYS_SELFTEST.true
save8(PHYS_SELFTEST, "X10_physics_probe_selftest")
print(f"X10 self-test: {PHYS_SELFTEST.correct.mean():.1%} of {len(PHYS_SELFTEST)} simulated recordings decided correctly "
      f"(abstained {PHYS_SELFTEST.decided.isna().mean():.1%}); gyroscope replaced by noise -> decision: {u_bad}")
assert PHYS_SELFTEST[PHYS_SELFTEST.rate_hint_factor == 1.0].correct.all(), "physics probe failed its self-test"

# %% [markdown]
# ### 8.2 X10: the two gyroscope probes on the nine datasets, and on unit-flipped and activity-restricted subsets
#
# Each trial takes a dataset, optionally converts its gyroscope to the other unit, and optionally keeps one
# activity only. The reference unit of a trial is the physics-established unit of the dataset when the physics
# probe is defined on the full recordings, otherwise the documented unit. For each probe the table reports
# **coverage** (share of trials it decides), **correct** and **false** decisions.

# %%
PROBES = {}   # cached probe values on the native recordings
for k in ALL_DATASETS:
    st = STORES[k]; au, am = probe_acc_unit(st); gu, gp = probe_gyro_unit(st); pu, pr, pn, prho = probe_gyro_physics(st, rate_hint=gold_rate(k))
    rm, rs = probe_rate(st)
    PROBES[k] = dict(acc=au, acc_norm=am, gyr=gu, gyr_p99=gp, phys=pu, phys_ratio=pr, phys_pairs=pn, phys_rho=prho, rate=rm)
T_GYRO = pd.DataFrame([dict(dataset=k, documented=GOLD[k]["gyroscope_unit"], heuristic=v["gyr"], p99=v["gyr_p99"], physics=v["phys"],
                            physics_ratio=v["phys_ratio"], physics_pairs=v["phys_pairs"], physics_rho=v["phys_rho"],
                            heuristic_agrees_doc=(v["gyr"] == GOLD[k]["gyroscope_unit"]), physics_agrees_doc=(None if v["phys"] is None else v["phys"] == GOLD[k]["gyroscope_unit"]))
                       for k, v in PROBES.items() if GOLD[k]["gyroscope_unit"] is not None])
save8(T_GYRO, "X10_gyro_probes_by_dataset"); print(T_GYRO.round(3).to_string(index=False))
GYRO_REF = {k: (PROBES[k]["phys"] or GOLD[k]["gyroscope_unit"]) for k in ALL_DATASETS if GOLD[k]["gyroscope_unit"] is not None}
GYRO_REF_SOURCE = {k: ("physics" if PROBES[k]["phys"] else "documentation") for k in GYRO_REF}

STATIC_RX = r"sit|stand|lying|\blie\b|laying|sleep|elevator|watching|computer|typing|writing|reading|ironing"
DYNAMIC_RX = r"walk|run|jog|jump|rope|stairs|cycl|bike|row|sport|soccer|basket|stepper|trainer|climb|nordic"
def view_store(store, keep=None, fn=None, max_sessions=400):
    """A filtered and/or transformed copy of a session store (the cached sessions are never modified)."""
    out = []
    for s in store["sessions"]:
        if keep is not None and not keep(s): continue
        s2 = Session(s.subject, s.label, s.data, s.rate_hz, s.timestamps)
        out.append(fn(s2) if fn else s2)
        if len(out) >= max_sessions: break
    return dict(sessions=out, channels=store["channels"])
def col_idx(store, modality): return [i for i, c in enumerate(store["channels"]) if c["modality"] == modality]
def scale_cols(idx, f):
    def fn(s):
        d = s.data.astype(np.float32).copy(); d[:, idx] *= f; s.data = d; return s
    return fn
def outcome(decided, ref): return "abstain" if decided is None else ("correct" if decided == ref else "false")

rows = []
for k, ref in GYRO_REF.items():
    st = STORES[k]; gi = col_idx(st, "gyroscope"); labels = sorted(set(s.label for s in st["sessions"]))
    subsets = [("all sessions", None), ("static activities", lambda s: bool(re.search(STATIC_RX, s.label, re.I))),
               ("dynamic activities", lambda s: bool(re.search(DYNAMIC_RX, s.label, re.I)) and not re.search(STATIC_RX, s.label, re.I))]
    subsets += [(f"label: {l}", (lambda s, l=l: s.label == l)) for l in labels]
    for state in ("native", "flipped"):
        other = "deg/s" if ref == "rad/s" else "rad/s"; target = ref if state == "native" else other
        fn = None if state == "native" else scale_cols(gi, (180 / np.pi) if ref == "rad/s" else (np.pi / 180))
        for name, keep in subsets:
            v = view_store(st, keep, fn)
            if not v["sessions"]: continue
            hu, p99 = probe_gyro_unit(v); pu, ratio, n, rho = probe_gyro_physics(v, rate_hint=gold_rate(k))
            rows.append(dict(dataset=k, state=state, subset=("label" if name.startswith("label") else name), detail=name, reference=target,
                             reference_source=GYRO_REF_SOURCE[k], sessions=len(v["sessions"]), heuristic=hu, p99=p99, physics=pu, physics_ratio=ratio,
                             physics_pairs=n, heuristic_outcome=outcome(hu, target), physics_outcome=outcome(pu, target),
                             combined_outcome=outcome(pu, target) if pu is not None else "review"))
GYRO_TRIALS = pd.DataFrame(rows); save8(GYRO_TRIALS, "X10_gyro_trials_rows")
def rates(df, col):
    c = df[col].value_counts(); n = len(df)
    return dict(trials=n, coverage=100 * (1 - (c.get("abstain", 0) + c.get("review", 0)) / n), correct=100 * c.get("correct", 0) / n, false=100 * c.get("false", 0) / n)
T_GYRO_RATES = pd.DataFrame([dict(subset=sub, probe=p, **rates(g, f"{p}_outcome")) for sub, g in list(GYRO_TRIALS.groupby("subset")) + [("ALL TRIALS", GYRO_TRIALS)]
                             for p in ("heuristic", "physics", "combined")])
save8(T_GYRO_RATES, "X10_gyro_coverage_false_corrections"); print(T_GYRO_RATES.round(1).to_string(index=False))

# %% [markdown]
# ### 8.3 X11: stress tests of the accelerometer-unit and sampling-rate probes
#
# Each stress breaks one assumption of a probe on the real recordings. A probe should **abstain** when its
# evidence is gone. A **false** outcome is a wrong unit or a rate more than 10 % from the reference.

# %%
def sess_rate(k, s): return float(s.rate_hz or gold_rate(k))
def tf_highpass(k, ai):
    def fn(s):
        d = s.data.astype(np.float32).copy(); w = max(3, int(round(2.0 * sess_rate(k, s))))
        if len(d) > w:
            for c in ai: d[:, c] = d[:, c] - pd.Series(d[:, c]).rolling(w, center=True, min_periods=1).mean().values
        s.data = d; return s
    return fn
def tf_no_rest(k, ai):
    def fn(s):
        w = max(5, int(round(1.0 * sess_rate(k, s)))); nrm = np.linalg.norm(s.data[:, ai[:3]].astype(float), axis=1)
        sd = pd.Series(nrm).rolling(w, center=True, min_periods=1).std().fillna(0).values
        keep = sd >= np.median(sd); s.data = s.data[keep] if keep.sum() > 4 * w else s.data
        if s.timestamps is not None and len(s.timestamps) == len(keep): s.timestamps = s.timestamps[keep] if keep.sum() > 4 * w else s.timestamps
        return s
    return fn
def tf_wrong_group(store):
    ch = store["channels"]; acc = {}; gyr = {}
    for i, c in enumerate(ch):
        (acc if c["modality"] == "accelerometer" else gyr if c["modality"] == "gyroscope" else {}).setdefault(c["placement"], []).append(i)
    places = list(acc); swaps = []; kind = "duplicated axis"
    for j, pl in enumerate(places):
        y = acc[pl][1]
        if pl in gyr: src = gyr[pl][1]; kind = "gyroscope axis inside the accelerometer triad"
        elif len(places) > 1: src = acc[places[(j + 1) % len(places)]][0]; kind = "axis from another placement"
        else: src = acc[pl][0]
        swaps.append((y, src))
    def fn(s):
        d = s.data.astype(np.float32).copy()
        for y, src in swaps: d[:, y] = s.data[:, src]
        s.data = d; return s
    return fn, kind
rows = []
for k in ALL_DATASETS:
    st = STORES[k]; ai = col_idx(st, "accelerometer"); ref = GOLD[k]["accelerometer_unit"]; labels = sorted(set(s.label for s in st["sessions"]))
    to_g = {"g": 1.0, "m/s^2": 1 / 9.81, "milli-g": 1e-3}[ref]
    wfn, wkind = tf_wrong_group(st)
    tests = [("native", None, None, ref), ("converted to g", None, scale_cols(ai, to_g), "g"), ("converted to m/s^2", None, scale_cols(ai, to_g * 9.81), "m/s^2"),
             ("converted to milli-g", None, scale_cols(ai, to_g * 1000), "milli-g"),
             ("gravity removed (high-pass)", None, tf_highpass(k, ai), ref), ("rest periods removed", None, tf_no_rest(k, ai), ref),
             ("dynamic activities only", lambda s: bool(re.search(DYNAMIC_RX, s.label, re.I)) and not re.search(STATIC_RX, s.label, re.I), None, ref),
             (f"wrong channel grouping ({wkind})", None, wfn, ref)]
    tests += [(f"label: {l}", (lambda s, l=l: s.label == l), None, ref) for l in labels]
    for name, keep, fn, target in tests:
        v = view_store(st, keep, fn)
        if not v["sessions"]: continue
        u, m = probe_acc_unit(v)
        rows.append(dict(dataset=k, probe="accelerometer unit", stress=("single activity" if name.startswith("label") else re.sub(r" \(.*\)$", "", name) if name.startswith("wrong") else name),
                         detail=name, reference=target, decided=u, value=m, outcome=outcome(u, target)))
# sampling-rate probe: only datasets with timestamps
def tf_time(kind, seed=0):
    def fn(s):
        if s.timestamps is None or len(s.timestamps) < 50: return s
        rng = np.random.default_rng(crc(f"{kind}|{s.subject}|{s.label}|{len(s.timestamps)}|{seed}")); t = np.asarray(s.timestamps, float).copy(); dt = np.median(np.diff(t))
        if kind == "jitter 20 %": t = t + rng.uniform(-0.2, 0.2, len(t)) * dt
        elif kind == "10 % samples dropped": t = t[np.sort(rng.choice(len(t), int(0.9 * len(t)), replace=False))]
        elif kind == "5 % duplicated stamps": idx = rng.choice(np.arange(1, len(t)), int(0.05 * len(t)), replace=False); t[idx] = t[idx - 1]
        elif kind == "stamps rounded to 10 ms": t = np.round(t, 2)
        elif kind == "half the sessions at half rate":
            if rng.random() < 0.5: t = t[::2]
        s.timestamps = t; s.rate_hz = rate_from_timestamps(t); return s
    return fn
def rate_clusters(rates):
    """Distinct measured rates: sorted rates are merged while they stay within 10 % of the smallest of a cluster."""
    out = []
    for x in sorted(float(r) for r in rates if r):
        if out and x <= 1.10 * out[-1][0]: out[-1].append(x)
        else: out.append([x])
    return [float(np.median(c)) for c in out]
for k in ALL_DATASETS:
    st = STORES[k]; has_ts = any(s.timestamps is not None for s in st["sessions"][:400]); ref = gold_rate(k)
    if not has_ts:
        rows.append(dict(dataset=k, probe="sampling rate", stress="no timestamps in the files", detail="native", reference=ref, decided=None, value=None, outcome="abstain")); continue
    for kind in ("native", "jitter 20 %", "10 % samples dropped", "5 % duplicated stamps", "stamps rounded to 10 ms", "half the sessions at half rate"):
        v = view_store(st, None, None if kind == "native" else tf_time(kind)); rs = [s.rate_hz for s in v["sessions"] if s.rate_hz]
        if not rs: rows.append(dict(dataset=k, probe="sampling rate", stress=kind, detail=kind, reference=ref, decided=None, value=None, outcome="abstain")); continue
        med = float(np.median(rs)); cl = rate_clusters(rs)
        if kind == "half the sessions at half rate":
            ok = len(cl) == 2 and abs(cl[0] - ref / 2) / (ref / 2) <= 0.10 and abs(cl[1] - ref) / ref <= 0.10
        else: ok = abs(med - ref) / ref <= 0.10
        rows.append(dict(dataset=k, probe="sampling rate", stress=kind, detail=kind, reference=ref, decided=json.dumps([round(c, 2) for c in cl]), value=med, outcome="correct" if ok else "false"))
STRESS = pd.DataFrame(rows); save8(STRESS, "X11_probe_stress_rows")
T_STRESS = (STRESS.groupby(["probe", "stress"]).outcome.value_counts().unstack(fill_value=0).reindex(columns=["correct", "abstain", "false"], fill_value=0))
T_STRESS["trials"] = T_STRESS.sum(1); T_STRESS = T_STRESS.reset_index(); save8(T_STRESS, "X11_probe_stress_summary"); print(T_STRESS.to_string(index=False))

# %% [markdown]
# ### 8.4 Reconciliation policies, review burden, probe-only baseline (R1.4, R1.6, R2.RC4, R2.RC5)
#
# Three policies are compared on the same extraction runs.
#
# - **overwrite** (as submitted, Eq. 10): every contradicted value is replaced by the probe value.
# - **review**: probes with physical evidence (timestamps, resting gravity) overwrite. The amplitude heuristic for
#   the gyroscope only fills a missing value; a conflict with a stated value is kept and **routed to review**.
# - **physics**: as *review*, but the physics-based gyroscope probe decides whenever it is defined.

# %%
SIG_FIELDS = ["sampling_rate_hz", "accelerometer_unit", "gyroscope_unit"]
ACC_UNITS_OK = ("g", "m/s^2", "milli-g"); GYR_UNITS_OK = ("rad/s", "deg/s")
_PHYS_CACHE = {}
def physics_for(key, rate_hint):
    h = None if rate_hint is None else round(float(rate_hint), 1)
    if (key, h) not in _PHYS_CACHE: _PHYS_CACHE[(key, h)] = probe_gyro_physics(STORES[key], rate_hint=h)
    return _PHYS_CACHE[(key, h)]
def _num_rate(v):
    if isinstance(v, list): v = [x for x in v if isinstance(x, (int, float))]; return float(np.median(v)) if v else None
    return float(v) if isinstance(v, (int, float)) and v > 0 else None
def verify_record2(key, rec, policy="review"):
    """Returns (verified_record, audit_rows) under the 'review' or the 'physics' policy."""
    st = STORES[key]; ver = dict(rec); rows = []; P = PROBES[key]
    def row(field, status, doc, data, evidence, action, review):
        rows.append(dict(dataset=key, field=field, status=status, documented=doc, data=data, evidence=evidence, action=action, needs_review=review, policy=policy))
    # sampling rate: timestamps are physical evidence (the measured rates are NOT rounded to 10 Hz here)
    rates = [s.rate_hz for s in st["sessions"] if s.rate_hz]; doc = rec.get("sampling_rate_hz")
    if not rates: row("sampling_rate_hz", "unverifiable", doc, None, "none", "keep", True)
    else:
        cl = rate_clusters(rates); med = float(np.median(rates)); docs = doc if isinstance(doc, list) else [doc]; docs = [d for d in docs if isinstance(d, (int, float))]
        ok = bool(docs) and all(any(abs(d - r) / r <= 0.10 for r in cl) for d in docs)
        if ok: row("sampling_rate_hz", "confirmed", doc, med, "physical", "keep", False)
        else: ver["sampling_rate_hz"] = cl if len(cl) > 1 else med; row("sampling_rate_hz", "contradicted", doc, med, "physical", "overwrite" if docs else "fill", False)
    # accelerometer unit: resting gravity is physical evidence
    u, m = P["acc"], P["acc_norm"]; doc = rec.get("accelerometer_unit")
    if u is None: row("accelerometer_unit", "unverifiable", doc, m, "none", "keep", True)
    elif doc == u: row("accelerometer_unit", "confirmed", doc, f"{u} (|a|≈{m:.2f})", "physical", "keep", False)
    else: ver["accelerometer_unit"] = u; row("accelerometer_unit", "contradicted", doc, f"{u} (|a|≈{m:.2f})", "physical", "overwrite" if doc in ACC_UNITS_OK else "fill", False)
    # gyroscope unit
    hu, p99 = P["gyr"], P["gyr_p99"]; doc = rec.get("gyroscope_unit")
    if hu is None: row("gyroscope_unit", "unverifiable", doc, None, "none", "keep", False)
    else:
        pu = physics_for(key, _num_rate(ver.get("sampling_rate_hz")))[0] if policy == "physics" else None
        val, ev = (pu, "physical") if pu is not None else (hu, "heuristic"); data = f"{val} ({'physics' if pu is not None else f'p99≈{p99:.1f}'})"
        if doc == val: row("gyroscope_unit", "confirmed", doc, data, ev, "keep", False)
        elif doc not in GYR_UNITS_OK: ver["gyroscope_unit"] = val; row("gyroscope_unit", "contradicted", doc, data, ev, "fill", ev == "heuristic")
        elif ev == "physical": ver["gyroscope_unit"] = val; row("gyroscope_unit", "contradicted", doc, data, ev, "overwrite", False)
        else: row("gyroscope_unit", "review", doc, data, ev, "review", True)
    # file-level and layout fields: as submitted
    n = probe_participants(st); doc = rec.get("n_participants")
    if doc == n: row("n_participants", "confirmed", doc, n, "file", "keep", False)
    else: ver["n_participants"] = n; row("n_participants", "contradicted", doc, n, "file", "overwrite", False)
    for f, probe in (("sensor_placements", probe_placements), ("modalities", probe_modalities)):
        data = probe(st); f1 = fuzzy_set_f1(rec.get(f), data)
        if f1 >= 0.8: row(f, "confirmed", rec.get(f), data, "layout", "keep", False)
        else: ver[f] = data; row(f, "contradicted", rec.get(f), data, "layout", "overwrite", True)
    data = probe_labels(st); f1 = fuzzy_set_f1(rec.get("activities"), data)
    if f1 >= 0.9: row("activities", "confirmed", len(rec.get("activities") or []), len(data), "file", "keep", False)
    else: ver["activities"] = data; row("activities", "contradicted", len(rec.get("activities") or []), len(data), "file", "overwrite", False)
    for f in ("devices", "protocol_type", "setting"): row(f, "unverifiable", rec.get(f), None, "none", "keep", True)
    return ver, rows

# verified records for every extraction run (submitted variants, X6 variants, parser) under the three policies
VERIFIED = {"overwrite": dict(VERIFIED_EXTRACTED), "review": {}, "physics": {}}; AUDIT2 = []; PAPER_STATUS = {}
for mv, recs in EXTRACTED.items():
    if mv not in VERIFIED["overwrite"]:
        VERIFIED["overwrite"][mv] = {}
        for k, rec in recs.items():
            v, rws = verify_record(k, rec); VERIFIED["overwrite"][mv][k] = v
    for k, rec in recs.items():
        _, rws = verify_record(k, rec)
        for r in rws: PAPER_STATUS[(mv, k, r["field"])] = r["status"]
    for pol in ("review", "physics"):
        VERIFIED[pol][mv] = {}
        for k, rec in recs.items():
            v, rws = verify_record2(k, rec, pol); VERIFIED[pol][mv][k] = v
            for r in rws: r.update(model=mv[0].split("/")[-1], variant=mv[1])
            AUDIT2 += rws
AUDIT2 = pd.DataFrame(AUDIT2); AUDIT2.to_csv(TABLES8 / "X10_audit_policies_rows.csv", index=False)

def _canon(v):
    if isinstance(v, (list, tuple, np.ndarray)): return [_canon(x) for x in v]
    if isinstance(v, (int, float, np.integer, np.floating)) and not isinstance(v, bool): return float(v)
    return v
def same(a, b): return _canon(a) == _canon(b)
def sig_match(field, v, g):
    if field == "sampling_rate_hz":
        vs = v if isinstance(v, list) else [v]; vs = [x for x in vs if isinstance(x, (int, float))]
        return bool(vs) and all(abs(x - g) / g <= 0.10 for x in vs)
    return v == g
rows = []
for mv, recs in EXTRACTED.items():
    for k, rec in recs.items():
        for f in SIG_FIELDS:
            g = GOLD[k][f]
            if g is None or isinstance(g, list): continue
            r = dict(model=mv[0].split("/")[-1], variant=mv[1], dataset=k, field=f, verifiable=PAPER_STATUS[(mv, k, f)] != "unverifiable",
                     submitted_run=(mv[1] in EXTRACTION_VARIANTS and mv != PARSER), extraction_only=sig_match(f, rec.get(f), g))
            for pol in VERIFIED:
                v = VERIFIED[pol][mv][k].get(f); r[pol] = sig_match(f, v, g); r[f"{pol}_changed"] = not same(v, rec.get(f))
                r[f"{pol}_false_correction"] = (not same(v, rec.get(f))) and not sig_match(f, v, g)
            if f == "gyroscope_unit" and k in GYRO_REF:
                for pol in VERIFIED: r[f"{pol}_vs_physics_reference"] = VERIFIED[pol][mv][k].get(f) == GYRO_REF[k]
                r["extraction_only_vs_physics_reference"] = rec.get(f) == GYRO_REF[k]
            rows.append(r)
POLICY_ROWS = pd.DataFrame(rows); save8(POLICY_ROWS, "X10_policy_rows")
def policy_table(df, label):
    v = df[df.verifiable]; out = []
    for pol in ["extraction_only"] + list(VERIFIED):
        d = dict(runs=label, policy=pol, checks=len(v), agreement_with_gold=100 * v[pol].mean(),
                 **{f"agree_{f}": 100 * v[v.field == f][pol].mean() for f in SIG_FIELDS},
                 gyro_agreement_with_physics_reference=100 * v[v.field == "gyroscope_unit"][f"{pol}_vs_physics_reference"].mean() if f"{pol}_vs_physics_reference" in v else np.nan,
                 false_corrections=int(v[f"{pol}_false_correction"].sum()) if pol != "extraction_only" else 0)
        out.append(d)
    return out
sub = POLICY_ROWS[POLICY_ROWS.submitted_run]
T_POLICY = pd.DataFrame(policy_table(sub, "submitted runs") + policy_table(POLICY_ROWS, "all runs incl. X6 variants and parser"))
keys10 = set((r.model, r.variant) for r in sub.itertuples())
for pol in ("review", "physics"):
    a = AUDIT2[(AUDIT2.policy == pol) & AUDIT2.field.isin(SIG_FIELDS) & (AUDIT2.status == "review")]
    T_POLICY.loc[(T_POLICY.policy == pol) & (T_POLICY.runs == "submitted runs"), "values_routed_to_review"] = sum((r.model, r.variant) in keys10 for r in a.itertuples())
    T_POLICY.loc[(T_POLICY.policy == pol) & (T_POLICY.runs != "submitted runs"), "values_routed_to_review"] = len(a)
T_POLICY["values_routed_to_review"] = T_POLICY["values_routed_to_review"].fillna(0).astype(int)
save8(T_POLICY, "X10_reconciliation_policies"); print(T_POLICY.round(1).to_string(index=False))

# fields that still need a person, per extraction run and policy (R1.6, R2.RC5)
def applies(k, f): return not (f == "gyroscope_unit" and GOLD[k]["gyroscope_unit"] is None)
a = AUDIT2[[applies(k, f) for k, f in zip(AUDIT2.dataset, AUDIT2.field)]]
T_REVIEW = (a.groupby(["policy", "model", "variant"]).agg(fields=("needs_review", "size"), need_review=("needs_review", "sum")).reset_index())
T_REVIEW["need_review_pct"] = 100 * T_REVIEW.need_review / T_REVIEW.fields
T_REVIEW_WHY = (a[a.needs_review].assign(reason=lambda d: np.where(d.evidence == "none", np.where(d.field.isin(SIG_FIELDS), "signal field without evidence", "documentation-only field"),
                                                                   np.where(d.evidence == "layout", "layout conflict with loader", np.where(d.status == "review", "heuristic conflict with stated value", "heuristic gap fill"))))
                .groupby(["policy", "model", "variant", "reason"]).size().rename("n").reset_index())
save8(T_REVIEW, "X12_fields_needing_review"); save8(T_REVIEW_WHY, "X12_fields_needing_review_by_reason")
print(T_REVIEW.groupby("policy").need_review_pct.describe()[["mean", "min", "max"]].round(1))

# probe-only baseline for the signal fields (no documentation, no language model)
rows = []
for k in ALL_DATASETS:
    for f, v in (("sampling_rate_hz", PROBES[k]["rate"]), ("accelerometer_unit", PROBES[k]["acc"]), ("gyroscope_unit (heuristic)", PROBES[k]["gyr"]), ("gyroscope_unit (physics)", PROBES[k]["phys"])):
        gf = f.split(" ")[0]; g = GOLD[k][gf]
        if g is None or isinstance(g, list): continue
        rows.append(dict(dataset=k, field=f, gold=g, probe=v, defined=v is not None, correct=(v is not None and sig_match(gf, v, g)),
                         correct_vs_physics_reference=(v == GYRO_REF.get(k)) if gf == "gyroscope_unit" and v is not None else np.nan))
PROBE_ONLY = pd.DataFrame(rows); save8(PROBE_ONLY, "X6_probe_only_rows")
T_PROBE_ONLY = PROBE_ONLY.groupby("field").agg(cells=("defined", "size"), coverage=("defined", "mean"), correct_when_defined=("correct", lambda s: s[PROBE_ONLY.loc[s.index, "defined"]].mean()),
                                               correct_counting_abstention_wrong=("correct", "mean")).mul([1, 100, 100, 100]).reset_index()
save8(T_PROBE_ONLY, "X6_probe_only_baseline"); print(T_PROBE_ONLY.round(1).to_string(index=False))

# does the choice of extractor still matter after verification? (physical inputs of the verified record vs gold)
rows = []
for mv in EXTRACTED:
    for pol in VERIFIED:
        okc = 0
        for k in ALL_DATASETS:
            v = VERIFIED[pol][mv][k]; has_ts = any(s.rate_hz for s in STORES[k]["sessions"])
            okc += int(v.get("accelerometer_unit") == GOLD[k]["accelerometer_unit"] and (GOLD[k]["gyroscope_unit"] is None or v.get("gyroscope_unit") == GOLD[k]["gyroscope_unit"])
                       and (has_ts or sig_match("sampling_rate_hz", v.get("sampling_rate_hz"), gold_rate(k))))
        raw = sum(int(EXTRACTED[mv][k].get("accelerometer_unit") == GOLD[k]["accelerometer_unit"] and (GOLD[k]["gyroscope_unit"] is None or EXTRACTED[mv][k].get("gyroscope_unit") == GOLD[k]["gyroscope_unit"])
                      and sig_match("sampling_rate_hz", EXTRACTED[mv][k].get("sampling_rate_hz"), gold_rate(k))) for k in ALL_DATASETS)
        rows.append(dict(model=mv[0].split("/")[-1], variant=mv[1], policy=pol, datasets=len(ALL_DATASETS), physical_inputs_equal_gold_before=raw, physical_inputs_equal_gold_after=okc))
T_INSENS = pd.DataFrame(rows); save8(T_INSENS, "X5_extractor_sensitivity_of_physical_inputs")
print(T_INSENS[T_INSENS.policy == "overwrite"].to_string(index=False))

# %% [markdown]
# ### 8.5 X12: time per dataset (R2.RC5)

# %%
rows = []
for k in ALL_DATASETS:
    rec = next(iter(EXTRACTED.values()))[k]; ts = []
    for _ in range(3):                                   # un-cached probes + reconciliation of one record
        t0 = time.perf_counter(); [fn(STORES[k]) for fn in _raw_probes.values()]; verify_record(k, rec); ts.append(time.perf_counter() - t0)
    t0 = time.perf_counter(); probe_gyro_physics(STORES[k], rate_hint=gold_rate(k)); tp = time.perf_counter() - t0
    n = sum(len(s.data) for s in STORES[k]["sessions"])
    rows.append(dict(dataset=k, sessions=len(STORES[k]["sessions"]), samples=n, channels=len(STORES[k]["channels"]), verification_seconds=float(np.median(ts)), physics_probe_seconds=tp))
TIMING = pd.DataFrame(rows)
mf = WORK / "runs" / "manifest.jsonl"
if mf.exists():
    mm = pd.DataFrame([json.loads(l) for l in mf.read_text().splitlines() if l.strip()]); ex = mm[mm.stage == "extraction"].copy()
    if len(ex):
        ex["time"] = pd.to_datetime(ex.time); ex = ex.sort_values("time"); ex["sec"] = ex.groupby("model").time.diff().dt.total_seconds()
        if "seconds" in ex: ex["sec"] = ex["seconds"].fillna(ex["sec"])
        ex = ex[(ex.sec > 0) & (ex.sec < 600)]
        TIMING = TIMING.merge(ex.groupby("dataset").sec.agg(extraction_seconds_median="median", extraction_seconds_max="max").reset_index(), on="dataset", how="left")
        save8(ex.groupby("model").sec.agg(["count", "min", "median", "max"]).reset_index(), "X12_extraction_time_by_model")
save8(TIMING, "X12_time_per_dataset"); print(TIMING.round(2).to_string(index=False))

# %% [markdown]
# ### 8.6 X13: second annotator (R2.W4, R2.RC4)
#
# This cell writes an empty template to `WORK_DIR/annotator2/`. A second person fills it **from the official
# documentation only, without opening the gold records**. Once the two CSV files contain values, re-run this cell:
# it reports agreement by field, Cohen's kappa, and the list of disagreements to adjudicate. No number is produced
# until a human has filled the files. (SMOKE mode fills them with a simulated annotator to test the code.)

# %%
ANN_FIELDS = ["sampling_rate_hz", "n_participants", "accelerometer_unit", "gyroscope_unit", "sensor_placements", "modalities", "devices", "protocol_type", "setting"]
ff, lf = ANN2 / "annotator2_fields.csv", ANN2 / "annotator2_labels.csv"
if not ff.exists():
    pd.DataFrame([dict(dataset=k, dataset_name=DATASET_REGISTRY[k]["name"], field=f, definition=FIELD_HELP[f], value="", source_quote_or_page="")
                  for k in ALL_DATASETS for f in ANN_FIELDS]).to_csv(ff, index=False)
if not lf.exists():
    pd.DataFrame([dict(dataset=k, raw_label=l, canonical_class="", also_defensible="") for k in ALL_DATASETS for l in GOLD[k]["activities"]]).to_csv(lf, index=False)
(ANN2 / "taxonomy.txt").write_text("\n".join(CANONICAL_ACTIVITIES))
(ANN2 / "README_annotator.txt").write_text(
    "Second-annotator instructions\n\n1. Use only the official documentation of each dataset (repository page, README, dataset paper).\n"
    "2. Do not open the gold records or the manuscript tables while annotating.\n3. annotator2_fields.csv: fill the 'value' column. Separate list items with ';'. Write 'none' if the dataset has no gyroscope. "
    "Leave a cell empty only if the documentation does not state the value. Note the page or sentence you used.\n"
    "4. annotator2_labels.csv: map every raw label to exactly one class of taxonomy.txt. If a second class is also defensible, name it in 'also_defensible'.\n")
ANN_SIMULATED = False
if MODE == "SMOKE":
    a = pd.read_csv(ff, dtype=str).fillna("")
    a["value"] = [(";".join(map(str, GOLD[k][f])) if isinstance(GOLD[k][f], list) else ("none" if GOLD[k][f] is None else str(GOLD[k][f]))) for k, f in zip(a.dataset, a.field)]
    a.loc[a.index[2], "value"] = "m/s^2" if a.loc[a.index[2], "value"] == "g" else "g"; a.to_csv(ff, index=False)
    b = pd.read_csv(lf, dtype=str).fillna(""); b["canonical_class"] = [GOLD[k]["canonical_map"][l] for k, l in zip(b.dataset, b.raw_label)]
    b.loc[b.index[0], "canonical_class"] = "other"; b.to_csv(lf, index=False); ANN_SIMULATED = True
a = pd.read_csv(ff, dtype=str).fillna(""); b = pd.read_csv(lf, dtype=str).fillna("")
if (a.value.str.strip() != "").any() and (b.canonical_class.str.strip() != "").any():
    from sklearn.metrics import cohen_kappa_score
    def parse(f, v):
        v = v.strip()
        if v == "": return None
        if f in ("sampling_rate_hz", "n_participants"):
            nums = re.findall(r"\d+(?:\.\d+)?", v); return (float(nums[0]) if f == "sampling_rate_hz" else int(float(nums[0]))) if nums else None
        if f in ("sensor_placements", "modalities", "devices"): return [x.strip().lower() for x in re.split(r"[;\n]", v) if x.strip()]
        v = normalise_record({f: v}).get(f); return None if v in ("none", "n/a", "no gyroscope") else v
    rows = []
    for r in a.itertuples():
        g = GOLD[r.dataset][r.field]; v = parse(r.field, r.value)
        if r.field == "sampling_rate_hz": ok = v is not None and sig_match(r.field, v, gold_rate(r.dataset))
        elif r.field in ("sensor_placements", "modalities", "devices"): ok = fuzzy_set_f1(v, g) >= 0.8
        else: ok = v == g
        rows.append(dict(dataset=r.dataset, field=r.field, annotator1=g, annotator2=v, agree=bool(ok)))
    A = pd.DataFrame(rows); b["annotator1"] = [GOLD[k]["canonical_map"].get(l) for k, l in zip(b.dataset, b.raw_label)]
    b["agree"] = b.canonical_class.str.strip() == b.annotator1; b["agree_or_defensible"] = b.agree.values | np.array([g in [x.strip() for x in str(d).split(";")] for g, d in zip(b.annotator1, b.also_defensible)], bool)
    cat = A[A.field.isin(["accelerometer_unit", "gyroscope_unit", "protocol_type", "setting"])]
    T_ANN = pd.concat([A.groupby("field").agree.agg(items="size", agreement_pct=lambda s: 100 * s.mean()).reset_index(),
                       pd.DataFrame([dict(field="label mapping (all raw labels)", items=len(b), agreement_pct=100 * b.agree.mean()),
                                     dict(field="label mapping (counting defensible alternatives)", items=len(b), agreement_pct=100 * b.agree_or_defensible.mean())])], ignore_index=True)
    kap = dict(kappa_label_mapping=float(cohen_kappa_score(b.annotator1, b.canonical_class.str.strip())),
               kappa_categorical_fields=float(cohen_kappa_score(cat.annotator1.astype(str), cat.annotator2.astype(str))), simulated=ANN_SIMULATED)
    T_ANN["simulated_annotator"] = ANN_SIMULATED
    save8(T_ANN, "X13_interannotator_agreement"); jdump(kap, TABLES8 / "X13_kappa.json")
    save8(pd.concat([A[~A.agree].assign(kind="field"), b[~b.agree].rename(columns={"raw_label": "field", "canonical_class": "annotator2"}).assign(kind="label")[["dataset", "field", "annotator1", "annotator2", "kind", "also_defensible"]]], ignore_index=True),
          "X13_disagreements_to_adjudicate")
    print(T_ANN.round(1).to_string(index=False)); print(kap)
else:
    print(f"X13: template written to {ANN2}. Ask the second annotator to fill the two CSV files, then re-run this cell.")

# %% [markdown]
# ## 9. Revision infrastructure: compiled inputs, common labelled intervals, evaluation
#
# **Compiled inputs.** A *side* (training side or target side) is described by where its physical normalisation
# comes from (`phys`) and where its channel text comes from (`text`). The five submitted conditions are
# M0 = (default, none), M1 = (default, generic), M2 = (extracted, extracted), M3 = (verified, verified) and
# M4 = (gold, gold). Any other pairing is now possible, on either side, which is what X2 to X4 need.
#
# **X1: common labelled intervals.** Each held-out recording is cut once into non-overlapping 5-s intervals on its
# raw time axis, using the reference rate (measured from timestamps, else the gold rate). The set is fixed by a
# class-stratified draw with one seed and is the same for every condition and every model seed. A condition
# processes an interval by taking its own 150-sample window centred on the interval. If its record makes that
# impossible (the session is too short at the assumed rate, or the window would have to move by more than half its
# length), the interval is reported as *not processable* by that condition.

# %%
if MODE == "SMOKE":
    X14_SEEDS = [0]; FEWSHOT_SUBJECT_SPLITS = 2; RUN_TIER1 = RUN_TIER2 = RUN_TIER3 = True
def pick_source(model):
    key = (model, "retrieval")
    return key if key in EXTRACTED and all(k in EXTRACTED[key] for k in ALL_DATASETS) else None
QWEN = pick_source(EXTRACTED_MODEL_FOR_M2); SECOND = pick_source(SECOND_EXTRACTOR)
if MODE == "SMOKE":
    _mock = sorted({m for (m, v) in EXTRACTED if v == "retrieval" and m != PARSER[0]}); QWEN, SECOND = (_mock[0], "retrieval"), (_mock[-1], "retrieval")
assert QWEN is not None, "the records of the submitted extractor are missing: check WORK_DIR/extracted or set HF_TOKEN"
if SECOND is None: print("WARNING: no cached records for", SECOND_EXTRACTOR, "-> X5 will be skipped (set HF_TOKEN to extract them)")
PROBE_PHYS = {k: dict(acc=PROBES[k]["acc"], gyr=(PROBES[k]["phys"] or PROBES[k]["gyr"])) for k in ALL_DATASETS}

def side(phys, text, source=None, policy="overwrite", pdef=None, tdef=None):
    return dict(phys=phys, text=text, source=source, policy=policy, pdef=dict(pdef or {}), tdef=dict(tdef or {}))
def rec_for(key, cond, cfg):
    src = cfg.get("source") or QWEN
    if cond == "M4": return GOLD[key]
    if cond == "M2": return EXTRACTED[src][key]
    if cond == "M3": return VERIFIED[cfg.get("policy", "overwrite")][src][key]
    raise KeyError(cond)
def phys_spec(key, cfg):
    c = cfg["phys"]
    if c in ("M0", "M1"): p = dict(acc=None, gyr=None, rate=None, session_rate=False)
    elif c == "PROBE": p = dict(acc=PROBE_PHYS[key]["acc"], gyr=PROBE_PHYS[key]["gyr"], rate=None, session_rate=True)
    else:
        r = rec_for(key, c, cfg); p = dict(acc=r.get("accelerometer_unit"), gyr=r.get("gyroscope_unit"), rate=r.get("sampling_rate_hz"), session_rate=(c == "M3"))
    d = cfg["pdef"]
    if d.get("acc_flip"): p["acc"] = "g" if p["acc"] == "m/s^2" else "m/s^2"
    if d.get("gyr_flip") and p["gyr"] in GYR_UNITS_OK: p["gyr"] = "deg/s" if p["gyr"] == "rad/s" else "rad/s"
    if d.get("rate_flip") and isinstance(p["rate"], (int, float)): p["rate"] = p["rate"] * 2 if p["rate"] < 60 else p["rate"] / 2
    return p
PLACEMENT_POOL = ["wrist", "chest", "ankle", "waist", "thigh", "upper arm", "back", "head", "front trouser pocket"]
def text_spec(key, cfg):
    c = cfg["text"]; td = cfg["tdef"]
    if c == "M0": return channel_descriptions(key, "M0_none")
    if c == "M1": return channel_descriptions(key, "M1_generic")
    if c in ("M2", "M3"): return channel_descriptions(key, "M2_extracted", rec_for(key, c, cfg))
    ch = [dict(x) for x in STORES[key]["channels"]]                     # gold text, with optional text-only defects
    for x in ch:
        if td.get("unit_text") and x["modality"] == "accelerometer": x["unit"] = "g" if x["unit"] == "m/s^2" else "m/s^2"
        if td.get("gyr_unit_text") and x["modality"] == "gyroscope" and x["unit"] in GYR_UNITS_OK: x["unit"] = "deg/s" if x["unit"] == "rad/s" else "rad/s"
    for kind in ("placement", "axis"):
        if td.get(kind):
            rng = np.random.default_rng(crc(f"{key}|{kind}|{td.get('seed', 0)}")); idx = rng.choice(len(ch), int(round(td[kind] * len(ch))), replace=False)
            for i in idx:
                if kind == "placement": ch[i]["placement"] = str(rng.choice([p for p in PLACEMENT_POOL if p not in ch[i]["placement"]]))
                else: ch[i]["axis"] = str(rng.choice([a for a in "xyz" if a != ch[i]["axis"]]))
    return [f"{x['modality']} {x['axis']}-axis, {x['placement']}, {x['unit']}" for x in ch]
def phys_sig(key, p): return (key, p["acc"], p["gyr"], json.dumps(p["rate"]), bool(p["session_rate"]))
def cfg_sig(key, cfg): return (phys_sig(key, phys_spec(key, cfg)), tuple(text_spec(key, cfg)))

# ---- training windows (the submitted harmonise_windows, with a small RAM cache) ----
_WCACHE = {}; COMPILE_TIMES = {}
def _evict(cache, new_bytes, cap_gb, size):
    while cache and sum(size(v) for v in cache.values()) + new_bytes > cap_gb * 1e9: cache.pop(next(iter(cache)))
def cached_windows(key, p, seed):
    sig = phys_sig(key, p) + (seed,)
    if sig not in _WCACHE:
        _evict(_WCACHE, 0.7e9, WINDOW_CACHE_GB, lambda v: v[0].nbytes)
        t0 = time.perf_counter()
        _WCACHE[sig] = harmonise_windows(key, p["acc"], p["gyr"], p["rate"], seed=seed, use_session_rate=p["session_rate"])
        COMPILE_TIMES.setdefault(sig[:-1], time.perf_counter() - t0)
    return _WCACHE[sig]
def make_bundle(key, cfg, seed, canon_map=None):
    X, y, subs = cached_windows(key, phys_spec(key, cfg), seed); cmap = canon_map or GOLD[key]["canonical_map"]
    return DSBundle(key, X, y, subs, TEXT(text_spec(key, cfg)), np.array([cmap.get(l, "other") for l in y]))

# ---- X1: common labelled intervals ----
def _ci_build(key):
    st = STORES[key]; fp = f"{len(st['sessions'])}|{sum(len(s.data) for s in st['sessions'])}|{INTERVAL_SEC}|{MAX_EVAL_INTERVALS}"; f = CI_DIR / f"{key}.npz"
    if f.exists():
        d = np.load(f, allow_pickle=False)
        if str(d["fp"]) == fp: return {k: d[k] for k in ("sess", "centre", "pos", "y", "subj")}
    sess, cen, pos, ys, subs = [], [], [], [], []
    for si, s in enumerate(st["sessions"]):
        L = int(round(INTERVAL_SEC * (float(s.rate_hz) if s.rate_hz else gold_rate(key))))
        for j in range(len(s.data) // L): sess.append(si); cen.append(j * L + L / 2.0); pos.append(j); ys.append(s.label); subs.append(s.subject)
    sess, cen, pos, ys, subs = np.array(sess, np.int32), np.array(cen, np.float64), np.array(pos, np.int32), np.array(ys, dtype=str), np.array(subs, dtype=str)
    if len(ys) > MAX_EVAL_INTERVALS:
        rng = np.random.default_rng(0); keep = []
        for lab in np.unique(ys):
            idx = np.where(ys == lab)[0]; n = max(20, int(MAX_EVAL_INTERVALS * len(idx) / len(ys))); keep += list(rng.choice(idx, min(n, len(idx)), replace=False))
        keep = np.array(sorted(keep)); sess, cen, pos, ys, subs = sess[keep], cen[keep], pos[keep], ys[keep], subs[keep]
    np.savez(f, sess=sess, centre=cen, pos=pos, y=ys, subj=subs, fp=np.array(fp)); return dict(sess=sess, centre=cen, pos=pos, y=ys, subj=subs)
CI = {}
for k in ALL_DATASETS:
    c = _ci_build(k); c["labels"] = sorted(set(c["y"])); c["yi"] = np.array([c["labels"].index(v) for v in c["y"]], np.int16)
    order = np.argsort(c["sess"], kind="stable"); cut = np.flatnonzero(np.diff(c["sess"][order])) + 1
    c["groups"] = {int(c["sess"][g[0]]): g for g in np.split(order, cut)} if len(order) else {}
    CI[k] = c
save8(pd.DataFrame([dict(dataset=k, intervals=len(c["y"]), classes=len(c["labels"]), subjects=len(set(c["subj"])), sessions_with_intervals=len(c["groups"])) for k, c in CI.items()]), "X1_common_interval_sets")

def session_src(s, p):
    rate = p["rate"]
    if isinstance(rate, list) or p["session_rate"]:
        return s.rate_hz or (float(np.median(rate)) if isinstance(rate, list) else (float(rate) if rate else DEFAULT_RATE))
    return float(rate) if rate else DEFAULT_RATE
_CIW = {}
def ci_windows(key, p):
    """One model input per common interval under physical spec p. Returns X [n, C, T] and a boolean 'processable' mask."""
    sig = phys_sig(key, p)
    if sig in _CIW: return _CIW[sig]
    _evict(_CIW, 0.2e9, 2.0, lambda v: v[0].nbytes)
    st = STORES[key]; ch = st["channels"]; T = int(WINDOW_SEC * TARGET_HZ); ci = CI[key]; n = len(ci["y"])
    scale = np.array([ACC_FACTOR.get(p["acc"], 1 / 9.81) if c["modality"] == "accelerometer" else GYR_FACTOR.get(p["gyr"], 1.0) / 5.0
                      if c["modality"] == "gyroscope" else 1.0 for c in ch], np.float32)
    X = np.zeros((n, len(ch), T), np.float32); ok = np.zeros(n, bool)
    for si, idx in ci["groups"].items():
        s = st["sessions"][si]; src = session_src(s, p); x = resample_to(s.data * scale, src, TARGET_HZ)
        if x is None or len(x) < T: continue
        for i in idx:
            j0 = int(round(ci["centre"][i] * TARGET_HZ / src - T / 2)); j = min(max(j0, 0), len(x) - T)
            if abs(j - j0) > T // 2: continue
            X[i] = x[j:j + T].T; ok[i] = True
    X = np.nan_to_num(np.clip(X, -20, 20)); _CIW[sig] = (X, ok); return _CIW[sig]

MAIN = {"M0_none": side("M0", "M0"), "M1_generic": side("M0", "M1"), "M2_extracted": side("M2", "M2"), "M3_verified": side("M3", "M3"), "M4_gold": side("M4", "M4")}
# consistency check: the revision code path compiles exactly the inputs of the submitted build_bundle()
for _k in (TRAIN_DATASETS[0], TEST_DATASETS[0]):
    for _c in CONDITIONS:
        _src = EXTRACTED[QWEN] if _c == "M2_extracted" else VERIFIED_EXTRACTED[QWEN] if _c == "M3_verified" else None
        _a = build_bundle(_k, _c, _src, None, 0); _b = make_bundle(_k, MAIN[_c], 0)
        assert _a.X.shape == _b.X.shape and np.array_equal(_a.X, _b.X) and np.array_equal(_a.cemb, _b.cemb) and np.array_equal(_a.canon, _b.canon), (_k, _c)
print("consistency check passed: the five submitted conditions compile to identical inputs in the revision code")
_COMMON = {}
def common_ok(key):
    """Intervals that all five submitted conditions can process: the set used for few-shot splits."""
    if key not in _COMMON: _COMMON[key] = np.all([ci_windows(key, phys_spec(key, c))[1] for c in MAIN.values()], 0)
    return _COMMON[key]

@torch.no_grad()
def embed_arr(model, X, cemb, bs=512):
    model.eval(); out = []; E0 = torch.from_numpy(cemb).to(DEVICE)
    for i in range(0, len(X), bs):
        x = torch.from_numpy(X[i:i + bs]).to(DEVICE)
        out.append(model(x, E0[None].expand(len(x), -1, -1), torch.ones(len(x), x.shape[1], dtype=torch.bool, device=DEVICE)).cpu().numpy())
    return np.concatenate(out) if out else np.zeros((0, cemb.shape[1]), np.float32)

# ---- X9: few-shot splits on the common intervals (no shared raw samples; identical for every condition) ----
def _fit_score(Z, y, tr, te):
    if len(tr) == 0 or len(te) == 0 or len(set(y[tr])) < 2: return None
    p = LogisticRegression(max_iter=2000, C=1.0).fit(Z[tr], y[tr]).predict(Z[te])
    return dict(acc=float(accuracy_score(y[te], p)), f1=float(f1_score(y[te], p, average="macro")), n_train=int(len(tr)), n_test=int(len(te)))
def fewshot_splits(key, frac, seed):
    """Yields (protocol, train indices, test indices) over the common intervals of a held-out dataset."""
    ci = CI[key]; ok = common_ok(key); y = ci["y"]; subj = ci["subj"]; allidx = np.where(ok)[0]; labels = ci["labels"]
    n_k = {lab: max(2, int(round(frac * int(np.sum(y[allidx] == lab))))) for lab in labels}
    # (a) random draw within each class (as submitted, but intervals do not overlap)
    rng = np.random.default_rng(seed); tr = []
    for lab in labels:
        idx = allidx[y[allidx] == lab]; tr += list(rng.choice(idx, min(n_k[lab], len(idx)), replace=False)) if len(idx) else []
    tr = np.array(sorted(tr), int); yield "random_nonoverlap", tr, np.setdiff1d(allidx, tr)
    # (b) temporally blocked within each user: the earliest intervals of each subject, then a one-interval gap
    tr = []
    for lab in labels:
        idx = allidx[y[allidx] == lab]
        if not len(idx): continue
        df = pd.DataFrame(dict(i=idx, s=subj[idx], sess=ci["sess"][idx], pos=ci["pos"][idx])).sort_values(["s", "sess", "pos"])
        df["rank"] = df.groupby("s").cumcount(); tr += list(df.sort_values(["rank", "s"]).i.values[:n_k[lab]])
    tr = np.array(sorted(tr), int); chosen = set(zip(ci["sess"][tr].tolist(), ci["pos"][tr].tolist()))
    near = np.array([((s, p - 1) in chosen or (s, p + 1) in chosen) for s, p in zip(ci["sess"][allidx].tolist(), ci["pos"][allidx].tolist())], bool)
    yield "blocked_within_user", tr, np.setdiff1d(allidx[~near], tr)
    # (c) subject-disjoint: labelled data from some subjects, test on the others
    S = sorted(set(subj[allidx])); n_ad = min(max(1, int(round(ADAPT_SUBJECT_FRAC * len(S)))), len(S) - 1)
    for r in range(FEWSHOT_SUBJECT_SPLITS if n_ad >= 1 else 0):
        rng = np.random.default_rng(1000 * r + 17); ad = set(rng.choice(S, n_ad, replace=False).tolist()); in_ad = np.array([s in ad for s in subj[allidx]], bool); tr = []
        for lab in labels:
            idx = allidx[in_ad & (y[allidx] == lab)]; tr += list(rng.choice(idx, min(n_k[lab], len(idx)), replace=False)) if len(idx) else []
        yield f"subject_disjoint#{r}", np.array(sorted(tr), int), allidx[~in_ad]
def fewshot_ci(Zfull, key, seed):
    res = {}; y = CI[key]["y"]
    for frac in FEWSHOT_FRACS:
        acc = {}
        for proto, tr, te in fewshot_splits(key, frac, seed):
            r = _fit_score(Zfull, y, tr, te)
            if r: acc.setdefault(proto.split("#")[0], []).append(r)
        for proto, rs in acc.items():
            res[f"{proto}@{int(frac * 100)}"] = dict(acc=float(np.mean([r["acc"] for r in rs])), f1=float(np.mean([r["f1"] for r in rs])), splits=len(rs),
                                                    n_train=float(np.mean([r["n_train"] for r in rs])), n_test=float(np.mean([r["n_test"] for r in rs])))
    return res

# ---- models, training, evaluation ----
_MODELS = {}
def get_model(name):
    if name not in _MODELS:
        _MODELS.clear()
        try: ck = torch.load(RUNS8 / f"{name}.pt", map_location=DEVICE, weights_only=True)
        except Exception: ck = torch.load(RUNS8 / f"{name}.pt", map_location=DEVICE)
        m = ChannelTokenEncoder(TEXT.dim).to(DEVICE); m.load_state_dict(ck["state"]); m.eval(); _MODELS[name] = m
    return _MODELS[name]
def train_run(name, cfg, seed, train_sets=None, canon_maps=None, proto_text=None):
    """Trains one encoder with the submitted training loop and saves its checkpoint. Cached and resumable."""
    out, pt = RUNS8 / f"{name}.json", RUNS8 / f"{name}.pt"
    if out.exists() and pt.exists(): return jload(out)
    t0 = time.time(); train_sets = list(train_sets or TRAIN_DATASETS)
    bundles = [make_bundle(k, cfg, seed, (canon_maps or {}).get(k)) for k in train_sets]
    canon_space = sorted(set(np.concatenate([b.canon for b in bundles]).tolist()))
    label_texts = [str(t) for t in (proto_text(canon_space) if proto_text else canon_space)]
    for b in bundles: b.canon = np.array([canon_space.index(c) for c in b.canon])
    model, losses = train_encoder(bundles, label_texts, seed, tag=name)
    torch.save(dict(state=model.state_dict(), label_texts=label_texts, canon_space=[str(c) for c in canon_space]), pt)
    res = dict(name=name, seed=seed, cfg=cfg, train_sets=train_sets, n_train_windows=int(sum(len(b.X) for b in bundles)), n_classes=len(canon_space),
               label_texts=label_texts, canon_space=canon_space, losses=losses, minutes=(time.time() - t0) / 60)
    jdump(res, out); log_manifest(stage="train_r8", name=name, seed=seed, minutes=res["minutes"], final_loss=losses[-1])
    _MODELS.clear(); _MODELS[name] = model.eval(); del bundles
    if DEVICE == "cuda": torch.cuda.empty_cache()
    return res
def eval_ci(name, key, tcfg, tag, seed, fewshot=False):
    """Zero-shot (and optionally few-shot) evaluation of a saved model on the common intervals of one dataset."""
    f = EVALS / f"{name}__{tag}__{key}.npz"
    if f.exists(): return json.loads(str(np.load(f, allow_pickle=False)["meta"]))
    model = get_model(name); X, ok = ci_windows(key, phys_spec(key, tcfg)); cemb = TEXT(text_spec(key, tcfg)); ci = CI[key]; P = TEXT(ci["labels"])
    Z = np.zeros((len(ok), P.shape[1]), np.float32); Z[ok] = embed_arr(model, X[ok], cemb)
    pred = np.full(len(ok), -1, np.int16); pred[ok] = np.argmax(Z[ok] @ P.T, 1)
    com = (common_ok(key) if key in TEST_DATASETS else ok) & ok
    m = dict(name=name, tag=tag, dataset=key, seed=seed, n=int(len(ok)), processable=int(ok.sum()), coverage=float(ok.mean()),
             acc=float(np.mean(pred[ok] == ci["yi"][ok])) if ok.any() else None,
             f1=float(f1_score(ci["yi"][ok], pred[ok], average="macro")) if ok.any() else None,
             acc_common=float(np.mean(pred[com] == ci["yi"][com])) if com.any() else None)
    if fewshot: m["fewshot"] = fewshot_ci(Z, key, seed)
    np.savez_compressed(f, pred=pred, meta=np.array(json.dumps(m))); return m
def eval_legacy(name, cfg, seed):
    """The submitted protocol (overlapping windows, per-seed cap, window-level few-shot), for the reproduction check."""
    f = EVALS / f"{name}__legacy.json"
    if f.exists(): return jload(f)
    model = get_model(name); res = {}
    for k in TEST_DATASETS:
        r, _, _ = evaluate(model, make_bundle(k, cfg, seed), seed, boot=False); res[k] = r
    jdump(res, f); return res

# %% [markdown]
# ## 10. Label alignment: E5 recomputed and saved, review budget, realistic label errors (X7, X8)
#
# The submitted run stored the accuracy of the three alignment methods but not the mappings themselves. They are
# recomputed here and saved. Canonical mappings enter **training** only; at test time each held-out dataset is
# classified against its own raw label names. X7 therefore swaps the mappings of the five training datasets.

# %%
def wordnet_align(label):
    toks = set(norm_tokens(label).split()); best, score = "other", 0
    try:
        import nltk
        from nltk.corpus import wordnet as wn
        try: wn.synsets("walk")
        except LookupError: nltk.download("wordnet", quiet=True); nltk.download("omw-1.4", quiet=True)
        def lemmas(t):
            out = {t}
            for s in wn.synsets(t): out |= {l.name().lower().replace("_", " ") for l in s.lemmas()}
            return out
        exp = set().union(*[lemmas(t) for t in toks]) if toks else set()
    except Exception: exp = toks
    for c in CANONICAL_ACTIVITIES:
        ct = set(norm_tokens(c).split()); ov = len(exp & ct) + 2 * len(toks & ct)
        if ov > score: best, score = c, ov
    return best
def embedding_align(labels):
    """Nearest canonical class by sentence embedding, with the margin between the best and second-best class."""
    Pm = TEXT(CANONICAL_ACTIVITIES); S = TEXT(labels) @ Pm.T; o = np.argsort(-S, 1)
    return [CANONICAL_ACTIVITIES[i] for i in o[:, 0]], (S[np.arange(len(labels)), o[:, 0]] - S[np.arange(len(labels)), o[:, 1]]).astype(float).tolist()
def llm_align(labels, llm):
    prompt = ("Map each human-activity label to exactly one canonical class from this list:\n" + json.dumps(CANONICAL_ACTIVITIES) +
              "\nLabels:\n" + json.dumps(labels) + "\nReturn ONLY a JSON object {label: canonical_class}.")
    out = parse_json(llm.generate(prompt, 600)); return [out.get(l, "other") if out.get(l) in CANONICAL_ACTIVITIES else "other" for l in labels]

E5_FILE = R8 / "E5_mappings.json"
E5MAP = jload(E5_FILE) if E5_FILE.exists() else {}
for k in ALL_DATASETS:
    labels = GOLD[k]["activities"]; d = E5MAP.setdefault(k, {})
    d["gold"] = {l: GOLD[k]["canonical_map"][l] for l in labels}
    if "wordnet" not in d: d["wordnet"] = {l: wordnet_align(l) for l in labels}
    if "embedding" not in d:
        pred, margin = embedding_align(labels); d["embedding"] = dict(zip(labels, pred)); d["embedding_margin"] = dict(zip(labels, margin))
need_llm = [k for k in ALL_DATASETS if "llm_constrained" not in E5MAP[k]]
if need_llm and MODE == "SMOKE":
    for k in need_llm: E5MAP[k]["llm_constrained"] = {l: (g if crc(l) % 10 else "other") for l, g in E5MAP[k]["gold"].items()}
elif need_llm and RUN_E5_LLM_MAPPING:
    try:
        llm5 = LLM(EXTRACTED_MODEL_FOR_M2)
        for k in need_llm: E5MAP[k]["llm_constrained"] = dict(zip(GOLD[k]["activities"], llm_align(GOLD[k]["activities"], llm5)))
        llm5.close()
    except Exception as e: print("E5: the constrained-LLM mapping could not be computed:", repr(e))
jdump(E5MAP, E5_FILE)
E5_METHODS = [m for m in ("embedding", "llm_constrained", "wordnet") if all(m in E5MAP[k] for k in ALL_DATASETS)]
rows = [dict(dataset=k, split="train" if k in TRAIN_DATASETS else "held-out", raw_label=l, gold=g, **{m: E5MAP[k][m][l] for m in E5_METHODS},
             embedding_margin=E5MAP[k]["embedding_margin"][l]) for k in ALL_DATASETS for l, g in E5MAP[k]["gold"].items()]
E5ROWS = pd.DataFrame(rows); save8(E5ROWS, "X7_label_mappings_all_labels")
T_E5 = pd.DataFrame([dict(dataset=k, split=g.split.iloc[0], labels=len(g), **{m: 100 * (g[m] == g.gold).mean() for m in E5_METHODS}) for k, g in E5ROWS.groupby("dataset", sort=False)])
T_E5 = pd.concat([T_E5, pd.DataFrame([dict(dataset="MEAN (unweighted)", split="", labels=len(E5ROWS), **{m: T_E5[m].mean() for m in E5_METHODS}),
                                      dict(dataset="MEAN training datasets", split="train", labels=int((E5ROWS.split == "train").sum()), **{m: T_E5[T_E5.split == "train"][m].mean() for m in E5_METHODS})])], ignore_index=True)
save8(T_E5, "X7_label_alignment_accuracy"); print(T_E5.round(1).to_string(index=False))
save8(E5ROWS[np.any([E5ROWS[m] != E5ROWS.gold for m in E5_METHODS], 0)], "X7_label_mapping_disagreements")

# review budget: a person checks the least-confident share of the embedding mappings (training datasets, pooled)
tr_rows = E5ROWS[E5ROWS.split == "train"].sort_values("embedding_margin").reset_index(drop=True)
def reviewed_map(budget):
    n = int(round(budget * len(tr_rows))); rev = set(zip(tr_rows.dataset[:n], tr_rows.raw_label[:n]))
    return {k: {l: (E5MAP[k]["gold"][l] if (k, l) in rev else E5MAP[k]["embedding"][l]) for l in E5MAP[k]["gold"]} for k in ALL_DATASETS}, rev
rows = []
for bud in (0.0, 0.10, 0.25, 0.50, 0.75, 1.0):
    mp, rev = reviewed_map(bud)
    rows.append(dict(review_budget=bud, labels_reviewed=len(rev), accuracy_after_review=100 * np.mean([mp[k][l] == E5MAP[k]["gold"][l] for k in TRAIN_DATASETS for l in E5MAP[k]["gold"]]),
                     errors_caught=int(sum(E5MAP[k]["embedding"][l] != E5MAP[k]["gold"][l] for (k, l) in rev)),
                     errors_total=int(sum(E5MAP[k]["embedding"][l] != E5MAP[k]["gold"][l] for k in TRAIN_DATASETS for l in E5MAP[k]["gold"]))))
save8(pd.DataFrame(rows), "X7_review_budget_curve"); print(pd.DataFrame(rows).round(1).to_string(index=False))

# X8: realistic label errors, applied to the training side at full severity
def _trans_dest(label):
    m = re.search(r"\bto[ _](sit|stand|lie|lying|sitting|standing)", label.lower())
    return {"sit": "sitting", "sitting": "sitting", "stand": "standing", "standing": "standing", "lie": "lying", "lying": "lying"}[m.group(1)] if m else None
MAP_TRANSITION = {k: {l: (_trans_dest(l) or c) if c == "transition" else c for l, c in E5MAP[k]["gold"].items()} for k in ALL_DATASETS}
BROAD = {"jogging": "running", "nordic walking": "walking", "shuffling": "walking", "ascending stairs": "walking", "descending stairs": "walking",
         "rope jumping": "jumping", "sleeping": "lying", "vacuum cleaning": "house cleaning", "ironing": "house cleaning", "folding laundry": "house cleaning",
         "computer work": "sitting", "watching tv": "sitting", "car driving": "sitting", "writing/typing": "sitting", "drinking": "eating",
         "exercise (upper body)": "playing sport", "exercise (lower body)": "playing sport", "rowing": "playing sport", "elevator": "standing"}
MAP_BROAD = {k: {l: BROAD.get(c, c) for l, c in E5MAP[k]["gold"].items()} for k in ALL_DATASETS}
_S = TEXT(CANONICAL_ACTIVITIES) @ TEXT(CANONICAL_ACTIVITIES).T; np.fill_diagonal(_S, -np.inf)
NEAREST = {c: CANONICAL_ACTIVITIES[int(np.argmax(_S[i]))] for i, c in enumerate(CANONICAL_ACTIVITIES)}
save8(pd.DataFrame([dict(canonical=c, broad_category=BROAD.get(c, c), nearest_other_class=NEAREST[c]) for c in CANONICAL_ACTIVITIES]), "X8_label_error_definitions")
save8(pd.DataFrame([dict(dataset=k, raw_label=l, gold=c, transition_error=MAP_TRANSITION[k][l]) for k in ALL_DATASETS for l, c in E5MAP[k]["gold"].items() if MAP_TRANSITION[k][l] != c]), "X8_transition_remaps")

# %% [markdown]
# ## 11. Pre-specification of the confirmatory analysis (X14)
#
# The equivalence margin and the analysis are written to `revision/prereg.json` the first time this cell runs,
# **before any outer-fold model is trained**. Commit this notebook and that file to the repository before you
# switch `RUN_TIER3` on, so that the date is public.

# %%
PREREG = R8 / "prereg.json"
if not PREREG.exists():
    jdump(dict(written=time.strftime("%Y-%m-%d %H:%M:%S"), outer_fold_runs_finished_at_writing=len(list(RUNS8.glob("R8_LODO_*.json"))),
               hypothesis="Signal-verified automatic metadata (M3) is practically equivalent to expert metadata (M4), with the expert label mapping held fixed.",
               design="Leave-one-dataset-out over the nine datasets: train on eight, evaluate zero-shot on the ninth, on the common labelled intervals.",
               unit_of_analysis="dataset (seed-averaged difference M4 - M3 in zero-shot accuracy, percentage points); n = 9",
               equivalence_margin_points=EQUIV_MARGIN_PTS, test="two one-sided t-tests (TOST) at alpha = 0.05 on the nine dataset-level differences",
               margin_rationale="Three points lie below the mean within-dataset seed standard deviation of the expert condition in the submitted run (4.5 points).",
               tuning="None. Architecture, optimiser, epochs and probe thresholds are those of the submitted run.", conditions=X14_CONDS, seeds=X14_SEEDS), PREREG)
print(json.dumps(jload(PREREG), indent=1))

# %% [markdown]
# ## 12. Run plan
#
# Each line is one training run of about 35 minutes on an L4. Finished runs are skipped, so the notebook can be
# stopped and restarted at any point.

# %%
TS = {   # X2/X3: target-side single-factor changes, applied to the held-out dataset of gold-trained models
 "ts_acc_scale": side("M4", "M4", pdef=dict(acc_flip=True)), "ts_acc_text": side("M4", "M4", tdef=dict(unit_text=True)),
 "ts_acc_scale+text": side("M4", "M4", pdef=dict(acc_flip=True), tdef=dict(unit_text=True)),
 "ts_gyr_scale": side("M4", "M4", pdef=dict(gyr_flip=True)), "ts_rate": side("M4", "M4", pdef=dict(rate_flip=True)),
 "ts_placement_text": side("M4", "M4", tdef=dict(placement=1.0)), "ts_axis_text": side("M4", "M4", tdef=dict(axis=1.0)),
 "ts_text_generic": side("M4", "M1"), "ts_text_none": side("M4", "M0")}
PLAN = []
def add(tier, exp, label, seed, cfg, **kw): PLAN.append(dict(tier=tier, exp=exp, label=label, name=f"R8_{label}_s{seed}", seed=seed, cfg=cfg, order=len(PLAN), **kw))
MAP_EMB = {k: E5MAP[k]["embedding"] for k in ALL_DATASETS}; MAP_REV, _ = reviewed_map(REVIEW_BUDGET)
MAP_LLM = {k: E5MAP[k]["llm_constrained"] for k in ALL_DATASETS} if "llm_constrained" in E5_METHODS else None
for seed in SEEDS:
    for c in CONDITIONS: add(1, "E3", f"E3_{c}", seed, MAIN[c], cond=c)
    add(1, "X4", "X4_gold-phys_generic-text", seed, side("M4", "M1")); add(1, "X4", "X4_default-phys_gold-text", seed, side("M0", "M4"))
    add(1, "X4", "X4_probe-phys_generic-text", seed, side("PROBE", "M1"))
    add(1, "X3", "X3_unit-scale-only", seed, side("M4", "M4", pdef=dict(acc_flip=True)))      # the unit defect of the submitted E4
    add(1, "X3", "X3_unit-text-only", seed, side("M4", "M4", tdef=dict(unit_text=True)))
    add(1, "X3", "X3_unit-scale+text", seed, side("M4", "M4", pdef=dict(acc_flip=True), tdef=dict(unit_text=True)))
    add(1, "X7", "X7_map-embedding", seed, MAIN["M4_gold"], canon_maps=MAP_EMB)
    if MAP_LLM: add(1, "X7", "X7_map-llm", seed, MAIN["M4_gold"], canon_maps=MAP_LLM)
    add(1, "X7", "X7_map-embedding-reviewed", seed, MAIN["M4_gold"], canon_maps=MAP_REV)
    if SECOND:
        add(2, "X5", "X5_second_M2", seed, side("M2", "M2", source=SECOND)); add(2, "X5", "X5_second_M3", seed, side("M3", "M3", source=SECOND))
    add(2, "X8", "X8_transition-to-posture", seed, MAIN["M4_gold"], canon_maps=MAP_TRANSITION)
    add(2, "X8", "X8_over-broad", seed, MAIN["M4_gold"], canon_maps=MAP_BROAD)
    add(2, "X8", "X8_nearest-class-text", seed, MAIN["M4_gold"], proto_text=lambda cs: [NEAREST[c] for c in cs])
for seed in (X14_SEEDS if RUN_TIER3 else []):
    for k in ALL_DATASETS:
        for c in X14_CONDS: add(3, "X14", f"LODO_{k}_{c}", seed, MAIN[c], cond=c, train_sets=[d for d in ALL_DATASETS if d != k], eval_sets=[k], fold=k)
M3_POLICY_TESTS = {pol: all(cfg_sig(k, MAIN["M3_verified"]) == cfg_sig(k, side("M3", "M3", policy=pol)) for k in TRAIN_DATASETS) for pol in ("review", "physics")}
print("M3 under the 'review' / 'physics' policies has the same training-side inputs as submitted M3:", M3_POLICY_TESTS,
      "(True: evaluated with the M3 checkpoints, no extra training)")
def tests_for(it):
    e = it["exp"]; out = []
    if e == "E3":
        out += [(f"t={c}", MAIN[c], c == it["cond"]) for c in CONDITIONS]
        if it["cond"] == "M4_gold": out += [(t, cfg, False) for t, cfg in TS.items()]
        if it["cond"] == "M3_verified": out += [(f"t=M3_{pol}", side("M3", "M3", policy=pol), False) for pol, same in M3_POLICY_TESTS.items() if same]
    elif e in ("X3", "X7", "X8"): out.append(("t=M4_gold", MAIN["M4_gold"], False))
    else: out.append(("t=own", it["cfg"], False))
    return out
def item_files(it):
    fs = [RUNS8 / f"{it['name']}.json", RUNS8 / f"{it['name']}.pt"] + [EVALS / f"{it['name']}__{tag}__{k}.npz" for tag, _, _ in tests_for(it) for k in it.get("eval_sets", TEST_DATASETS)]
    return fs + ([EVALS / f"{it['name']}__legacy.json"] if it["exp"] == "E3" else [])
def item_done(it): return all(f.exists() for f in item_files(it))
def run_item(it):
    train_run(it["name"], it["cfg"], it["seed"], train_sets=it.get("train_sets"), canon_maps=it.get("canon_maps"), proto_text=it.get("proto_text"))
    for tag, tcfg, fs in tests_for(it):
        for k in it.get("eval_sets", TEST_DATASETS): eval_ci(it["name"], k, tcfg, tag, it["seed"], fewshot=fs)
    if it["exp"] == "E3": eval_legacy(it["name"], it["cfg"], it["seed"])
T_START = time.time()
def run_plan(tier):
    todo = [it for it in sorted(PLAN, key=lambda d: (d["tier"], d["seed"], d["order"])) if it["tier"] == tier]
    left = [it for it in todo if not item_done(it)]; print(f"tier {tier}: {len(todo)} runs planned, {len(todo) - len(left)} finished, {len(left)} to do")
    for n, it in enumerate(left):
        if STOP_AFTER_HOURS and (time.time() - T_START) / 3600 > STOP_AFTER_HOURS: print("STOP_AFTER_HOURS reached: stopping cleanly; run all again to continue"); return False
        t0 = time.time(); run_item(it); print(f"  [{n + 1}/{len(left)}] {it['name']}  {(time.time() - t0) / 60:.1f} min")
    return True
def status():
    df = pd.DataFrame([dict(tier=it["tier"], experiment=it["exp"], run=it["name"], done=item_done(it)) for it in PLAN])
    return df.groupby(["tier", "experiment"]).done.agg(runs="size", finished="sum").reset_index()
print(status().to_string(index=False))

# %% [markdown]
# ### 12.0 Pre-flight check: earlier runs on Drive, pre-registration, runs still to train
#
# Stops before any training if the 57 runs of tiers 1-2 are not found (wrong `WORK_DIR`, Drive not mounted),
# or if the pre-registration file is missing. Nothing is trained in this cell.

# %%
_st = status(); _old = _st[_st.tier < 3]
_done12, _all12 = int(_old.finished.sum()), int(_old.runs.sum())
print(f"tiers 1-2: {_done12} of {_all12} runs found complete in {RUNS8}")
if MODE == "FULL" and _done12 == 0 and not ALLOW_RETRAIN_ALL:
    raise RuntimeError("No finished tier-1/2 run was found. Check that Google Drive is mounted and that WORK_DIR is the folder "
                       "of the earlier revision run (it must contain revision/runs/R8_E3_M0_none_s0.json and .pt). "
                       "Set ALLOW_RETRAIN_ALL = True only to retrain everything on purpose.")
if MODE == "FULL" and 0 < _done12 < _all12:
    print(f"NOTE: {_all12 - _done12} tier-1/2 runs are incomplete and will be finished first.")
if RUN_TIER3:
    if not PREREG.exists(): raise RuntimeError("revision/prereg.json is missing: the X14 margin must be fixed before outer-fold runs.")
    _pr = jload(PREREG)
    print(f"pre-registration written {_pr['written']}; margin ±{_pr['equivalence_margin_points']} points; "
          f"outer-fold runs finished when it was written: {_pr['outer_fold_runs_finished_at_writing']}")
    if float(_pr["equivalence_margin_points"]) != float(EQUIV_MARGIN_PTS):
        print("NOTE: EQUIV_MARGIN_PTS differs from prereg.json; the X14 analysis uses the pre-registered margin.")
    if list(_pr["conditions"]) != list(X14_CONDS) or [int(s) for s in _pr["seeds"]] != list(X14_SEEDS):
        raise RuntimeError("X14_CONDS or X14_SEEDS differ from the pre-registered design in prereg.json; restore them.")
_left = [it for it in sorted(PLAN, key=lambda d: (d["tier"], d["seed"], d["order"]))
         if not item_done(it) and ((it["tier"] == 1 and RUN_TIER1) or (it["tier"] == 2 and RUN_TIER2) or (it["tier"] == 3 and RUN_TIER3))]
print(f"runs still to train or evaluate: {len(_left)}")
for it in _left: print(f"  tier {it['tier']}  {it['exp']:<4} {it['name']}")

# %% [markdown]
# ### 12.1 Tier 1: E3 with checkpoints, X3, X4, X7 (and the inference-only X1, X2, X9)

# %%
if RUN_TIER1: run_plan(1)

# %% [markdown]
# ### 12.2 Tier 2: X5 second extractor, X8 realistic label errors

# %%
if RUN_TIER2: run_plan(2)

# %% [markdown]
# ### 12.3 Tier 3: X14 dataset-level outer folds (optional; read Section 11 first)

# %%
if RUN_TIER3: run_plan(3)

# %% [markdown]
# ## 13. Results
#
# The cells below summarise whatever is finished. Dataset-level statistics treat the held-out **dataset** as the
# unit: effects are averaged over seeds within a dataset first. With four datasets an exact sign-flip test cannot
# fall below p = 0.125, so these tables report effect sizes, the number of datasets with a positive effect and
# leave-one-dataset-out ranges; p-values are descriptive.

# %%
def load_pred(name, tag, key):
    f = EVALS / f"{name}__{tag}__{key}.npz"
    return np.load(f, allow_pickle=False)["pred"] if f.exists() else None
def load_meta(name, tag, key):
    f = EVALS / f"{name}__{tag}__{key}.npz"
    return json.loads(str(np.load(f, allow_pickle=False)["meta"])) if f.exists() else None
def score_configs(configs, keys=None, seeds=None):
    """configs: {label: (run-name pattern with {seed}, tag)}. Every config is scored on the intervals that ALL listed configs can process."""
    rows = []
    for key in (keys or TEST_DATASETS):
        yi = CI[key]["yi"]
        for seed in (seeds or SEEDS):
            P = {lab: load_pred(fmt.format(seed=seed), tag, key) for lab, (fmt, tag) in configs.items()}; P = {l: p for l, p in P.items() if p is not None}
            if not P: continue
            com = np.all([p >= 0 for p in P.values()], 0)
            for lab, p in P.items():
                rows.append(dict(config=lab, dataset=key, seed=seed, acc=100 * np.mean(p[com] == yi[com]) if com.any() else np.nan,
                                 f1=100 * f1_score(yi[com], p[com], average="macro") if com.any() else np.nan, acc_unprocessable_as_error=100 * np.mean(p == yi),
                                 processable_pct=100 * np.mean(p >= 0), n_scored=int(com.sum()), n_intervals=len(yi), configs_compared=len(P)))
    return pd.DataFrame(rows)
def tost_p(d, margin):
    d = np.asarray(d, float)
    if len(d) < 3 or np.std(d, ddof=1) == 0: return np.nan
    return float(max(spstats.ttest_1samp(d, -margin, alternative="greater").pvalue, spstats.ttest_1samp(d, margin, alternative="less").pvalue))
def exact_signflip(d):
    d = np.asarray(d, float); obs = abs(d.mean())
    return float(np.mean([abs(np.mean(d * np.array(s))) >= obs - 1e-12 for s in itertools.product([-1, 1], repeat=len(d))])) if 1 < len(d) <= 16 else np.nan
def compare(df, a, b, metric="acc", margin=None):
    """Dataset-level comparison a - b (seed-averaged within dataset), with leave-one-dataset-out range."""
    if df is None or not len(df) or a not in set(df.config) or b not in set(df.config): return None
    P = df.pivot_table(index=["dataset", "seed"], columns="config", values=metric); d = (P[a] - P[b]).dropna()
    if not len(d): return None
    dd = d.groupby(level="dataset").mean(); n = len(dd)
    out = dict(comparison=f"{a} − {b}", metric=metric, mean=float(dd.mean()), n_datasets=n, n_positive=int((dd > 0).sum()), **{f"d[{k}]": float(v) for k, v in dd.items()})
    if n >= 2: lodo = [float(dd.drop(k).mean()) for k in dd.index]; out.update(lodo_min=min(lodo), lodo_max=max(lodo))
    if n >= 3 and dd.std(ddof=1) > 0:
        lo, hi = spstats.t.interval(0.95, n - 1, loc=dd.mean(), scale=spstats.sem(dd)); out.update(t_ci_lo=float(lo), t_ci_hi=float(hi), p_t=float(spstats.ttest_1samp(dd, 0).pvalue))
    out.update(p_exact_signflip=exact_signflip(dd.values), pairs=len(d), pairs_mean=float(d.mean()))
    if len(d) >= 3: lo, hi = np.percentile(d.values[np.random.default_rng(0).integers(0, len(d), (10000, len(d)))].mean(1), [2.5, 97.5]); out.update(pairs_boot_lo=float(lo), pairs_boot_hi=float(hi))
    if margin: out.update(equivalence_margin=margin, tost_p_dataset_level=tost_p(dd.values, margin))
    return out
def comparisons(df, pairs, metrics=("acc", "f1"), margin=None):
    return pd.DataFrame([r for a, b in pairs for m in metrics for r in [compare(df, a, b, m, margin)] if r])
def wide(df, metric="acc"):
    if df is None or not len(df): return pd.DataFrame()
    w = df.groupby(["config", "dataset"])[metric].mean().unstack(); w["MEAN"] = w.mean(1); return w.reset_index()
RESULTS = {}
def report(name, df, show=True):
    if df is None or not len(df): print(f"[{name}] nothing finished yet"); return df
    save8(df, name); RESULTS[name] = df
    if show: print(df.round(2).to_string(index=False)); print()
    return df
E3N = "R8_E3_{c}_s{{seed}}"
print(status().to_string(index=False))

# %% [markdown]
# ### 13.0 Dataset-level re-analysis of the submitted E3 and E4 runs (R1.3, R2.RC1)
#
# Uses the per-run files of the submitted study (`WORK_DIR/results/E3_runs.csv`, `E4_runs.csv`), unchanged.

# %%
_o3, _o4 = WORK / "results" / "E3_runs.csv", WORK / "results" / "E4_runs.csv"
if _o3.exists() and MODE == "FULL":
    O3 = pd.read_csv(_o3); S_OLD = O3.assign(config=O3.condition, acc=O3.zeroshot_acc * 100, f1=O3.zeroshot_f1 * 100)[["config", "dataset", "seed", "acc", "f1"]]
    report("SUB_E3_dataset_level", comparisons(S_OLD, [("M4_gold", "M0_none"), ("M3_verified", "M0_none"), ("M3_verified", "M2_extracted"), ("M4_gold", "M3_verified"),
                                                       ("M1_generic", "M0_none"), ("M2_extracted", "M0_none")], margin=EQUIV_MARGIN_PTS))
    if _o4.exists():
        O4 = pd.read_csv(_o4); O4 = O4.assign(config=O4.defect + "@" + (O4.severity * 100).astype(int).astype(str), acc=O4.zeroshot_acc * 100, f1=O4.zeroshot_f1 * 100)[["config", "dataset", "seed", "acc", "f1"]]
        S4 = pd.concat([S_OLD[S_OLD.config == "M4_gold"], O4], ignore_index=True)
        report("SUB_E4_dataset_level_costs", comparisons(S4, [("M4_gold", f"{d}@{s}") for d in ("label", "unit", "axis", "rate", "placement") for s in (25, 50, 100)]))
else: print("[13.0] submitted per-run files not found in WORK_DIR/results (or SMOKE mode): skipped")

# %% [markdown]
# ### 13.1 X1 and E3-R: the five conditions on common intervals; reproduction of the submitted protocol

# %%
S_E3 = score_configs({c: (E3N.format(c=c), f"t={c}") for c in CONDITIONS})
report("X1_conditions_common_intervals_rows", S_E3, show=False)
report("X1_conditions_accuracy", wide(S_E3, "acc")); report("X1_conditions_macroF1", wide(S_E3, "f1"))
if len(S_E3): report("X1_processable_intervals_pct", S_E3.groupby(["config", "dataset"])[["processable_pct", "n_scored", "n_intervals"]].mean().reset_index())
E3_PAIRS = [("M4_gold", "M0_none"), ("M3_verified", "M0_none"), ("M3_verified", "M2_extracted"), ("M4_gold", "M3_verified"), ("M1_generic", "M0_none"), ("M2_extracted", "M0_none")]
report("X1_dataset_level_comparisons", comparisons(S_E3, E3_PAIRS, margin=EQUIV_MARGIN_PTS))
def per_class_recall(configs, keys=None):
    rows = []
    for lab, (fmt, tag) in configs.items():
        for k in (keys or TEST_DATASETS):
            for seed in SEEDS:
                p = load_pred(fmt.format(seed=seed), tag, k)
                if p is None: continue
                yi = CI[k]["yi"]
                for ci_, name in enumerate(CI[k]["labels"]):
                    m = (yi == ci_) & (p >= 0)
                    if m.any(): rows.append(dict(config=lab, dataset=k, seed=seed, raw_label=name, recall=100 * np.mean(p[m] == ci_), n=int(m.sum())))
    return pd.DataFrame(rows).groupby(["dataset", "raw_label", "config"]).recall.mean().unstack().reset_index() if rows else pd.DataFrame()
report("X1_per_class_recall", per_class_recall({c: (E3N.format(c=c), f"t={c}") for c in CONDITIONS}), show=False)
# reproduction check: the submitted protocol on the retrained models vs the submitted results (if the October CSV is in WORK_DIR)
rows = []
for seed in SEEDS:
    for c in CONDITIONS:
        f = EVALS / f"R8_E3_{c}_s{seed}__legacy.json"
        if f.exists(): rows += [dict(condition=c, seed=seed, dataset=k, **v) for k, v in jload(f).items()]
LEG = pd.DataFrame(rows); report("E3R_submitted_protocol_retrained_rows", LEG, show=False)
old = WORK / "results" / "E3_runs.csv"
if len(LEG):
    cols = [c for c in ("zeroshot_acc", "zeroshot_f1", "fewshot1_acc", "fewshot10_acc") if c in LEG]
    rep = (LEG.groupby("condition")[cols].mean() * 100).add_suffix("_retrained")
    if old.exists():
        O = pd.read_csv(old); rep = rep.join((O.groupby("condition")[cols].mean() * 100).add_suffix("_submitted"))
        pd_ = (LEG.groupby(["condition", "dataset"]).zeroshot_acc.mean() - O.groupby(["condition", "dataset"]).zeroshot_acc.mean()) * 100
        report("E3R_reproduction_by_dataset", pd_.rename("retrained_minus_submitted_points").reset_index())
    report("E3R_reproduction_check", rep.reindex(CONDITIONS).reset_index())

# %% [markdown]
# ### 13.2 X2: training-side versus target-side metadata

# %%
S_MAT = score_configs({f"{a}->{b}": (E3N.format(c=a), f"t={b}") for a in CONDITIONS for b in CONDITIONS})
if len(S_MAT):
    S_MAT[["train", "test"]] = S_MAT.config.str.split("->", expand=True)
    report("X2_train_x_test_rows", S_MAT, show=False)
    report("X2_train_x_test_accuracy_mean", S_MAT.groupby(["dataset", "train", "test"]).acc.mean().groupby(["train", "test"]).mean().unstack().reindex(index=CONDITIONS, columns=CONDITIONS).reset_index())
    report("X2_train_x_test_accuracy_by_dataset", S_MAT.groupby(["dataset", "train", "test"]).acc.mean().unstack().reset_index(), show=False)
    rows = []
    for lo, hi in (("M0_none", "M4_gold"), ("M0_none", "M3_verified"), ("M2_extracted", "M3_verified"), ("M1_generic", "M4_gold")):
        for eff, a in (("both sides", f"{hi}->{hi}"), ("target side only", f"{lo}->{hi}"), ("training side only", f"{hi}->{lo}")):
            r = compare(S_MAT, a, f"{lo}->{lo}")
            if r: rows.append(dict(change=f"{lo} to {hi}", applied_to=eff, **{k: v for k, v in r.items() if k != "comparison"}))
    report("X2_training_vs_target_side_effects", pd.DataFrame(rows))
# target-side single-factor changes on gold-trained models
S_TS = score_configs({"gold (reference)": (E3N.format(c="M4_gold"), "t=M4_gold"), **{t: (E3N.format(c="M4_gold"), t) for t in TS}})
if len(S_TS):
    report("X2_target_side_rows", S_TS, show=False); report("X2_target_side_accuracy", wide(S_TS))
    tsc = comparisons(S_TS, [("gold (reference)", t) for t in TS])
    if len(tsc):
        for t, cfg in TS.items():      # mark cells where the change does not alter the inputs of a dataset
            for k in TEST_DATASETS:
                if cfg_sig(k, cfg) == cfg_sig(k, MAIN["M4_gold"]) and f"d[{k}]" in tsc: tsc.loc[tsc.comparison == f"gold (reference) − {t}", f"d[{k}]"] = np.nan
        report("X2_target_side_costs_dataset_level", tsc)

# %% [markdown]
# ### 13.3 X3 and X4: unit scale versus unit text; physical normalisation versus channel text

# %%
REF = {"gold (reference)": (E3N.format(c="M4_gold"), "t=M4_gold")}
X3ARMS = {"unit scale only (training side)": "R8_X3_unit-scale-only_s{seed}", "unit text only (training side)": "R8_X3_unit-text-only_s{seed}", "unit scale + text (training side)": "R8_X3_unit-scale+text_s{seed}"}
S_X3 = score_configs({**REF, **{k: (v, "t=M4_gold") for k, v in X3ARMS.items()}})
report("X3_training_side_rows", S_X3, show=False); report("X3_training_side_accuracy", wide(S_X3))
report("X3_training_side_costs", comparisons(S_X3, [("gold (reference)", c) for c in X3ARMS]))
old4 = WORK / "results" / "E4_runs.csv"
if old4.exists() and (WORK / "results" / "E3_runs.csv").exists():
    O4 = pd.read_csv(old4); O3 = pd.read_csv(WORK / "results" / "E3_runs.csv"); b = O3[O3.condition == "M4_gold"].groupby("dataset").zeroshot_acc.mean()
    u = O4[(O4.defect == "unit") & (O4.severity == 1.0)].groupby("dataset").zeroshot_acc.mean()
    report("X3_submitted_scale_only_cost_reference", ((b - u) * 100).rename("cost_points_submitted_protocol").reset_index())
FACT = {"default phys + generic text (M1)": (E3N.format(c="M1_generic"), "t=M1_generic"), "gold phys + generic text": ("R8_X4_gold-phys_generic-text_s{seed}", "t=own"),
        "default phys + gold text": ("R8_X4_default-phys_gold-text_s{seed}", "t=own"), "gold phys + gold text (M4)": (E3N.format(c="M4_gold"), "t=M4_gold"),
        "probe phys + generic text": ("R8_X4_probe-phys_generic-text_s{seed}", "t=own"), "no metadata (M0)": (E3N.format(c="M0_none"), "t=M0_none"),
        "verified (M3)": (E3N.format(c="M3_verified"), "t=M3_verified")}
S_X4 = score_configs(FACT); report("X4_factorial_rows", S_X4, show=False); report("X4_factorial_accuracy", wide(S_X4)); report("X4_factorial_macroF1", wide(S_X4, "f1"), show=False)
report("X4_factorial_effects", comparisons(S_X4, [("gold phys + generic text", "default phys + generic text (M1)"), ("gold phys + gold text (M4)", "default phys + gold text"),
        ("default phys + gold text", "default phys + generic text (M1)"), ("gold phys + gold text (M4)", "gold phys + generic text"),
        ("probe phys + generic text", "default phys + generic text (M1)"), ("verified (M3)", "probe phys + generic text"), ("gold phys + gold text (M4)", "probe phys + generic text")]))

# %% [markdown]
# ### 13.4 X5: second extractor; M3 under the review and physics policies

# %%
S_X5 = score_configs({"M2 submitted extractor": (E3N.format(c="M2_extracted"), "t=M2_extracted"), "M3 submitted extractor": (E3N.format(c="M3_verified"), "t=M3_verified"),
                      "M2 second extractor": ("R8_X5_second_M2_s{seed}", "t=own"), "M3 second extractor": ("R8_X5_second_M3_s{seed}", "t=own"),
                      "M3 review policy": (E3N.format(c="M3_verified"), "t=M3_review"), "M3 physics policy": (E3N.format(c="M3_verified"), "t=M3_physics"),
                      "M4 gold": (E3N.format(c="M4_gold"), "t=M4_gold")})
report("X5_rows", S_X5, show=False); report("X5_accuracy", wide(S_X5)); report("X5_macroF1", wide(S_X5, "f1"), show=False)
report("X5_comparisons", comparisons(S_X5, [("M3 second extractor", "M2 second extractor"), ("M3 second extractor", "M3 submitted extractor"), ("M4 gold", "M3 second extractor"),
                                            ("M3 review policy", "M3 submitted extractor"), ("M3 physics policy", "M3 submitted extractor"), ("M4 gold", "M3 review policy")], margin=EQUIV_MARGIN_PTS))
print("second extractor:", SECOND)

# %% [markdown]
# ### 13.5 X7 and X8: automatic label mappings and realistic label errors, measured downstream

# %%
LAB = {**REF, "embedding mapping": ("R8_X7_map-embedding_s{seed}", "t=M4_gold"), "constrained-LLM mapping": ("R8_X7_map-llm_s{seed}", "t=M4_gold"),
       f"embedding + review of {int(REVIEW_BUDGET * 100)} %": ("R8_X7_map-embedding-reviewed_s{seed}", "t=M4_gold"),
       "transitions mapped to postures": ("R8_X8_transition-to-posture_s{seed}", "t=M4_gold"), "over-broad categories": ("R8_X8_over-broad_s{seed}", "t=M4_gold"),
       "nearest-class prototype text": ("R8_X8_nearest-class-text_s{seed}", "t=M4_gold")}
S_LAB = score_configs(LAB); report("X7_X8_rows", S_LAB, show=False); report("X7_X8_accuracy", wide(S_LAB)); report("X7_X8_macroF1", wide(S_LAB, "f1"))
report("X7_X8_costs_vs_expert_mapping", comparisons(S_LAB, [("gold (reference)", c) for c in LAB if c != "gold (reference)"]))
# per-class recall on the held-out datasets (which classes pay for a mapping error)
report("X7_X8_per_class_recall", per_class_recall(LAB), show=False)

# %% [markdown]
# ### 13.6 X9: few-shot adaptation without shared samples

# %%
rows = []
for c in CONDITIONS:
    for seed in SEEDS:
        for k in TEST_DATASETS:
            m = load_meta(f"R8_E3_{c}_s{seed}", f"t={c}", k)
            for key, v in ((m or {}).get("fewshot") or {}).items():
                proto, frac = key.split("@"); rows.append(dict(config=c, dataset=k, seed=seed, protocol=proto, labelled_pct=int(frac), acc=100 * v["acc"], f1=100 * v["f1"], n_train=v["n_train"], n_test=v["n_test"]))
        f = EVALS / f"R8_E3_{c}_s{seed}__legacy.json"
        if f.exists():
            for k, v in jload(f).items():
                for fr in (1, 10):
                    if f"fewshot{fr}_acc" in v: rows.append(dict(config=c, dataset=k, seed=seed, protocol="submitted_overlapping_windows", labelled_pct=fr, acc=100 * v[f"fewshot{fr}_acc"], f1=100 * v[f"fewshot{fr}_f1"]))
FS = pd.DataFrame(rows); report("X9_fewshot_rows", FS, show=False)
if len(FS):
    report("X9_fewshot_accuracy_mean", FS.groupby(["protocol", "labelled_pct", "dataset", "config"]).acc.mean().groupby(["protocol", "labelled_pct", "config"]).mean().unstack().reindex(columns=CONDITIONS).reset_index())
    report("X9_fewshot_macroF1_mean", FS.groupby(["protocol", "labelled_pct", "dataset", "config"]).f1.mean().groupby(["protocol", "labelled_pct", "config"]).mean().unstack().reindex(columns=CONDITIONS).reset_index(), show=False)
    report("X9_fewshot_by_dataset", FS.groupby(["protocol", "labelled_pct", "dataset", "config"])[["acc", "f1"]].mean().reset_index(), show=False)
    out = []
    for (proto, fr), g in FS.groupby(["protocol", "labelled_pct"]):
        for a, b in (("M4_gold", "M0_none"), ("M4_gold", "M3_verified"), ("M3_verified", "M2_extracted")):
            r = compare(g, a, b)
            if r: out.append(dict(protocol=proto, labelled_pct=fr, **r))
    report("X9_fewshot_dataset_level_comparisons", pd.DataFrame(out))

# %% [markdown]
# ### 13.7 X14: dataset-level outer folds (confirmatory, margin fixed in Section 11)

# %%
rows = []
for it in PLAN:
    if it["exp"] != "X14": continue
    p = load_pred(it["name"], "t=own", it["fold"])
    if p is not None: rows.append(dict(name=it["name"], config=it["cond"], dataset=it["fold"], seed=it["seed"], pred=p))
if rows:
    out = []
    for (k, seed), g in pd.DataFrame(rows).groupby(["dataset", "seed"]):
        com = np.all([p >= 0 for p in g.pred], 0); yi = CI[k]["yi"]
        for r in g.itertuples(): out.append(dict(config=r.config, dataset=k, seed=seed, acc=100 * np.mean(r.pred[com] == yi[com]), f1=100 * f1_score(yi[com], r.pred[com], average="macro"), n_scored=int(com.sum())))
    S_LODO = pd.DataFrame(out); report("X14_outer_fold_rows", S_LODO, show=False); report("X14_outer_fold_accuracy", wide(S_LODO))
    if len(X14_CONDS) >= 2 and {"M4_gold", "M3_verified"} <= set(S_LODO.config):
        r = comparisons(S_LODO, [("M4_gold", "M3_verified")], margin=float(jload(PREREG)["equivalence_margin_points"])); r["folds_finished"] = S_LODO.dataset.nunique(); report("X14_confirmatory_equivalence", r)
else: print("[X14] no outer fold finished (RUN_TIER3 is", RUN_TIER3, ")")

# %% [markdown]
# ## 14. Export
#
# Writes `REVISION_RESULTS.md` and `M2M_revision_assets.zip` (tables, per-interval predictions, run logs, label
# mappings, new extraction records, pre-specification). Send the zip back; model checkpoints are not included.

# %%
ct = pd.DataFrame([dict(dataset=s[0], acc_unit=s[1], gyro_unit=s[2], rate=s[3], session_rate=s[4], compile_seconds=t) for s, t in COMPILE_TIMES.items()])
if len(ct): save8(ct, "X12_compile_time_training_windows")
tr = pd.DataFrame([dict(run=f.stem, minutes=jload(f).get("minutes"), train_windows=jload(f).get("n_train_windows"), classes=jload(f).get("n_classes")) for f in sorted(RUNS8.glob("R8_*.json"))])
if len(tr): save8(tr, "X12_training_time_per_run")
st_ = status(); save8(st_, "STATUS")
md = [f"# M2M revision results ({MODE} mode, {time.strftime('%Y-%m-%d %H:%M')})", "", "## Status of training runs", "", st_.to_markdown(index=False), ""]
for name in sorted(p.stem for p in TABLES8.glob("*.csv")):
    df = pd.read_csv(TABLES8 / f"{name}.csv")
    if name.endswith("_rows") or len(df) > 60 or name == "STATUS": continue
    md += [f"## {name}", "", df.round(3).to_markdown(index=False), ""]
(R8 / "REVISION_RESULTS.md").write_text("\n".join(md))
zip_path = WORK / f"M2M_revision_assets_{MODE}.zip"
with zipfile.ZipFile(zip_path, "w", zipfile.ZIP_DEFLATED) as zf:
    for sub, pat in ((TABLES8, "*.csv"), (TABLES8, "*.json"), (EVALS, "*.npz"), (EVALS, "*.json"), (RUNS8, "*.json"), (CI_DIR, "*.npz"), (R8, "*.json"), (R8, "*.md"), (ANN2, "*")):
        for f in sub.glob(pat):
            if f.is_file(): zf.write(f, str(f.relative_to(WORK)))
    for f in (WORK / "tables").glob("X6_*"): zf.write(f, f"tables/{f.name}")
    for f in (WORK / "tables").glob("T[1-4]_*.csv"): zf.write(f, f"tables/{f.name}")
    for f in (WORK / "extracted").glob("*.json"):
        if any(f"__{v}__" in f.name for v in X6_VARIANTS): zf.write(f, f"extracted/{f.name}")
    for f in (WORK / "audit").glob("*.csv"): zf.write(f, f"audit/{f.name}")
    if (WORK / "runs" / "manifest.jsonl").exists(): zf.write(WORK / "runs" / "manifest.jsonl", "runs/manifest.jsonl")
print("Revision assets:", zip_path, f"({zip_path.stat().st_size / 1e6:.1f} MB)"); print(status().to_string(index=False))
if IN_COLAB and MODE == "FULL":
    from google.colab import files; files.download(str(zip_path))
