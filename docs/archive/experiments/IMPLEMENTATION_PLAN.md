# Implementation Plan — 1D Detection & Segmentation Benchmark

> Historical note: this implementation plan predates the current Codex
> instruction layout. References to `.claude/rules/*` are retained as migration
> history; current conventions live in `AGENTS.md` and `.agents/skills/`.


> Roadmap pour entraîner et comparer les **8 architectures** de
> `detection_segmentation.md` sur le dataset YOLO 1D produit par
> `generate_yolo_dataset.py`. L'objectif est double :
>
> 1. **Détection YOLO-like** (intervalle + classe) avec FCN, 1D ResNet, InceptionTime, TCN
> 2. **Segmentation dense** (label par échantillon) avec PhaseNet (1D U-Net), ECG-DelNet, ED-TCN, MS-TCN++
>
> La plan est rédigé pour **minimiser la duplication** avec `../P0/` : on réutilise
> `training_utils.py` et quelques backbones, tout en ajoutant ce qui manque
> (tête de détection 1D, conversion mask, pertes, décodage d'intervalles).

---

## 0. État des lieux : ce qui existe déjà

> Note audit dataset, 2026-05-06 : `removed legacy single-segment dataset/` est maintenant un
> artefact legacy lisible mais non canonique. Pour les nouveaux runs
> single-segment, préférer `P1/yolo_dataset_v3/`. Voir `DATASET_STATUS.md` pour
> les statuts de confiance et les règles de reporting.

| Composant | Source | Réutilisable tel quel ? |
|---|---|---|
| Dataset 1D YOLO (train/val/test, labels intervalles) | `P1/yolo_dataset_v3/` | Oui, source single-segment recommandée. Produit par `generate_yolo_dataset.py` avec métadonnées et audit tracking. |
| Dataset 1D YOLO historique | `removed legacy single-segment dataset/` | Legacy seulement. Lisible, mais counts YAML obsolètes et provenance incomplète. |
| Profilage modèle (params, MACs, latency, RAM, size) | `P0/training_utils.py` → `compute_model_macs`, `measure_inference_latency`, `measure_peak_ram`, `measure_model_size` | Oui. Agnostique de la tâche. |
| Boucle d'entraînement + W&B | `P0/training_utils.py` → `run_training_loop`, `run_post_testing` | Partiellement. Conçue pour classification — à adapter : loss custom, métriques détection, pas de confusion matrix directe. |
| Optimiser/Scheduler factory + CLI commun | `P0/training_utils.py` → `create_optimizer`, `create_scheduler`, `add_common_training_args` | Oui. Réutilisable directement. |
| Backbones `ResNet1D`, `InceptionTime1D` | `P0/models/resnet1d.py`, `P0/models/inception1d.py` | Partiellement. Têtes de classification (Linear → num_classes). À wrapper pour exposer l'étage *feature map* (pré-GAP). |
| Backbones `FCN`, `TCN`, `PhaseNet`, `ECG-DelNet`, `ED-TCN`, `MS-TCN++` | — | Absents. À implémenter (ou importer depuis `tsai` / repos officiels). |
| Conventions W&B (`train/loss`, `val/accuracy`, `test_*/*`, `noise_ood/*`) | `P1/.claude/rules/metrics-conventions.md` | MANDATORY, à respecter dans tous les runs. |

**Points durs** :
- Les 4 modèles de détection de la liste sont des architectures **de classification** à l'origine. Il n'existe pas de "1D YOLO" clé-en-main. Il faut donc construire une **tête de détection 1D** et la brancher sur chaque backbone — exactement comme YOLOv1 branche sa tête sur un backbone conv image. Ce head sera le seul composant partagé entre les 4 détecteurs.
- Le dataset contient des signaux de **16 384 échantillons**. Beaucoup plus long que les 2500 de P0 → attention aux MACs et à la mémoire pour les modèles denses (MS-TCN++ notamment).

---

## 1. Architecture générale du code

```
P1/
├── yolo_dataset/                  # généré par generate_yolo_dataset.py
├── detseg/                        # nouveau package
│   ├── __init__.py
│   ├── data/
│   │   ├── __init__.py
│   │   ├── yolo_dataset.py        # YoloSignalDataset (intervalles)
│   │   ├── seg_dataset.py         # SegmentationDataset (masques)
│   │   └── transforms.py          # augmentations runtime (bruit, gain)
│   ├── models/
│   │   ├── __init__.py            # factory create_detector / create_segmenter
│   │   ├── backbones/             # feature extractors partagés
│   │   │   ├── fcn1d.py
│   │   │   ├── resnet1d_backbone.py    # wraps P0/models/resnet1d.py
│   │   │   ├── inception1d_backbone.py # wraps P0/models/inception1d.py
│   │   │   └── tcn1d.py
│   │   ├── detectors/
│   │   │   ├── yolo_head.py       # tête 1D YOLO anchor-free
│   │   │   └── detector.py        # Backbone + YoloHead1D
│   │   └── segmenters/
│   │       ├── phasenet.py        # 1D U-Net style
│   │       ├── ecg_delnet.py      # 1D U-Net configurable
│   │       ├── ed_tcn.py          # encoder-decoder TCN
│   │       └── ms_tcn.py          # multi-stage TCN
│   ├── losses/
│   │   ├── __init__.py
│   │   ├── yolo1d_loss.py         # obj + cls + IoU 1D
│   │   └── seg_loss.py            # CE + Dice
│   ├── metrics/
│   │   ├── __init__.py
│   │   ├── decode.py              # logits → intervalles, NMS 1D
│   │   ├── map1d.py               # mAP@IoU1D sur intervalles
│   │   ├── seg_metrics.py         # IoU par classe, Dice, boundary-F1
│   │   └── ood.py                 # MSP / Energy sur signaux noise
│   ├── train_detection.py         # entry point (réutilise training_utils)
│   ├── train_segmentation.py      # entry point (idem)
│   └── run_all.py                 # orchestration tous modèles × seeds
└── IMPLEMENTATION_PLAN.md         # ce fichier
```

**Pas de monorepo** : on reste dans P1. Les imports P0 se font via `sys.path` :
```python
import sys, pathlib
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[2] / "P0"))
from training_utils import compute_model_macs, measure_inference_latency, ...
```

---

## 2. Phase 1 — Infrastructure commune

### 2.1 `detseg/data/yolo_dataset.py`

**Fonction** : charger `yolo_dataset/{split}/signals/*.npy` + labels `.txt`, retourner
`(signal, targets)` où `targets` est un tenseur `(K, 3)` : `[class_id, center, width]`
ou vide si fichier label vide (background).

**Points clés** :
- Pad variable → fixe ? Non : tous les signaux sont déjà 16384. On garde brut.
- Normalisation : `(x - mean) / (std + eps)` par signal (robust aux gains variables).
- Collate custom parce que les listes d'événements sont de taille variable : renvoyer `(B, 1, 16384)` pour les signaux et une liste `[tensor(K_i, 3)]` pour les cibles.
- Augmentations `train` seulement : amplitude ±15 %, bruit gaussien σ = 3–8 % std(x) — mêmes que dans `generate_yolo_dataset.py` pour rester cohérent avec ce qui est déjà embarqué.

### 2.2 `detseg/data/seg_dataset.py`

**Fonction** : même source `.npy`, mais renvoie `(signal, mask)` où `mask` est un tenseur
`(16384,)` avec valeurs :
- `0` = background
- `1` = événement classe 0 (2um)
- `2` = événement classe 1 (4um)
- `3` = événement classe 2 (10um)

**Conversion intervalle → masque** :
```python
mask = np.zeros(N, dtype=np.int64)
for cid, cn, wn in events:
    left = int(round((cn - wn/2) * N))
    right = int(round((cn + wn/2) * N))
    mask[max(0,left):min(N,right)] = cid + 1
```

**nc = 4** côté segmentation (background + 3 particules). Cohérent avec la convention
où le background est une classe du point de vue per-sample, mais **invisible** du point
de vue détection (où `nc = 3`).

### 2.3 `detseg/models/backbones/`

Chaque backbone retourne une **feature map** `(B, C, L')` où `L'` dépend du downsampling
interne. **Pas de GAP, pas de classifier** — c'est le rôle de la tête détection ou
segmentation de consommer cette feature map.

**Refactor minimal de P0** :
- `resnet1d_backbone.py` : import `ResNet1D` de P0, wrappe pour stopper après `layer4` (avant `avgpool`). Expose `out_channels = base_width * 8` et `stride = 32` (2 du stem × 2 du pool × 2³ des layers).
- `inception1d_backbone.py` : pareil, coupe avant le GAP.
- `fcn1d.py` : nouvelle impl. `Conv1d-BN-ReLU × 3` avec `ch = [128, 256, 128]`, `k = [8, 5, 3]`, `stride = 1`. Pas de downsampling, donc `stride total = 1`, `L' = L`. Paramètres : ~300 K.
- `tcn1d.py` : nouvelle impl. (ou `pip install pytorch-tcn`). Empile `n_layers` blocs dilatés (dilation = 2^i). Causal OU non-causal (on prend non-causal : pas de contrainte streaming ici). Expose `out_channels = num_channels[-1]`, `stride = 1`.

### 2.4 `detseg/models/detectors/yolo_head.py` — la pièce critique

**Design** : tête **anchor-free** YOLO-style sur une grille 1D.

Pour un backbone de stride `s`, la feature map est de taille `L/s`. Chaque cellule
prédit 3 valeurs :

| Canal | Signification | Activation |
|---|---|---|
| 1 canal | objectness logit | sigmoid |
| `nc = 3` canaux | logits classes | softmax (ou sigmoid multi-label) |
| 1 canal | offset `Δcx` (décalage par rapport au centre de cellule, en fraction) | sigmoid |
| 1 canal | `log(w)` (log-largeur en échantillons) | linéaire |

→ **6 canaux par cellule** (= `1 + nc + 2`). La tête elle-même est un simple
`Conv1d(C_backbone, 6, kernel_size=1)`. Minimaliste, ce qui correspond bien à
l'esprit du benchmark (backbone = nerf moteur, head = constant).

**Encodage du label** (dataset loader → tenseur cible) :
1. Pour chaque événement `(cid, cn, wn)`, calculer `center_abs = cn * L`.
2. Trouver la cellule `g = int(center_abs / s)`.
3. `Δcx_target = (center_abs - g * s) / s` ∈ [0, 1].
4. `log_w_target = log(wn * L)` (largeur en samples).
5. Mettre `obj_target[g] = 1`, `cls_target[g] = cid`, `Δcx_target[g]` et `log_w_target[g]`.

Les cellules sans événement ont `obj = 0` et sont ignorées pour cls/box lors du calcul
de la loss.

**Décodage (inférence)** :
1. `obj_prob = sigmoid(obj_logit)` ; seuil `τ = 0.3` → cellules candidates.
2. Pour chaque candidate : `center = (g + Δcx) * s`, `width = exp(log_w)`.
3. **NMS 1D** : trier par `obj_prob` desc, supprimer les boîtes dont l'IoU 1D avec une boîte déjà gardée est > 0.5.

### 2.5 `detseg/losses/yolo1d_loss.py`

```
L = λ_obj * BCE(obj_logit, obj_target)
  + λ_cls * CE(cls_logit[positive_cells], cls_target[positive_cells])
  + λ_box * (1 - IoU1D(pred_box[pos], gt_box[pos]))
```

Par défaut : `λ_obj = 1.0, λ_cls = 0.5, λ_box = 5.0` (inspiré de YOLOv1/v3).
`IoU 1D` est analytique : `inter / union` sur les intervalles.

Pas besoin de focal loss : le balancing fait au niveau dataset a déjà égalisé
les classes (voir `DETECTION_DESIGN.md §3`).

### 2.6 `detseg/losses/seg_loss.py`

`CrossEntropy + 0.5 * Dice` — Dice pour compenser le gros déséquilibre
background (≈80 % des samples) vs classes particules.

### 2.7 `detseg/metrics/map1d.py`

mAP@IoU1D pour {0.3, 0.5, 0.7}, par classe et mean. Implémentation minimaliste :
- Trier predictions par score.
- Par seuil IoU, calculer TP/FP cumulés, précision, rappel.
- AP = AUC de la courbe précision-rappel.
- mAP = moyenne des AP par classe.

### 2.8 `detseg/metrics/seg_metrics.py`

Métriques segmentation :
- **Pixel accuracy** global.
- **mIoU** (par classe + mean, en ignorant le background pour mean).
- **Dice par classe**.
- **Boundary-F1** (tolérance ±10 samples) : utile car on veut retrouver les frontières.

### 2.9 `detseg/metrics/ood.py`

Conforme à `metrics-conventions.md §noise_ood` :
- `auroc_msp`, `auroc_energy`, `fpr95_msp`, `fpr95_energy`.
- `avg_max_softmax_id`, `avg_max_softmax_noise`.
- `silhouette_score` en espace latent (features pré-head).
- Histogrammes MSP + Energy en `wandb.Image`.

Les signaux `noise_*.npy` du split `test` servent de set OOD. ID = signaux particules du même split.

---

## 3. Phase 2 — Détection (whole-signal avec tête YOLO 1D)

### 3.1 Ordre d'implémentation recommandé

**Start simple → scale up** :

1. **FCN + tête YOLO 1D** — architecture la plus simple, floor performance. **Plus de down-sampling = plus de cellules = meilleure localisation**, mais pas beaucoup de contexte. Bon baseline "minimaliste".
2. **1D ResNet + tête YOLO 1D** — ceiling des détecteurs "standard", stride 32, donc 16384/32 = 512 cellules. Capacité bien supérieure au FCN.
3. **InceptionTime + tête YOLO 1D** — teste l'hypothèse "features multi-échelle aident".
4. **TCN + tête YOLO 1D** — teste l'hypothèse "contexte long via dilations aide".

### 3.2 `detseg/train_detection.py`

Entry point CLI :
```bash
python -m detseg.train_detection \
    --backbone fcn1d \
    --data-dir yolo_dataset_v3 \
    --epochs 100 \
    --batch-size 32 \
    --lr 1e-3 \
    --optimizer adamw \
    --scheduler cosine \
    --seed 42 \
    --wandb-offline
```

**Réutilise directement** de `P0/training_utils.py` :
- `add_common_training_args(parser)` (tous les flags standard).
- `create_optimizer(model, args)`, `create_scheduler(optimizer, args)`.
- `compute_model_macs(model, (1, 1, 16384), device)`.
- `measure_inference_latency`, `measure_peak_ram`, `measure_model_size`.

**Boucle custom** (pas `run_training_loop` de P0, trop couplée à la classification).
Pseudo-code :

```
for epoch in range(args.epochs):
    set model to training mode
    for signals, targets in train_loader:
        logits = model(signals)                 # shape (B, 6, L')
        loss, parts = yolo1d_loss(logits, targets, stride=backbone.stride)
        backward + optimizer step

    set model to inference mode
    accumulate preds for val_loader
    compute map50 via decode + compute_map1d

    wandb.log({
        "epoch": epoch,
        "train/loss": train_loss,
        "val/loss": val_loss,
        "val/mAP@0.5": map50,
        "val/accuracy": map50,    # alias pour compat convention
        ...
    })
```

**Post-test** (après best checkpoint chargé) :
- `test/mAP@0.3`, `test/mAP@0.5`, `test/mAP@0.7`, `test/mAP_mean`
- `test/precision`, `test/recall`, `test/f1`
- `test/per_class_AP` (Table W&B)
- `test/confusion_matrix` (par cellule : obj vs cible, pour sanity check)
- `noise_ood/*` via `detseg.metrics.ood`
- Efficience : `inference_latency_median_ms`, `model_macs`, `model_size_mb`, `peak_ram_mb`

### 3.3 Décisions de design importantes

| Sujet | Décision | Raison |
|---|---|---|
| **Anchor-free ou anchor-based ?** | Anchor-free (centerness + width directement) | Les largeurs d'événements sont continues et log-normalement distribuées ; pas de modes distincts qui justifieraient des anchors. Simplifie aussi la loss. |
| **Stride du backbone** | **Variable par backbone** — on utilise le stride natif de chaque archi | Permet de comparer équitablement leur efficacité spatiale. FCN = 1, ResNet = 32, InceptionTime = 1 (plus ou moins), TCN = 1. |
| **Plusieurs événements par cellule** | **Non** — un événement tombe dans exactement 1 cellule (la plus proche de son centre) | Doublet typique = 2 événements séparés de plusieurs centaines de samples → ils tombent presque toujours dans des cellules différentes. Si collision rare, on keep celle avec la largeur min. |
| **Conflits doublet** | Si deux événements partagent la même cellule (après le stride), **warning + keep first** | À mesurer dans un pré-pass. Si >5 % des signaux, réduire le stride. |

---

## 4. Phase 3 — Segmentation

### 4.1 Implémentation des 4 modèles

Pour chacun : **input = `(B, 1, 16384)`**, **output = `(B, 4, 16384)`** (4 classes au
niveau samples : background + 3 particules).

**4.1.a PhaseNet / 1D U-Net**
- 4 étages encoder, chacun `Conv1d(k=7) + BN + ReLU + MaxPool(k=4)`.
- Bottleneck.
- 4 étages decoder (`ConvTranspose1d(k=4)`), concatenate skip connections.
- Canaux : `8 → 16 → 32 → 64 → 128` puis symétrique.
- Paramètres estimés : ~200 K.

**4.1.b ECG-DelNet** — U-Net configurable
- Depth et width paramètres CLI (`--seg-depth {2,3,4,5}`, `--seg-width {8,16,32,64}`).
- Permet de tracer une **courbe efficacité/précision** sur une seule architecture.
- Source : reimplementation depuis `github.com/guillermo-jimenez/ECGDelNet`.

**4.1.c ED-TCN**
- Encoder : 3 blocs `Conv1d + AcausalAttention + MaxPool(k=2)`.
- Decoder : symétrique avec `Upsample(scale=2) + Conv1d`.
- Pas de skip connections (c'est le design original).
- Paramètres estimés : ~300 K.

**4.1.d MS-TCN++**
- 4 stages, chacun = 10 `DilatedResidualLayer` avec dilation `2^i` (i = 0..9).
- 64 filters, kernel 3, batch norm.
- **Output de chaque stage = input du suivant** : refinement itératif.
- Loss = somme des CE de chaque stage + loss T-MSE sur les frontières (smoothness).
- Paramètres estimés : ~800 K.

### 4.2 `detseg/train_segmentation.py`

Même structure que `train_detection.py`, mais :
- Dataset = `SegmentationDataset`.
- Loss = `CE + 0.5 * Dice`.
- Métriques val : `val/miou`, `val/dice_mean`, `val/pixel_acc`, `val/boundary_f1`.
- **Alias obligatoire** : `val/accuracy = val/miou` (pour respecter
  `metrics-conventions.md` qui attend `val/accuracy`).

### 4.3 Post-processing : mask → intervalle (équivalence avec la détection)

Une fois un masque prédit, on peut extraire les événements par **connected components**
sur la carte d'argmax (en ignorant le background). Pour chaque composante :
- `cid = mode(comp)` (classe dominante dans la composante).
- `[left, right] = [min(comp_indices), max(comp_indices)]`.
- On filtre les composantes de taille < 50 samples (bruit).

Cela permet de calculer **aussi** les métriques mAP 1D sur les sorties des segmenters,
et donc de comparer les 8 modèles sur la même métrique. On le fait dans la phase 4.

---

## 5. Phase 4 — Comparaison unifiée

### 5.1 `detseg/run_all.py`

Orchestration :
```python
MODELS_DETECTION = ["fcn1d", "resnet1d", "inception1d", "tcn1d"]
MODELS_SEGMENTATION = ["phasenet", "ecg_delnet", "ed_tcn", "ms_tcn"]
SEEDS = [42, 123, 7]

for model in MODELS_DETECTION:
    for seed in SEEDS:
        subprocess.run(["python", "-m", "detseg.train_detection",
                        "--backbone", model, "--seed", str(seed), ...])

for model in MODELS_SEGMENTATION:
    for seed in SEEDS:
        subprocess.run(["python", "-m", "detseg.train_segmentation",
                        "--model", model, "--seed", str(seed), ...])
```

Suit le pattern de `P0/benchmark_zoo.py` : 1 run W&B par `(model, seed)`, JSON local
pour agrégation hors ligne, `summary.csv` et `leaderboard.md` en sortie.

### 5.2 Métriques unifiées (8 modèles)

Pour pouvoir classer tout le monde dans **un seul tableau**, on calcule pour chaque modèle :

| Métrique | Détection directe | Segmentation → intervalles |
|---|---|---|
| `mAP@0.5` | depuis tête YOLO | depuis masque via connected components |
| `mAP@0.3` | idem | idem |
| `per_class_AP` | idem | idem |
| `latency_median_ms` (bs=1) | oui | oui |
| `model_macs` | oui | oui |
| `model_size_params` | oui | oui |
| `noise_ood/auroc_msp` | softmax global sur cellules positives | argmax sur masque : max proba |
| `noise_ood/auroc_energy` | logsumexp sur cellules positives | logsumexp par sample puis max |

**Seule la segmentation** calcule en plus :
- `mIoU`, `dice_mean`, `boundary_f1`, `pixel_acc` (sans équivalent en détection).

### 5.3 Tableau final W&B (projet : `particle-benchmark`)

| Group | Tags | Config notable |
|---|---|---|
| `fcn1d` | `detection`, `yolo1d`, `seedXX` | `task=detection`, `backbone=fcn1d` |
| `resnet1d` | `detection`, `yolo1d`, `seedXX` | `task=detection`, `backbone=resnet1d` |
| `inception1d` | `detection`, `yolo1d`, `seedXX` | ... |
| `tcn1d` | `detection`, `yolo1d`, `seedXX` | ... |
| `phasenet` | `segmentation`, `seedXX` | `task=segmentation`, `model=phasenet` |
| `ecg_delnet` | `segmentation`, `seedXX` | `task=segmentation`, `model=ecg_delnet` |
| `ed_tcn` | `segmentation`, `seedXX` | ... |
| `ms_tcn` | `segmentation`, `seedXX` | ... |

**Tous** les runs vont dans le projet `particle-benchmark` (convention imposée par
`metrics-conventions.md`).

---

## 6. Ordre d'exécution pratique

### 6.1 Sprint 1 — plomberie (1/4 du temps total)
1. `detseg/data/yolo_dataset.py` + `seg_dataset.py` + tests unitaires (decoder round-trip).
2. `detseg/losses/yolo1d_loss.py` + test overfitting sur 1 batch.
3. `detseg/metrics/decode.py` + `map1d.py` + test sur ground truth pur (= mAP attendu = 1.0).
4. `detseg/models/backbones/fcn1d.py` + `detseg/models/detectors/detector.py`.
5. Pipeline FCN bout-en-bout : train 5 epochs, vérifier que la loss décroît.

### 6.2 Sprint 2 — détection (1/4 du temps)
1. Wrapper `resnet1d_backbone` (reuse P0).
2. Wrapper `inception1d_backbone` (reuse P0).
3. `tcn1d` backbone (nouvelle impl ou `pytorch-tcn`).
4. Entraînement 3 seeds × 4 backbones = 12 runs.
5. Agrégation + leaderboard détection.

### 6.3 Sprint 3 — segmentation (1/3 du temps)
1. `phasenet.py` + sanity overfit.
2. `ecg_delnet.py` (le plus flexible, sert de baseline).
3. `ed_tcn.py`.
4. `ms_tcn.py` (le plus lourd, à faire en dernier pour gérer éventuel OOM).
5. Entraînement 3 seeds × 4 modèles = 12 runs.
6. Post-processing mask → intervalles, mAP unifié.

### 6.4 Sprint 4 — analyse croisée (1/6 du temps)
1. Pareto accuracy-vs-params, accuracy-vs-latency, mAP@0.5 vs mIoU.
2. OOD : comparer AUROC MSP/Energy entre détection et segmentation.
3. `leaderboard.md` + figures LaTeX (style `P0/benchmark_zoo.py::PUB_RC`).
4. Export ONNX pour les 3 meilleurs (préparation edge deployment).

---

## 7. Risques & mitigations

| Risque | Impact | Mitigation |
|---|---|---|
| **Mémoire GPU** sur MS-TCN++ avec L=16384 | OOM | Réduire `num_filters` à 48, ou downsampler à 8192 en preprocessing, ou grad checkpointing. |
| **Cellules trop larges** pour FCN/TCN (stride = 1 → 16384 cellules) | Loss explosive, 99.9 % des cellules à `obj=0` | Imposer un **pooling factice** : downsample le backbone feature map à 512 cellules via un `Conv1d(stride=32)` final. Uniformise la comparaison. |
| **Déséquilibre obj négatif/positif** | Tête YOLO converge vers "rien partout" | Pondérer la BCE par `pos_weight = neg_count / pos_count` OU utiliser focal loss sur l'objectness. |
| **Backbones P0 trop couplés à `num_classes`** | Refactor lourd | Sous-classer le ResNet et l'InceptionTime en supprimant `classifier` + `feature_layer` dans le wrapper backbone. Ne pas modifier P0/. |
| **Métrique mAP 1D fait maison** ≠ référence | Résultats non comparables à d'autres papers | Écrire 3 tests : GT parfait → mAP=1, prédictions aléatoires → mAP≈0, prédictions décalées d'1 sample → mAP≈1 (IoU=0.999). |
| **Divergence entre convention `nc=3` (YOLO) et `nc=4` (seg)** | Confusion dans les logs | Toujours documenter `task=detection` ou `task=segmentation` dans le config W&B. Pas d'amalgame dans les dashboards. |

---

## 8. Critères de réussite

1. **Les 8 modèles entraînent** sans OOM ni NaN sur 100 epochs, 3 seeds.
2. **Tous les runs** apparaissent dans le projet W&B `particle-benchmark` avec les
   bonnes conventions (`train/loss`, `val/accuracy`, `test_*/...`, `noise_ood/...`).
3. **`leaderboard.md`** classe les 8 modèles sur `mAP@0.5` avec latence et params.
4. **Un Pareto** (accuracy vs MACs) montre si segmentation bat détection sur cette
   tâche, ou l'inverse.
5. **Un test OOD** montre l'AUROC MSP/Energy des signaux noise et permet de
   répondre à la question : le modèle rejette-t-il correctement le bruit pur ?
6. Le meilleur modèle est **exportable en ONNX** et son MACs + latency médiane
   sont compatibles avec une cible edge (≤ 10 MMAC, ≤ 5 ms sur CPU).

---

## 9. Ce qui est **hors scope** de ce plan

- **Entraînement à partir d'un pretrain externe** (tsai, ImageNet spectrogramme) → v2.
- **Quantification INT8 / export HLS4ML** → après avoir identifié le top-3.
- **Streaming inference** avec TCN causal → feature future, pas nécessaire pour le benchmark statique.
- **Cross-dataset test** (train sur 2µm, test sur 4µm uniquement, etc.) → orthogonal, peut être ajouté en phase 5.
- **Ensembles** (moyenner plusieurs seeds au niveau prédiction) → seulement si on constate une variance gênante.

---

## 10. Bilan d'exécution (au 2026-04-08)

> Mise à jour récapitulative de l'état réel du dépôt après les sprints
> Phase 1 → Phase 4. Le plan ci-dessus reste la *cible* ; cette section
> documente *ce qui est concrètement en place*.

### 10.1 Vue d'ensemble par phase

| Phase | Statut | Notes |
|---|---|---|
| **Phase 1 — Infrastructure commune** | ✅ Terminée | Tous les modules `detseg/{data,models,losses,metrics}/` existent. Tests dans `detseg/tests/`. |
| **Phase 2 — Détection** | ✅ Terminée (seed 42) | 4 backbones entraînés, leaderboard détection, OOD inclus. |
| **Phase 3 — Segmentation** | ✅ Terminée (seed 42) | 4 segmenters entraînés, leaderboard segmentation, OOD inclus. |
| **Phase 4 — Analyse croisée + OOD** | ✅ Terminée (seed 42) | OOD MSP/Energy sur les 8 modèles, leaderboard cross-task unifié. |
| **Phase 4-bis — Multi-seed × 3** | ⏳ Différée | L'orchestrateur supporte `--seeds 42,123,7` ; les artefacts actuels sont seed 42 uniquement. |
| **Phase 5 — Pareto, ONNX, ODIN/Mahalanobis** | ⏳ Différée | Hors scope cette manche. |

### 10.2 Arborescence réelle de `detseg/`

```
detseg/
├── __init__.py
├── data/
│   ├── __init__.py
│   ├── yolo_dataset.py        ✓ YoloSignalDataset + yolo_collate
│   └── seg_dataset.py         ✓ SegmentationDataset (wrap de YoloSignalDataset)
├── models/
│   ├── __init__.py            ✓ build_detector / build_segmenter
│   ├── backbones/
│   │   ├── fcn1d.py                  ✓
│   │   ├── resnet1d_backbone.py      ✓ wrap P0/models/resnet1d.py
│   │   ├── inception1d_backbone.py   ✓ wrap P0/models/inception1d.py
│   │   └── tcn1d.py                  ✓
│   ├── detectors/
│   │   ├── yolo_head.py              ✓ tête anchor-free 1D
│   │   └── detector.py               ✓ Backbone + YoloHead1D
│   └── segmenters/
│       ├── phasenet.py               ✓
│       ├── ecg_delnet.py             ✓
│       ├── ed_tcn.py                 ✓
│       └── ms_tcn.py                 ✓ MS-TCN++ 4 stages × 10 layers
├── losses/
│   ├── __init__.py
│   ├── yolo1d_loss.py         ✓ obj + cls + IoU 1D
│   └── seg_loss.py            ✓ CE + Dice + T-MSE (MS-TCN++)
├── metrics/
│   ├── __init__.py
│   ├── decode.py              ✓ logits → intervalles + NMS 1D
│   ├── map1d.py               ✓ mAP@IoU1D
│   ├── mask_to_intervals.py   ✓ connected components (cross-task)
│   ├── seg_metrics.py         ✓ mIoU, Dice, pixel acc, boundary-F1
│   └── ood.py                 ✓ MSP / Energy + AUROC + FPR@95
├── tests/
│   ├── test_map1d.py          ✓ unit
│   ├── test_seg_metrics.py    ✓ unit
│   ├── test_ood.py            ✓ unit
│   ├── smoke_train.py         ✓ smoke
│   ├── smoke_seg.py           ✓ smoke
│   └── smoke_ood.py           ✓ smoke
├── train_detection.py         ✓ entry point CLI (W&B + JSON)
├── train_segmentation.py      ✓ entry point CLI (W&B + JSON)
├── run_all_detection.py       ✓ orchestrateur 4 backbones × N seeds
├── run_all_segmentation.py    ✓ orchestrateur 4 segmenters × N seeds
├── run_ood.py                 ✓ CLI OOD standalone (par checkpoint)
├── run_all_ood.py             ✓ orchestrateur OOD global (les 8 ckpts)
└── aggregate_leaderboard.py   ✓ leaderboard cross-task unifié
```

> Différences par rapport au plan initial (§1) :
> - Le `run_all.py` unique a été splitté en **trois** orchestrateurs spécialisés
>   (`run_all_detection.py`, `run_all_segmentation.py`, `run_all_ood.py`) plus
>   un agrégateur cross-task séparé (`aggregate_leaderboard.py`).
> - `metrics/mask_to_intervals.py` a été ajouté (pas dans le plan initial)
>   pour exposer la conversion masque→intervalles utilisée par
>   `train_segmentation.py` afin de calculer `test_mAP@0.5` côté seg.
> - Pas de `detseg/data/transforms.py` séparé : les augmentations sont
>   directement dans `YoloSignalDataset` (`augment=True`).

### 10.3 Artefacts produits

```
detseg_output/                                   # détection (4 ckpts + 4 OOD)
├── fcn1d-detection-seed42-run42_best.pth
├── fcn1d-detection-seed42-run42_best_ood.json
├── inception1d-detection-seed42-run42_best.pth
├── inception1d-detection-seed42-run42_best_ood.json
├── resnet1d-detection-seed42-run42_best.pth
├── resnet1d-detection-seed42-run42_best_ood.json
├── tcn1d-detection-seed42-run42_best.pth
├── tcn1d-detection-seed42-run42_best_ood.json
├── runs/{backbone}-detection-seed42-run42.json  ×4
├── summary.csv
├── summary_by_backbone.csv
└── leaderboard.md

detseg_output_seg/                               # segmentation (4 ckpts + 4 OOD)
├── ecg_delnet-segmentation-seed42-run42_best.pth
├── ecg_delnet-segmentation-seed42-run42_best_ood.json
├── ed_tcn-segmentation-seed42-run42_best.pth
├── ed_tcn-segmentation-seed42-run42_best_ood.json
├── ms_tcn-segmentation-seed42-run42_best.pth
├── ms_tcn-segmentation-seed42-run42_best_ood.json
├── phasenet-segmentation-seed42-run42_best.pth
├── phasenet-segmentation-seed42-run42_best_ood.json
├── runs/{model}-segmentation-seed42-run42.json  ×4
├── summary.csv
├── summary_by_model.csv
└── leaderboard.md

detseg_output_combined/                          # leaderboard cross-task unifié
├── summary.csv             # 8 lignes (4 det + 4 seg)
├── summary_by_model.csv    # 8 lignes
└── leaderboard.md          # tableau ranké sur test_mAP@0.5
```

### 10.4 Résultats numériques (seed 42)

**Détection** — `detseg_output/leaderboard.md` (rangé sur `test_mAP@0.5`) :

| Rank | Backbone | Params | mAP@0.5 | Latency (ms) | Size (MB) |
|---|---|---|---|---|---|
| 1 | tcn1d | 467,974 | 0.483 | 10.194 | 1.920 |
| 2 | resnet1d | 3,846,982 | 0.369 | 2.374 | 15.469 |
| 3 | inception1d | 508,870 | 0.292 | 11.005 | 2.072 |
| 4 | fcn1d | 264,966 | 0.178 | 2.117 | 1.072 |

**Segmentation** — `detseg_output_seg/leaderboard.md` (rangé sur `test_mIoU`) :

| Rank | Model | Params | mIoU | mAP@0.5 (cross-task) | Latency (ms) |
|---|---|---|---|---|---|
| 1 | phasenet | 197,156 | 0.513 | 0.384 | 0.474 |
| 2 | ms_tcn | 662,608 | 0.498 | 0.446 | 19.728 |
| 3 | ecg_delnet | 873,060 | 0.434 | 0.226 | 1.616 |
| 4 | ed_tcn | 436,452 | 0.402 | 0.187 | 1.408 |

**Classement cross-task unifié** — `detseg_output_combined/leaderboard.md`
(rangé sur `test_mAP@0.5`, qui est l'axe commun obtenu via tête YOLO côté
détection et `mask_to_intervals` + `compute_map1d` côté segmentation) :

| Rank | Task | Model | Params | mAP@0.5 (cross-task) | mIoU/native |
|---|---|---|---|---|---|
| 1 | detection | tcn1d | 467,974 | 0.4828 | – |
| 2 | segmentation | ms_tcn | 662,608 | 0.4458 | 0.4981 |
| 3 | segmentation | phasenet | 197,156 | 0.3842 | 0.5133 |
| 4 | detection | resnet1d | 3,846,982 | 0.3688 | – |
| 5 | detection | inception1d | 508,870 | 0.2918 | – |
| 6 | segmentation | ecg_delnet | 873,060 | 0.2256 | 0.4337 |
| 7 | segmentation | ed_tcn | 436,452 | 0.1874 | 0.4023 |
| 8 | detection | fcn1d | 264,966 | 0.1776 | – |

→ Première observation : **le top model est tcn1d (détection)**, mais
`ms_tcn` (segmentation) est sur le même ordre de grandeur via le post-processing
masque→intervalles. Le pire détecteur (`fcn1d`) est aussi le pire en mAP global.

### 10.5 OOD (`noise_ood/*` sur les 46 noise samples du test split)

Tous les `*_best_ood.json` sont peuplés. Les valeurs MSP / Energy AUROC :

| Task | Model | AUROC MSP | AUROC Energy | FPR@95 MSP | FPR@95 Energy |
|---|---|---|---|---|---|
| detection | tcn1d | 0.9995 | 0.9999 | 0.0000 | 0.0000 |
| detection | resnet1d | 0.7185 | 0.9536 | 1.0000 | 0.2826 |
| detection | inception1d | 0.5788 | 0.7366 | 1.0000 | 1.0000 |
| detection | fcn1d | 0.7586 | 0.7054 | 0.8913 | 1.0000 |
| segmentation | phasenet | 0.0000 | 0.0013 | 1.0000 | 1.0000 |
| segmentation | ecg_delnet | 0.0000 | 0.0011 | 1.0000 | 1.0000 |
| segmentation | ed_tcn | 0.0000 | 0.0000 | 1.0000 | 1.0000 |
| segmentation | ms_tcn | 0.0000 | 0.2893 | 1.0000 | 1.0000 |

**Observation importante** : les 4 segmenters produisent des AUROC MSP ≈ 0 sur
le bruit, c'est-à-dire qu'ils sont **plus confiants sur le bruit que sur les
vrais signaux** (avg MSP noise > avg MSP ID, ce qui s'inverse avec MSP). Ce
n'est pas un bug de l'OOD pipeline (la même librairie donne 0.9995 pour `tcn1d`)
mais un mode d'échec connu de MSP appliqué à de la prédiction dense sur fond
dominant : les masques de bruit prédits sont du quasi-tout-background avec
softmax très piqué (~0.99 sur bg), alors que les masques ID alternent
plusieurs classes et ont une softmax max plus faible. À investiguer en Phase 5
avec ODIN, Mahalanobis, ou un score de confiance pondéré par l'événement.
Côté détection le signal est correctement séparé (tcn1d AUROC=0.9995).

### 10.6 Critères de réussite (§8) — état

| Critère | Statut | Commentaire |
|---|---|---|
| 1. Les 8 modèles entraînent sans OOM ni NaN sur 100 epochs, 3 seeds | ⚠️ Partiellement | 50 epochs × **1 seed** uniquement, et `ms_tcn` nécessite `batch_size=8` sur le GPU 8 GB (sinon OOM à bs=32 et 16). |
| 2. Tous les runs apparaissent dans W&B `particle-benchmark` | ⚠️ | Cette manche s'est faite **`--no-wandb`** pour valider la plomberie en local d'abord. Les conventions metrics-conventions.md sont déjà respectées dans le code et dans les JSONs. |
| 3. `leaderboard.md` classe les 8 modèles sur `mAP@0.5` | ✅ | `detseg_output_combined/leaderboard.md`. |
| 4. Pareto accuracy vs MACs | ❌ | Hors scope cette manche, à faire en Phase 5. Les chiffres sont déjà dans `summary.csv`. |
| 5. Test OOD avec AUROC MSP/Energy noise | ✅ | Les 8 modèles ont leur `*_best_ood.json`. Voir §10.5. |
| 6. Top model exportable ONNX, ≤10 MMAC, ≤5 ms CPU | ❌ | Hors scope cette manche. Le candidat naturel = `tcn1d` mais 7.7 GMAC sur GPU, à mesurer en CPU et envisager du pruning. |

### 10.7 Écarts par rapport au plan initial

| Sujet | Plan initial | Réalité |
|---|---|---|
| **Nombre de seeds** | 3 (42, 123, 7) | **1 seul** (42), pour borner le temps de la première manche end-to-end. Les orchestrateurs supportent `--seeds 42,123,7`. |
| **Nombre d'epochs** | 100 | 50, idem raison. |
| **Orchestration** | `run_all.py` unique | Splitté en 3 (`run_all_detection`, `run_all_segmentation`, `run_all_ood`) + 1 agrégateur (`aggregate_leaderboard`). |
| **`ms_tcn` batch size** | 32 | **8** (OOM à 32 et 16 sur RTX A1000 8 GB avec L=16384). À documenter dans une note de reproduction. |
| **OOD inline dans le training** | implicite §2.9 + §5.2 | Standalone (`run_ood.py` + `run_all_ood.py`) — pas d'inline pour le moment. |
| **W&B online** | implicite §5.3 | Tous les runs de cette manche en `--no-wandb` pour valider la plomberie hors-ligne. |
| **Histogrammes MSP/Energy, silhouette score** | §2.9 | Pas implémentés cette manche. Les 4 méta-métriques principales (`auroc_*`, `fpr95_*`) sont là. |
| **ONNX export, Pareto figures** | §6.4 | Reportés en Phase 5. |

### 10.8 Bugs / surprises rencontrés

1. **`ms_tcn` OOM à batch_size=32 puis 16** sur RTX A1000 8 GB. Cause : 4 stages × 10 dilated layers × 64 canaux × L=16384 → ~5 GB d'activations en backward. **Fix appliqué** : `batch_size=8`. Coût : ~4156 s pour 50 epochs (vs ~110 s pour `phasenet`).
2. **Segmentation OOD AUROC ≈ 0** : confidence-based scoring échoue sur la prédiction dense quand le background domine. Documenté §10.5, à creuser en Phase 5.

### 10.9 Reproductibilité — commandes exactes

Depuis `/home/intern/Documents/Internship_jlb_2026/P1/` :

```bash
PYTHON=/home/intern/Documents/Internship_jlb_2026/P0/venv/bin/python

# Détection : 4 backbones × seed 42 (déjà fait, ~50 min)
$PYTHON -m detseg.run_all_detection --seeds 42 --epochs 50 --no-wandb

# Segmentation : 3 modèles à bs=32, ms_tcn à bs=8 (déjà fait)
$PYTHON -m detseg.run_all_segmentation \
    --models phasenet,ecg_delnet,ed_tcn --seeds 42 --epochs 50 --no-wandb
$PYTHON -m detseg.run_all_segmentation \
    --models ms_tcn --seeds 42 --epochs 50 --batch-size 8 --no-wandb

# OOD sur les 8 ckpts (déjà fait, idempotent grâce à --skip-existing)
$PYTHON -m detseg.run_all_ood --skip-existing

# Leaderboard cross-task (déjà fait)
$PYTHON -m detseg.aggregate_leaderboard
```

### 10.10 Prochaines étapes raisonnables

1. **Multi-seed × 3** (42, 123, 7) sur les 8 modèles, idéalement sous W&B online,
   pour avoir des barres d'erreur dans les leaderboards. Coût estimé : ~3× le
   temps actuel (~5 h GPU pour les 8 × 3 = 24 runs). L'agrégateur supporte déjà
   `len(grp) > 1` et émettra automatiquement des colonnes `_std`.
2. ~~**Pareto plots** …~~ → **fait via `detseg.plotting` (§10.11)**.
3. **OOD avancé** (ODIN, Mahalanobis sur features pré-head) — plus pertinent que
   MSP/Energy pour les segmenters d'après §10.5.
4. **Export ONNX** des 3 meilleurs (tcn1d, ms_tcn, phasenet) + mesure latence CPU
   pour valider critère §8.6.

### 10.11 Module de figures publication — `detseg/plotting.py`

Ajouté le 2026-04-20. Porte quatre générateurs de figures de P0 vers la
schema P1 (`detseg_output*/runs/*.json`). Sortie : PDF vectoriels dans
`detseg_output_combined/figures/` (conforme à
`.claude/rules/plotting-criteria.md` : Okabe-Ito, 3-channel redundancy,
`savefig.bbox="standard"`, pas de `ax.set_title`).

| Figure                      | Script source (P0)                       | Adaptation P1                                                                                              |
|-----------------------------|------------------------------------------|------------------------------------------------------------------------------------------------------------|
| `error_rate_latency.pdf`    | `benchmark_zoo.generate_pareto_latency_focus` | Error rate = `1 - test_mAP@0.5`, log-log, Pareto front + badges, side-key table, kernel-launch floor à 0.14 ms, iso-accuracy guides. |
| `accuracy_size_grid.pdf`    | `benchmark_zoo.generate_scaling_grid` (`x_col="size_mb"`) | Small-multiples une panneau par tâche (détection / segmentation). Log x, légende partagée en bas.          |
| `real_time_factor.pdf`      | Nouveau (pas d'équivalent direct en P0)  | `RTF = latency / signal_window_ms`. Durée lue de `dataset.yaml` (`signal_lengths.particles / sampling_frequency_hz`), overridable via CLI. Ligne pointillée à RTF=1. |
| `accuracy_vs_length.pdf`    | `scripts/plot_acc_length._make_figure`   | test mAP@0.5 vs `input_length`. Nécessite un sweep ; dégénère proprement avec un seul L (annotation explicite).          |

**Schema d'input (modifié)** — `detseg/train_detection.py` et
`detseg/train_segmentation.py` inscrivent désormais `input_length` dans
le JSON de sortie, ce qui permet au plot §4 de lire la longueur sans
reparser le dataset. Runs antérieurs : fallback via `--default-input-length`
ou lecture de `dataset.yaml`.

**Palette** — `MODEL_COLORS` / `MODEL_MARKERS` / `MODEL_LINESTYLES` repris
de P0 (aliases explicites `inception1d ↔ InceptionTime1D`,
`resnet1d ↔ ResNet1D`) pour que les figures P0 et P1 cross-référencent
visuellement. Les 4 segmenters reprennent les hues Okabe-Ito restantes.

**Invocation** (depuis la racine P1) :

```bash
python -m detseg.plotting                                           # 4 figures, paramètres par défaut
python -m detseg.plotting --figures latency,rtf                     # sous-ensemble
python -m detseg.plotting --dataset-yaml yolo_dataset_v2_fixed2/dataset.yaml \
    --out-dir detseg_output_combined/figures
python -m detseg.plotting --signal-duration-ms 8.192                # override sampling
```

**Dépendances** : `matplotlib`, `numpy`, `pyyaml` (uniquement pour la
lecture automatique de `dataset.yaml` — sinon passer `--signal-duration-ms`).

**Reproduction** : les 4 PDFs attendus sont listés ci-dessus ; smoke test
réussi sur les 8 runs seed=42 (4 détection + 4 segmentation) présents
dans `detseg_output/` et `detseg_output_seg/`.

---

## 11. Changelog

- **2026-04-07** : Plan initial. Structure en 4 phases (infra, détection, segmentation, analyse). Réutilisation maximale de `P0/training_utils.py`, refactor minimal des backbones P0 pour exposer la feature map, tête YOLO 1D anchor-free minimaliste et partagée entre les 4 détecteurs.
- **2026-04-08** : Bilan §10 ajouté. Phases 1–4 terminées à seed 42 / 50 epochs / `--no-wandb`. Les 8 modèles ont un checkpoint, un JSON de training et un JSON OOD. Trois leaderboards émis (`detseg_output/`, `detseg_output_seg/`, `detseg_output_combined/`). Top cross-task = `tcn1d` (détection, mAP@0.5=0.4828) suivi de `ms_tcn` (segmentation, 0.4458). Multi-seed × 3, Pareto, ONNX et ODIN/Mahalanobis explicitement reportés en Phase 5. Deux écarts notables vs plan : (a) `ms_tcn` doit tourner à `batch_size=8` sur 8 GB GPU, (b) les segmenters montrent un AUROC MSP ≈ 0 sur le bruit (mode d'échec à investiguer).
- **2026-04-20** : Ajout de `detseg/plotting.py` (§10.11) — 4 figures publication portées depuis P0 (`benchmark_zoo.generate_pareto_latency_focus`, `generate_scaling_grid`, `scripts/plot_acc_length.py`) et une nouvelle (`real_time_factor`). `train_detection.py` / `train_segmentation.py` persistent désormais `input_length` dans le JSON de sortie pour alimenter le plot accuracy-vs-length.
- **2026-04-20 (sprint CNN-vs-Transformer)** : enrichissement majeur du benchmark pour instruire l'angle "CNN vs Transformer" de la directive. Les 8 modèles historiques restent fonctionnels (chemin `head="yolo"`) ; les nouvelles capacités s'empilent en parallèle. Détail en §12.

---

## 12. Sprint enrichissement — CNN vs Transformer

> Rédigé 2026-04-20 pour refléter l'état du code après réanalyse de `directive.md`
> (journal des pistes : `~/.claude/plans/sprightly-bubbling-journal.md`).
>
> Les changements de §1-§10 restent le socle historique. Cette section
> documente **ce qui a été ajouté par-dessus** sans casser l'existant.

### 12.1 Contrat `Backbone1D` multi-échelle

**Fichier** : `detseg/models/backbones/base.py` (nouveau, ABC)

Tous les backbones détection héritent désormais de `Backbone1D` et exposent
une pyramide de features :

```python
forward(x) -> list[Tensor]      # longueur = len(self.strides)
strides: tuple[int, ...]        # e.g. (8, 16, 32)
out_channels_per_level: tuple[int, ...]  # uniforme après projection (256)
# Aliases legacy (inchangés) :
stride: int                     # = strides[-1]
out_channels: int               # = out_channels_per_level[-1]
```

Chaque backbone implémente `forward_features(x) -> list[Tensor]` (features
brutes), la base applique une projection `Conv1x1 + GroupNorm(8, 256)` par
niveau pour uniformiser les canaux et neutraliser `BatchNorm` (CNN) vs
`LayerNorm` (transformer).

**Backbones refactorés ou ajoutés** :

| Backbone | Fichier | Pyramide |
|---|---|---|
| `FCN1DBackbone` | `detseg/models/backbones/fcn1d.py` | synthétique (AvgPool à s=8/16/32 sur la feature plate) |
| `ResNet1DBackbone` | `detseg/models/backbones/resnet1d_backbone.py` | native (layer2/3/4, strides natifs 8/16/32) |
| `InceptionTime1DBackbone` | `detseg/models/backbones/inception1d_backbone.py` | synthétique |
| `TCN1DBackbone` | `detseg/models/backbones/tcn1d.py` | synthétique |
| `Conv1DGAPBackbone` | `detseg/models/backbones/conv1d_gap_backbone.py` | semi-native (MaxPool natif s=8, AvgPool pour s=16/32) |
| `Swin1DBackbone` | `detseg/models/backbones/swin1d.py` *(nouveau)* | native (patch-merge × 3) |
| `ConvNeXt1DBackbone` | `detseg/models/backbones/convnext1d.py` *(nouveau)* | native (stride-2 conv stages) |

### 12.2 Trois têtes de détection

**`detseg/models/detectors/detector.py`** : `build_detector(name, num_classes, head=..., ...)`

| `head` | Module | NMS | Loss | Décodeur |
|---|---|---|---|---|
| `yolo` (default) | `YoloHead1D` (legacy) | greedy 1D | `Yolo1DLoss` | `decode_predictions` |
| `fcos` | `FCOS1DHead` + `FPN1D` optionnel | greedy 1D | `FCOS1DLoss` | `decode_fcos_predictions` |
| `detr` | `DETR1D` (transformer enc/dec) | pas de NMS (set prediction) | `DETR1DLoss` + `HungarianMatcher1D` | `decode_detr_predictions` |

Fichiers ajoutés :
- `detseg/models/detectors/fcos_head.py`, `fcos_detector.py`, `fpn1d.py`, `detr1d.py`, `hungarian_matcher.py`
- `detseg/losses/fcos1d_loss.py`, `detr1d_loss.py`
- `detseg/metrics/decode_fcos.py`, `decode_detr.py`

**Note FCOS `regress_ranges`** : le défaut est désormais `((0, 1024), (1024, 2048), (2048, ∞))` pour strides `(8, 16, 32)` — calibré sur la distribution réelle des durées d'événement de notre dataset (médiane ≈ 1421 samples). Les défauts type 2D-FCOS (64/128) routaient tout au niveau le plus profond. Override via `FCOS1DLoss(regress_ranges=...)` ou `range_multipliers=...`.

### 12.3 Nouvelles métriques (`detseg/metrics/`)

Toutes les métriques sont disponibles comme bibliothèque **et** câblées dans `train_detection.py` (section test-time eval) depuis le sprint :

| Fichier | Fonctions clés | Conventions |
|---|---|---|
| `map1d.py` (étendu) | `compute_map1d_coco`, `compute_prf_at_threshold`, `pick_best_f1_threshold` | mAP@0.75, mAP@[0.5:0.95], F1-optimal threshold |
| `collar_f1.py` (nouveau) | `compute_collar_f1`, `report_collar_f1_tight_loose` | sed_eval-style tolérance sur `(l, r)` |
| `tide.py` (nouveau) | `classify_predictions`, `compute_tide`, `compute_tide_dap` | décomposition TP/cls/loc/dup/bg/missed + ΔAP par type |
| `scale_analysis.py` (nouveau) | `ap_by_duration_quartile`, `ap_by_density_quartile`, `collect_scale_metrics` | cœur narratif "signaux longs" |
| `window_length.py` (nouveau) | `ap_vs_window_length` | ré-évaluation à 1×/2×/4× la longueur d'entraînement |

Voir `.claude/rules/metrics-conventions.md` pour les noms complets à utiliser dans W&B / les JSON.

### 12.4 Embarquabilité

| Fichier | Rôle |
|---|---|
| `detseg/quantize.py` | `quantize_dynamic_pytorch` (Linear-only), `quantize_to_onnx` (CNN via ONNX Runtime), `compare_quantisation_map` |
| `detseg/latency_bench.py` | `benchmark_torch`, `benchmark_onnx`, `scaling_benchmark` (L = 4K/8K/16K/32K) avec throughput |

### 12.5 Utilitaires d'entraînement contrôlé

**`detseg/training_policies.py`** (nouveau) :

- `family_lr_groups(model, lr_cnn, lr_transformer, weight_decay)` — route les paramètres en deux groupes d'optimiseur (heuristique par nom de module / classe).
- `load_classif_pretrain(model, checkpoint_path)` — charge un `state_dict` P0 classification dans un backbone détection, en skippant automatiquement `classifier`, `fc1`, `fc2`, `feature_layer`, et en rapportant les shape-mismatches explicitement.

**`detseg/models/scale_to_budget.py`** (nouveau) :

- `scale_to_budget(backbone_name, target_params, tolerance=0.2)` — binary search sur un knob par architecture pour produire un backbone à ±20 % du budget demandé.
- Constante `BUDGETS = (500_000, 2_000_000, 10_000_000)`.
- Couvre les 7 backbones.

### 12.6 CLI `train_detection.py` — nouveaux flags

Ajoutés au parseur (voir `_build_parser` dans le fichier) :

| Flag | Défaut | Effet |
|---|---|---|
| `--backbone` (étendu) | `fcn1d` | choices inclut maintenant `swin1d`, `convnext1d` |
| `--lr-cnn` | `None` | LR pour le groupe CNN (fallback `--lr` si `None`) |
| `--lr-transformer` | `None` | LR pour le groupe transformer (fallback `--lr / 20`) |
| `--lr-warmup-epochs` | `0` | Warmup linéaire avant cosine. ≥ 3 recommandé pour DETR |
| `--init-from-classif PATH` | `None` | warm-start backbone depuis un checkpoint P0 classification |

Le bloc test-time produit désormais dans le JSON de sortie :

```
test_mAP@0.75, test_mAP@[0.5:0.95], test_mAP_per_iou,
test_f1_operating_threshold, test_macro_f1, test_micro_f1, test_per_class_prf,
test_collar_f1.{tight,loose}.{macro_f1, micro_f1},
test_tide.counts, test_tide.fractions, test_tide.per_class_counts,
test_tide_dap.{baseline, DeltaAP_cls, DeltaAP_loc, DeltaAP_dup, DeltaAP_bg, DeltaAP_fn, mAP_all_fixed},
test_scale_metrics.{duration_stats, by_duration, by_density}
```

### 12.7 Figures analytiques

**`detseg/plotting_analysis.py`** (nouveau, complète `detseg/plotting.py`) :

| Fonction | Fichier PDF produit |
|---|---|
| `generate_pareto_map_vs_macs` | `pareto_map_macs.pdf` |
| `generate_tide_stacked_bar` | `tide_decomposition.pdf` |
| `generate_ap_vs_duration` | `ap_vs_duration.pdf` |
| `generate_ap_vs_window_length` | `ap_vs_window_length.pdf` |
| `generate_per_class_pr_curves` | `per_class_pr.pdf` |
| `generate_confusion_matrix` | `confusion_matrix.pdf` |

Toutes respectent `.claude/rules/plotting-criteria.md` (PDF vectoriel, Okabe-Ito, 3-channel redundancy, alpha=0.85 sur les boxes, pas de `tight_layout`, pas de `ax.set_title`).

### 12.8 Tests unitaires ajoutés

- `detseg/tests/test_tide.py` — 12 tests pytest sur TIDE (TP/dup tie-break, cls vs loc, bg, missed, fractions sommant à 1, DeltaAP consistency).

### 12.9 Compatibilité avec l'existant

- Les 4 backbones historiques (FCN, ResNet, Inception, TCN) exposent toujours `backbone.stride: int` et `backbone.out_channels: int` (aliases des dernières entrées de la pyramide). Le chemin `head="yolo"` consomme `feats[-1]` et reste identique du point de vue entrée/sortie de `Detector1D`.
- **Changement de capacité silencieux** : avant le sprint, FCN/TCN/Inception avaient `out_channels=128`, ResNet `512`. La projection uniforme vers 256 ajoute ~100 K paramètres sur FCN/TCN/Inception et réduit légèrement ResNet. Les runs pré-sprint et post-sprint ne sont pas directement comparables — re-run ou noter explicitement dans le manuscrit.
- Les hyperparamètres FCOS-1D (`num_convs=4`, `hidden_channels=256`, `prior_prob=0.01`) sont figés dans le code (pas d'exposition CLI) pour empêcher la dérive entre backbones.
