# Detection Dataset — Design & Justification

> Justification des choix de conception pour le dataset YOLO-style 1D utilisé
> pour **détecter** les événements de particules dans les signaux OFI.
> Ce document garde trace du raisonnement derrière les defaults actuels de
> `generate_yolo_dataset.py`.

---

## 1. Tâche retenue : **détection uniquement**

| Option envisagée | Retenue ? | Raison |
|---|---|---|
| Classification pure (1 label / signal) | ❌ | Ignore la localisation de l'événement, qui est une info physique utile (instant de passage → vitesse). |
| Segmentation (masque par échantillon) | ❌ | Coût d'annotation élevé, pas de masque vérité-terrain disponible, pas besoin d'un masque précis à l'échantillon près pour caractériser une particule. |
| **Détection (intervalle 1D + classe)** | ✅ | Fournit à la fois localisation (début/fin) et taille de particule. Format minimaliste, compatible avec l'export actuel `class center width`. |

La détection est le bon compromis : elle capture *où* et *quoi*, sans surcoût de labelling, et le pipeline de `detect_events()` produit déjà les bornes par fit gaussien à 30 %.

---

## 2. Trois classes (pas quatre)

### Rappel de l'existant
Le script précédent exposait `nc: 4` avec `names: [2um, 4um, 10um, noise]`, mais les fichiers `noise_*.txt` étaient **vides** — autrement dit la classe 3 n'était **jamais prédite** par le modèle. C'était une incohérence silencieuse : `nc` déclarait 4 classes alors que l'entraînement n'en voyait que 3.

### Décision
On passe à **`nc: 3`** avec `names: ['2um', '4um', '10um']`. Le noise devient du **background** au sens YOLO : signal inclus dans l'entraînement, label vide, aucune classe à prédire.

### Pourquoi c'est la bonne stratégie
1. **Cohérence sémantique** : un signal de bruit n'a pas d'événement localisable → il ne doit pas générer de bounding box positive.
2. **Réduction des faux positifs** : les signaux background sont activement utilisés pendant l'entraînement pour pénaliser les détections hors-particule. C'est le mécanisme standard de "hard negatives" de YOLO.
3. **Évaluation OOD séparée** : si on veut quantifier la capacité du modèle à *rejeter* le bruit (AUROC MSP/Energy, FPR@95), on le fait en post-training sur le split `test`, sans contaminer la loss d'entraînement avec une pseudo-classe.
4. **Compatibilité frameworks** : tout loader YOLO standard accepte des images/signaux avec fichier label vide comme background.

### Conséquence sur le fichier `dataset.yaml`
```yaml
nc: 3
names: [2um, 4um, 10um]
splits:
  train: {2um: ..., 4um: ..., 10um: ..., background: ...}
```
La clé `background` documente le nombre de signaux de bruit embarqués mais n'apparaît pas dans `names`.

### Conséquence interne
- Les fichiers restent nommés `noise_{split}_{seq}.npy` pour rester traçables.
- Les labels correspondants sont vides (`.txt` vide).
- `NOISE_CLASS_ID = 3` est conservé comme *tag interne* uniquement pour la comptabilité et le nommage ; il n'est jamais écrit dans un fichier label.

---

## 3. Gestion du déséquilibre de classes

### Diagnostic initial (defaults précédents)
| Classe | Accepté | Acceptance |
|---|---|---|
| 2 um | 406 / 1202 | **34 %** |
| 4 um | 619 / 743 | 83 % |
| 10 um | 558 / 943 | 59 % |

Le 2 um est massivement sous-représenté à cause d'un SNR trop faible qui fait échouer le fit gaussien (`peak_not_localized`, `gaussian_fit_failed`). Ce déséquilibre biaiserait un détecteur YOLO qui apprendrait principalement sur 4 um et 10 um.

### Stratégie en 2 étages

#### Étage 1 — **Maximiser la récupération** (niveau signal processing)
On active par défaut les deux mécanismes de retry existants :

| Flag | Ancien défaut | Nouveau défaut | Effet |
|---|---|---|---|
| `--relaxed_peak_ratio` | `0` (off) | **`1.2`** | Réessaie les signaux rejetés pour `peak_not_localized` avec un seuil pic/bord plus permissif. |
| `--retry_gaussian` | `False` | **`True`** | Réessaie `gaussian_fit_failed` avec un `stddev` initial plus large (`N/5`) et `maxfev=20000`. |

Ces signaux "rattrapés" sont tagués `accepted_relaxed` dans `rejection_log.csv` pour rester auditables.

#### Étage 2 — **Oversampling par augmentation** (niveau dataset)
Après le split stratifié, on égalise **uniquement le split train** par augmentation. La cible par défaut est `max(accepted_counts)` : la classe majoritaire fixe le niveau, les autres rattrapent via des copies synthétiques.

**Augmentations appliquées** (une au hasard par copie) :

| Type | Paramètres | Effet sur labels |
|---|---|---|
| `amplitude` | facteur ∈ [0.85, 1.15] | aucun |
| `noise` | Gaussien additif, σ = (3–8 %)·std(signal) | aucun |
| `combined` | amplitude ∈ [0.9, 1.1] + bruit σ = (3–6 %)·std(signal) | aucun |

Les **bornes d'événement sont préservées** (aucun time-shift), donc les labels restent valides sans re-détection.

#### Pourquoi ces augmentations (et pas d'autres) ?
- **Pas de time-shift** : les signaux bruts ont déjà une dispersion naturelle de la position d'événement (les particules traversent le faisceau à des instants variables). Ajouter un shift introduirait des artefacts de bord (zero-padding) sans gain significatif, et obligerait à re-calculer les labels.
- **Pas de warping temporel** : changerait la largeur de l'événement → changerait la largeur réelle représentant la taille de particule. Destructif pour la sémantique de classe.
- **Pas de flip** : un signal OFI a une polarité physique liée à la direction de l'effet Doppler.
- **Amplitude + bruit gaussien** : conservent la structure fréquentielle du burst, simulent la variabilité de gain et de SNR. Suffisent pour la régularisation et fonctionnent même sur les signaux 2 um faibles.

#### Pourquoi augmenter UNIQUEMENT le train ?
1. **Pas de leakage** : si une copie augmentée se retrouve dans val/test, la métrique est gonflée artificiellement.
2. **Évaluation non biaisée** : val/test reflètent la distribution réelle des signaux bruts, ce qui rend les métriques comparables à un futur modèle entraîné autrement.
3. **Convention standard** : toute augmentation en deep learning est cantonnée au train.

Le split stratifié est appliqué **avant** l'augmentation, donc les RNG de split et d'augmentation sont indépendants et le test/val reste déterministe par `--seed`.

#### Pourquoi pas de class-weighting au lieu de l'oversampling ?
Les deux approches sont légitimes. J'ai privilégié l'oversampling parce que :
- Il rend le dataset autonome (pas besoin de passer des poids au trainer, pas de dépendance framework).
- Il augmente en même temps la **diversité apparente** de la classe minoritaire via les augmentations.
- Il est inspectable (`2um_train_aug_*.npy` sont visibles sur le disque, comptabilisés séparément dans `dataset.yaml` → clé `balancing.added_train`).

Le class-weighting reste possible au moment de l'entraînement si on constate un sur-ajustement aux copies augmentées.

---

## 4. Noise comme background : détail du traitement

- Les 305 fichiers `../P0/data/Noise/*.npy` sont chargés tels quels.
- Ils sont ajoutés à `all_samples` avec `cid = NOISE_CLASS_ID = 3` et `events = []`.
- Ils participent au split stratifié comme les autres (ratio 70/15/15).
- Ils **ne sont pas augmentés** (la classe background n'a pas besoin d'être balancée — 15-20 % du train est un ratio sain pour du hard-negative mining).
- Le fichier `.txt` correspondant est écrit **vide** → YOLO traite le signal comme background.
- Le nom du fichier `noise_{split}_{seq}.npy` reste explicite pour pouvoir filtrer ces échantillons à l'analyse.

---

## 5. Défauts retenus dans `generate_yolo_dataset.py`

| Argument | Défaut | Justification |
|---|---|---|
| `--relaxed_peak_ratio` | `1.2` | Récupère ~30 % de 2 um supplémentaires. |
| `--retry_gaussian` | `True` | Récupère une part des `gaussian_fit_failed`. |
| `--balance` | `True` | Oversample minoritaires dans train. |
| `--balance_target` | `0` (auto = max) | Zéro perte d'info majoritaire, minoritaires égalisent. |

Tous ces defaults peuvent être désactivés en CLI (`--no-retry_gaussian`, `--no-balance`, `--relaxed_peak_ratio 0`) pour comparer avec la baseline.

---

## 6. Recommandations d'entraînement

Une fois ce dataset produit :

1. **Architecture** : détecteur 1D custom (Conv1D backbone + tête d'ancrage 1D) ou bien convertir chaque signal en spectrogramme 2D (STFT) et utiliser un YOLOv8-nano standard.
2. **Loss** : BCE objectness + CE classification + IoU 1D sur les intervalles. Pas besoin de focal loss car le balancing a déjà égalisé les classes.
3. **Évaluation OOD** : sur `test/`, mesurer l'AUROC `noise_ood/auroc_msp` et `noise_ood/auroc_energy` en traitant les signaux `noise_*` comme OOD et les signaux particules comme ID. Les conventions courantes sont définies dans `AGENTS.md` et `.agents/skills/detseg-metrics/SKILL.md`.
4. **Déséquilibre résiduel** : si après entraînement le 2 um garde un rappel médiocre, envisager de combiner au class-weighting (weights inversement proportionnels à la fréquence *originale*, avant augmentation).
5. **Sanity check** : entraîner 1 epoch, vérifier que la loss décroît de façon homogène sur les 3 classes (via les logs par classe).

---

## 7. Ce qui n'est **pas** traité par ce design

- **Doublet labelling** : toujours supporté par `detect_events()` (deux entrées dans le même `.txt`), inchangé.
- **Segmentation temporelle fine** : non implémentée. Si besoin plus tard, il faudra produire un masque binaire par échantillon, pas juste les bornes.
- **Détection multi-particules dense** : au-delà de 2 événements par signal, le pipeline résiduel ne détecte rien. Hors-scope pour l'instant.
- **Transfer learning depuis images 2D** : incompatible avec un backbone Conv1D custom. Si on passe via spectrogramme, on peut réutiliser un YOLOv8 pré-entraîné.

---

## 8. Changelog

- **2026-04-07** : Passage à `nc=3`, activation par défaut de `--relaxed_peak_ratio 1.2` et `--retry_gaussian`, ajout du balancing par augmentation sur train, documentation de la stratégie.
