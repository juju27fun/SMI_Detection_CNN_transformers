# v2 vs v3 — audit comparatif

Sample : 50/classe × 3 classes = 150 signaux.
Seed : 42.
Seuil IoU matching : 0.3.

_Toutes les classes ont un recall_v3_vs_v2 ≥ 0.85 — objectif atteint._

## Résumé global

| Classe | n_total | v2 OK | v3 OK | ∩ | recall v3 | IoU p50 | Δcenter p50 |
|--------|---------|-------|-------|---|-----------|---------|-------------|
| 2um | 50 | 34 | 39 | 33 | 0.971 | 0.833 | 42 |
| 4um | 50 | 45 | 44 | 44 | 0.978 | 0.745 | 36 |
| 10um | 50 | 38 | 42 | 35 | 0.921 | 0.853 | 44 |
| **total** | **150** | **117** | **125** | **112** | **0.957** | **0.813** | **38** |

## Quartiles IoU sur les events matchés

| Classe | events matchés | IoU p25 | IoU p50 | IoU p75 | Δwidth p50 |
|--------|---------------|---------|---------|---------|------------|
| 2um | — | 0.728 | 0.833 | 0.909 | 304 |
| 4um | — | 0.658 | 0.745 | 0.883 | 326 |
| 10um | — | 0.787 | 0.853 | 0.914 | 210 |
| **global** | — | 0.698 | 0.813 | 0.908 | — |

## Nombre d'events détectés (total)

| Classe | v2 events | v3 events | ratio v3/v2 |
|--------|-----------|-----------|-------------|
| 2um | 37 | 43 | 1.162 |
| 4um | 72 | 64 | 0.889 |
| 10um | 42 | 47 | 1.119 |
| **global** | **151** | **154** | — |

## Différentielle "v2 only" (v3 rejette ce que v2 acceptait)

Signaux où v2 a au moins un event mais v3 n'en produit aucun. Le top-3 des raisons de rejet v3 est affiché par classe.

### Classe 2um (1 signaux v2-only)

- `no_peaks_found` : 1 (100.0 %)

### Classe 4um (1 signaux v2-only)

- `no_peaks_found` : 1 (100.0 %)

### Classe 10um (3 signaux v2-only)

- `all_peaks_rejected` : 2 (66.7 %)
- `no_peaks_found` : 1 (33.3 %)

## Différentielle "v3 only" (v3 attrape ce que v2 ratait)

Signaux où v3 a au moins un event mais v2 n'en produit aucun. Le top-3 des raisons de rejet v2 est affiché par classe.

### Classe 2um (6 signaux v3-only)

- `all_peaks_rejected` : 4 (66.7 %)
- `no_peaks_found` : 2 (33.3 %)

### Classe 4um (0 signaux v3-only)

_Aucun signal v3-only._

### Classe 10um (7 signaux v3-only)

- `all_peaks_rejected` : 4 (57.1 %)
- `no_peaks_found` : 3 (42.9 %)
