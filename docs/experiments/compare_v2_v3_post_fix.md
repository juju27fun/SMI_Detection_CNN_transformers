# v2 vs v3 — audit comparatif

Sample : 50/classe × 3 classes = 150 signaux.
Seed : 42.
Seuil IoU matching : 0.3.

_Toutes les classes ont un recall_v3_vs_v2 ≥ 0.85 — objectif atteint._

## Résumé global

| Classe | n_total | v2 OK | v3 OK | ∩ | recall v3 | IoU p50 | Δcenter p50 |
|--------|---------|-------|-------|---|-----------|---------|-------------|
| 2um | 50 | 34 | 33 | 31 | 0.912 | 0.653 | 38 |
| 4um | 50 | 45 | 43 | 43 | 0.956 | 0.785 | 34 |
| 10um | 50 | 38 | 34 | 33 | 0.868 | 0.693 | 41 |
| **total** | **150** | **117** | **110** | **107** | **0.915** | **0.738** | **36** |

## Quartiles IoU sur les events matchés

| Classe | events matchés | IoU p25 | IoU p50 | IoU p75 | Δwidth p50 |
|--------|---------------|---------|---------|---------|------------|
| 2um | — | 0.559 | 0.653 | 0.730 | 647 |
| 4um | — | 0.732 | 0.785 | 0.844 | 192 |
| 10um | — | 0.636 | 0.693 | 0.756 | 488 |
| **global** | — | 0.650 | 0.738 | 0.821 | — |

## Nombre d'events détectés (total)

| Classe | v2 events | v3 events | ratio v3/v2 |
|--------|-----------|-----------|-------------|
| 2um | 37 | 36 | 0.973 |
| 4um | 72 | 61 | 0.847 |
| 10um | 42 | 36 | 0.857 |
| **global** | **151** | **133** | — |

## Différentielle "v2 only" (v3 rejette ce que v2 acceptait)

Signaux où v2 a au moins un event mais v3 n'en produit aucun. Le top-3 des raisons de rejet v3 est affiché par classe.

### Classe 2um (3 signaux v2-only)

- `all_peaks_rejected` : 2 (66.7 %)
- `no_peaks_found` : 1 (33.3 %)

### Classe 4um (2 signaux v2-only)

- `no_peaks_found` : 1 (50.0 %)
- `all_peaks_rejected` : 1 (50.0 %)

### Classe 10um (5 signaux v2-only)

- `all_peaks_rejected` : 4 (80.0 %)
- `no_peaks_found` : 1 (20.0 %)

## Différentielle "v3 only" (v3 attrape ce que v2 ratait)

Signaux où v3 a au moins un event mais v2 n'en produit aucun. Le top-3 des raisons de rejet v2 est affiché par classe.

### Classe 2um (2 signaux v3-only)

- `all_peaks_rejected` : 2 (100.0 %)

### Classe 4um (0 signaux v3-only)

_Aucun signal v3-only._

### Classe 10um (1 signaux v3-only)

- `all_peaks_rejected` : 1 (100.0 %)
