# Anki Revision Deck Generator

Ce dossier contient un générateur local de deck Anki pour la révision de la soutenance P1. Les fichiers Anki sont volontairement exclus de Git: ils sont personnels, générés, et peuvent devenir volumineux ou changer souvent.

## Fichiers locaux

- `create_anki_revision_csv.py`: génère les CSV de cartes à partir d'une liste de concepts intégrée au script.
- `create_anki_apkg.py`: transforme le CSV enrichi en paquet Anki `.apkg`.
- `anki_thesis_revision.csv`: CSV de base généré.
- `anki_thesis_revision_basic_manual_reversals.csv`: CSV généré avec des cartes inverses manuelles.
- `anki_thesis_revision_basic_manual_reversals.apkg`: paquet importable dans Anki.
- `.venv_anki_gen/`: environnement Python local utilisé pour installer `genanki`.

Ces fichiers sont ignorés par `.gitignore`; seul ce document doit rester versionné.

## Fonctionnement

1. Le script `create_anki_revision_csv.py` définit les sections du deck dans `SECTIONS`.
2. Chaque section devient un sous-deck sous `Thesis Defense::P1 Revision`.
3. Pour chaque concept, le script génère plusieurs cartes avec des templates:
   - définition du concept;
   - importance pour la soutenance;
   - place dans le pipeline;
   - risque si le concept est mal compris.
4. Le script complète chaque sous-deck jusqu'à au moins 25 cartes avec des drills oraux.
5. Des cartes inverses sélectionnées sont ajoutées via `MANUAL_REVERSALS`.
6. Deux CSV sont écrits:
   - `anki_thesis_revision.csv`;
   - `anki_thesis_revision_basic_manual_reversals.csv`.
7. Le script `create_anki_apkg.py` lit le CSV avec reversals, crée des notes `genanki`, conserve des GUID stables, puis écrit le fichier `.apkg`.

## Commandes

Créer ou activer un environnement local:

```bash
python3 -m venv .venv_anki_gen
. .venv_anki_gen/bin/activate
pip install genanki
```

Générer les CSV:

```bash
python create_anki_revision_csv.py
```

Générer le paquet Anki:

```bash
python create_anki_apkg.py
```

Importer ensuite `anki_thesis_revision_basic_manual_reversals.apkg` dans Anki.

## Schéma CSV

Le CSV contient les colonnes suivantes:

- `Deck`: nom du sous-deck Anki.
- `Front`: recto de la carte.
- `Back`: verso de la carte.
- `Tags`: tags Anki normalisés.
- `Difficulty`: catégorie de révision, par exemple `defense`, `core`, `pipeline`, `risk`, ou `reverse`.
- `Source`: référence textuelle vers la source de révision.

## Politique Git

Les decks, CSV, scripts locaux et environnements Anki sont ignorés pour éviter de versionner des artefacts générés. Si le générateur doit devenir un outil officiel du projet, il faudra le déplacer dans un dossier dédié, retirer les règles d'ignore correspondantes, et ajouter des dépendances reproductibles.
