# Projet de revision - Presentation du travail P1

Ce document sert de plan d'ideation pour organiser les revisions avant de
presenter le projet. L'objectif n'est pas de tout connaitre au niveau expert,
mais de pouvoir expliquer le pipeline, justifier les choix techniques, et
repondre proprement aux questions probables.

## 1. Vision Generale Du Projet

- Objectif physique : detecter des evenements de particules dans des signaux
  OFI/SMI 1D.
- Nature des donnees : signaux temporels `.npy`, souvent de longueur `16384`,
  parfois sous forme de longues sequences concatenees.
- Classes de particules : `2um`, `4um`, `10um`.
- Bruit : traite comme background dans le dataset, puis comme OOD pour
  l'evaluation.
- Difference entre classification, detection et segmentation.
- Pourquoi la detection est le bon compromis : elle donne a la fois le type de
  particule et la localisation temporelle de l'evenement.

## 2. Signal Processing

- Signal temporel 1D.
- Frequence d'echantillonnage.
- Fenetre temporelle.
- Suppression de l'offset DC.
- Filtrage passe-bande Butterworth.
- Bande Doppler.
- FFT.
- STFT et spectrogramme.
- Enveloppe du signal via transformee de Hilbert.
- Detection de pics.
- Ajustement gaussien.
- Largeur d'evenement, centre d'evenement, debut et fin.
- SNR.
- Decimation.
- Difference entre decimation globale et decimation par segments.
- Effet de la decimation sur la localisation temporelle, la vitesse
  d'inference et la performance.

## 3. Construction Du Dataset

- Format YOLO adapte au 1D : `class center width`.
- Coordonnees normalisees entre `0` et `1`.
- Conversion entre `[center, width]` et `[start, end]`.
- Fichiers labels vides pour les signaux background.
- Split train/val/test.
- Split stratifie.
- Data leakage.
- Augmentation uniquement sur le train.
- Oversampling des classes minoritaires.
- Augmentations utilisees : variation d'amplitude, bruit gaussien, combinaison.
- Pourquoi eviter time-shift, warping temporel et flip.
- Doublets : plusieurs evenements dans un meme signal.
- Audit dataset : verifier les labels, bornes, longueurs, distributions et
  erreurs de preprocessing.

## 4. Bases Deep Learning 1D

- Tenseur d'entree `(batch, channels, length)`.
- Conv1D.
- Kernel size.
- Stride.
- Padding.
- Dilation.
- Receptive field.
- BatchNorm1D.
- ReLU.
- Dropout.
- Residual connections.
- Bottleneck `1x1`.
- Global Average Pooling.
- Reseaux fully convolutional.
- Difference entre modele causal et non causal.

## 5. Prototype Particle Detector

- `MiniYOLO1D`.
- `TinyBackbone1D`.
- `ResBlock1D`.
- Backbone Conv1D hierarchique.
- Downsampling par strides.
- Dilation dans les blocs profonds.
- Detection head 1D.
- Anchors 1D.
- Grille de prediction.
- Sortie brute du modele : `(B, anchors, grid, channels)`.
- Signification des sorties : `tx`, `tw`, `objectness`, `class logits`.
- Decodage des predictions.
- Sigmoid pour le centre et l'objectness.
- Exponentielle pour la largeur.
- Softmax pour les classes.
- Seuil de confiance.
- NMS 1D.

## 6. YOLO 1D

- Principe YOLO : prediction dense sur une grille.
- Cellule responsable.
- Objectness.
- Classification.
- Regression de boite.
- Anchor-based vs anchor-free.
- Anchors 1D : largeurs typiques d'evenements.
- Matching anchor/ground truth.
- IoU 1D.
- Ignore threshold.
- Faux positifs et faux negatifs.
- Non-Maximum Suppression.
- Difference entre YOLO image 2D et YOLO signal 1D.

## 7. Losses Et Entrainement

- `BCEWithLogitsLoss` pour objectness.
- `CrossEntropyLoss` pour classification.
- MSE sur offset/largeur dans le prototype.
- IoU loss dans le benchmark plus avance.
- Pondération des termes : `lambda_box`, `lambda_obj`, `lambda_noobj`,
  `lambda_cls`.
- Desequilibre positif/negatif.
- Pourquoi les cellules sans objet dominent souvent la loss.
- Focal loss : notion utile meme si elle n'est pas centrale ici.
- Class weighting vs oversampling.
- Warmup.
- Cosine learning-rate scheduler.
- Plateau scheduler.
- Optimizer Adam/AdamW.
- Overfitting, underfitting et regularisation.

## 8. Metriques De Detection

- Precision.
- Recall.
- TP / FP / FN.
- IoU threshold.
- AP par classe.
- mAP.
- mAP@0.3, mAP@0.5, mAP@0.7.
- mAP mean.
- Matching prediction/ground truth.
- Effet du seuil de confiance sur precision et recall.
- Effet du NMS IoU threshold.
- Analyse par classe : `2um`, `4um`, `10um`.
- Analyse des erreurs de localisation : `Delta center`, `Delta width`,
  quartiles d'IoU.

## 9. Backbones Du Benchmark

Backbones a connaitre au moins conceptuellement :

- FCN1D : baseline convolutionnelle simple.
- ResNet1D : blocs residuels.
- TCN : convolutions dilatees, eventuellement causales.
- InceptionTime : branches multi-echelles.
- PatchTST : transformer sur patches temporels.
- Swin1D : transformer hierarchique a fenetres locales decalees.
- ConvNeXt1D : CNN modernise inspire des transformers.
- U-Net 1D : encodeur-decodeur pour segmentation.
- MS-TCN : segmentation temporelle multi-stage.

## 10. Swin1D Et Transformers

- Self-attention.
- Multi-head attention.
- Complexite quadratique de l'attention globale.
- Attention locale par fenetres.
- Shifted windows.
- Relative position bias.
- Patch embedding.
- Patch merging.
- Architecture hierarchique.
- LayerNorm.
- MLP block.
- Residual branch.
- DropPath / stochastic depth.
- LayerScale.
- Pourquoi Swin est plus scalable qu'un transformer global sur longues
  sequences.

## 11. Tetes De Detection Avancees

- YOLO head 1D anchor-free.
- FCOS head 1D.
- DETR head 1D.
- Difference anchor-based / anchor-free.
- Difference single-scale / multi-scale.
- FPN 1D.
- Centerness dans FCOS.
- Set prediction dans DETR.
- Hungarian matching.
- Pourquoi DETR n'a pas besoin de NMS.
- Queries DETR.
- Position encoding.

## 12. Segmentation

- Segmentation dense par echantillon.
- Classe background.
- Masque temporel.
- mIoU.
- Dice score.
- Pixel accuracy.
- Boundary F1.
- Conversion masque vers intervalles pour comparer a la detection.
- Difference entre metrique native segmentation et metrique commune mAP.

## 13. OOD Analysis

- In-distribution : signaux particules.
- Out-of-distribution : signaux `noise`.
- Pourquoi le bruit n'est pas une classe de particule.
- MSP : Maximum Softmax Probability.
- Energy score : base sur `-logsumexp(logits)`.
- AUROC.
- AUPR.
- FPR@95.
- Sens de polarite : MSP haut = plus ID ; Energy bas = plus ID.
- Pourquoi MSP peut echouer sur segmentation dense.
- OOD post-training vs OOD dans la loss.
- ODIN et Mahalanobis comme pistes avancees.
- Cosine distance : utile surtout pour analyser des embeddings/features, mais
  pas centrale dans l'implementation actuelle.

## 14. Experimentation Et Benchmark

- Seed.
- Repetabilite.
- Evaluation multi-seed.
- Checkpoint best validation.
- Leaderboard.
- Aggregation moyenne/ecart-type.
- Comparaison par backbone.
- Comparaison par facteur de decimation.
- Latence.
- Nombre de parametres.
- Memoire.
- Quantization INT8.
- Export ONNX.
- Pareto accuracy/latency/model size.
- Logs JSON et eventuellement W&B.

## 15. Points A Savoir Defendre

- Pourquoi detection plutot que classification ou segmentation.
- Pourquoi `noise` est background/OOD et pas une quatrieme classe.
- Pourquoi les fichiers labels du bruit sont vides.
- Pourquoi l'augmentation est limitee au train.
- Pourquoi oversampling plutot que class weighting.
- Pourquoi `2um` est plus difficile : SNR plus faible.
- Pourquoi le filtre passe-bande est important.
- Pourquoi mAP@0.5 est une metrique centrale.
- Pourquoi evaluer aussi mAP@0.3 et mAP@0.7.
- Pourquoi certains modeles convolutionnels peuvent battre des transformers sur
  signaux 1D.
- Pourquoi la decimation peut ameliorer la vitesse mais degrader la
  localisation.
- Pourquoi les segmenters peuvent avoir un comportement OOD contre-intuitif.

## 16. Priorite De Revision

1. YOLO 1D, labels `center/width`, IoU, NMS, mAP.
2. Signal processing : bandpass, FFT/STFT, Hilbert, fit gaussien.
3. Architecture : Conv1D backbone, detection head, anchors/anchor-free.
4. Dataset : background, split, augmentation, balancing, leakage.
5. OOD : MSP, Energy, AUROC, FPR@95.
6. Benchmark : FCN, ResNet, TCN, Inception, Swin, ConvNeXt, PatchTST.
7. Segmentation, DETR et FCOS si la discussion va vers les extensions.

## 17. Questions Probables Pendant La Presentation

- Pourquoi ne pas faire une classification simple du signal complet ?
- Pourquoi ne pas creer une classe `noise` ?
- Comment les bornes d'un evenement sont-elles generees ?
- Comment savoir si une prediction est correcte ?
- Que signifie mAP@0.5 ?
- Pourquoi utiliser un modele YOLO pour un signal 1D ?
- Quelle est la difference entre anchor-based et anchor-free ?
- Que mesure l'OOD ?
- Pourquoi MSP et Energy ne racontent pas toujours la meme chose ?
- Pourquoi le `2um` est-il plus difficile ?
- Quel est le compromis entre accuracy, latence et taille de modele ?
- Pourquoi comparer detection et segmentation avec une metrique commune ?
- Quelle architecture choisir pour un deploiement edge ?
- Qu'est-ce que la decimation change concretement ?
