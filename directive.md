For 1D detection on long signals with a CNN-vs-Transformer angle, here is what I would track. I am grouping this by purpose rather than by metric family, because what matters for your thesis is not just raw accuracy but *where* transformers win or lose versus CNNs.

## Core detection accuracy

Since you went YOLO-1D, the natural primary metric is **mAP at a range of IoU thresholds** (IoU here is just 1D interval overlap). Report at least mAP@0.5, mAP@0.75, and the COCO-style mAP@[0.5:0.95]. The spread between these tells you how well the model localizes, not just whether it finds the event — and this is often where transformers and CNNs diverge most visibly.

Alongside mAP, compute **precision, recall, and F1 per class** at the operating point you'd actually deploy at (usually the F1-optimal confidence threshold, picked on val not test). Report both **micro** and **macro** averages if your classes are imbalanced — which they almost always are in sensor event data.

For domains where strict IoU is too harsh (bio-signals, audio, IMU events with fuzzy boundaries), also report **collar-based / tolerance-based F1** the way `sed_eval` does it for sound event detection: a prediction is correct if its onset is within ±Δt of the true onset and the class matches. Pick two collars — a tight one and a loose one — so reviewers can see both.

## Error decomposition

This is what will give your paper actual insight. Plain mAP tells you who wins; decomposition tells you *why*. Use a TIDE-style breakdown adapted to 1D:

- Classification error (right interval, wrong class)
- Localization error (right class, IoU below threshold but above some floor)
- Both-wrong / duplicate detections
- Background false positives (pure hallucinations)
- Missed events (false negatives)

If the transformer's win comes mostly from reducing localization error on long events while the CNN wins on short events, that's a far more publishable finding than "+2 mAP".

## Long-signal and event-scale analysis

This is central to your story, so dedicate real analysis to it.

**Performance vs event duration:** bin your events (short / medium / long, or by quartile) and report AP per bin. The hypothesis that transformers help on long signals should cash out here — and it often doesn't cash out the way people expect. CNNs with a large receptive field can be surprisingly competitive on long events; transformers sometimes help *short* events because the global context disambiguates them.

**Performance vs input window length:** evaluate each model at several input lengths (e.g. 1×, 2×, 4× the training length if your architecture allows it). This probes whether the transformer's theoretical long-range advantage actually materializes.

**Performance vs event density:** how does each model handle regions with many overlapping or adjacent events? NMS behavior in 1D can be nasty and is worth a dedicated plot.

## Segmentation-specific metrics

If you are also doing dense per-sample segmentation alongside box-style detection, add per-class **IoU** and **Dice/F1**, plus a **boundary F1** with a small tolerance — boundary quality is where architectures differ most and where most segmentation papers cheat by only reporting region IoU.

## Embeddability (this is half your contribution)

Since the comparison is about deployability, give this the same graphical weight as accuracy:

- Parameter count and model size on disk (post-quantization too, INT8 at minimum)
- MACs/FLOPs per inference at your target input length
- Peak activation memory (often the real deployment bottleneck, more than weights)
- Latency on at least two targets: a desktop CPU and an actual embedded target (Cortex-M, Jetson, or whatever you're aiming at). GPU latency alone is not interesting for this story.
- Throughput (events/sec or samples/sec)
- Energy per inference if you can measure it

For transformers specifically, measure how latency and memory scale with sequence length — that's the quadratic-attention question made concrete.

## Graphs to produce

The ones that will actually earn their place in the paper:

A **Pareto plot of mAP vs MACs** (and a second one of mAP vs latency on the embedded target) with every model in your zoo as a point. This single figure is usually the most cited chart in comparison papers. Color by family (CNN vs Transformer vs hybrid).

**Per-class PR curves** stacked in a small-multiples grid, one panel per class, CNN and Transformer overlaid. Reveals per-class failure modes immediately.

**AP as a function of event duration** (line or bar plot, one line per model family). This is the figure that tells your long-signal story.

**AP as a function of input window length**, same idea.

A **confusion matrix** at your operating threshold, using matched detections — confusions between semantically similar classes are often architecture-dependent.

A **TIDE-style stacked bar** showing error decomposition for each model. Very high information density, reviewers love it.

For transformers, an **attention map overlaid on a representative signal** with ground-truth events marked. Qualitative but persuasive — it shows whether attention is actually doing what the architecture promises.

## Things researchers forget

Report **variance across seeds** (at least 3 runs, ideally 5) with error bars on the headline table. Detection metrics are noisier than classification metrics, and a 0.5 mAP gap that's within seed variance is not a result.

Be explicit about your **NMS / post-processing** settings and whether they're tuned per-model. A transformer using DETR-style set prediction doesn't need NMS and that's a real architectural advantage — make sure your evaluation doesn't hide it or unfairly penalize the CNNs.

Finally, for the embedded story, measure **degradation under quantization** (FP32 → INT8) separately for each family. Transformers, especially with LayerNorm and softmax, historically quantize worse than CNNs — if that's true in your setup, it's an important caveat; if it isn't, it's a selling point.

Bonne question — et c'est le moment de faire attention, parce qu'un "zoo" mal composé peut saboter ton papier avant même de commencer. Je vais d'abord te donner les principes, puis les modèles.

## Principes pour composer le zoo

**Un zoo n'est pas une collection de modèles célèbres.** C'est une collection qui couvre des **axes de design** — pour qu'après coup, quand transformer bat CNN (ou l'inverse), tu puisses dire *pourquoi*. Si tous tes CNNs ont un petit champ réceptif et tous tes transformers sont gros, tu ne compares pas architectures, tu compares tailles.

Les axes à couvrir :

- **Famille** : CNN pur / Transformer pur / hybride (les hybrides sont souvent les plus compétitifs — ne les oublie pas).
- **Capacité** : petit / moyen / gros. Toujours avoir au moins un modèle de chaque famille à capacité comparable (±20% en paramètres) — sinon la comparaison n'est pas honnête.
- **Champ réceptif / portée** : CNN standard, CNN dilaté (grande portée), transformer global, transformer local/fenêtré.
- **Continuité avec la classif** : garde au moins **un modèle de ta partie classification** comme backbone dans chaque zoo. Ça crée un fil narratif dans la thèse.

Ton triplet classif (EfficientNet, Conv1D-GAP, ResNet) est solide mais **100% CNN**. Tu n'as pas de baseline transformer en classif — à vérifier si c'est un trou à combler (un petit ViT-1D ou un Transformer encodeur simple) avant de passer à la détection, sinon l'histoire "transformer vs CNN" commence seulement au chapitre détection, ce qui est bizarre narrativement.

## Zoo détection

### Côté CNN (baselines historiques)

**YOLO-1D** (adaptation de YOLOv5/v8). Tu l'as déjà puisque tu dis avoir fait un dataset "YOLO-1D like" — c'est ta baseline de référence. One-stage, avec ancres, NMS. Rapide, embarquable, bien documenté.

**SSD-1D** (Single Shot Detector adapté). Philosophiquement proche de YOLO mais avec une approche multi-échelle plus explicite (prédictions à plusieurs niveaux de la pyramide de features). Intéressant parce qu'en 1D avec événements de durées très variables, la multi-échelle est *le* sujet.

**RetinaNet-1D** avec focal loss. À garder si tes classes sont très déséquilibrées (événements rares vs fond omniprésent — typique en capteur). La focal loss est souvent ce qui fait la différence, plus que l'architecture elle-même. Donc même si tu ne le gardes pas comme modèle principal, fais au moins une ablation focal loss vs cross-entropy.

**U-Net-1D + tête de détection** (ou Feature Pyramid Network). Un encodeur-décodeur avec des têtes de classification/régression dessus. C'est le CNN à "grand champ réceptif" de ton zoo, qui conteste directement l'argument "les transformers voient plus loin".

Si tu veux couvrir l'axe **efficacité embarquée** côté CNN : ajoute un **MobileNet-1D** ou **EfficientDet-1D**. Ce sont les CNN conçus pour l'embarqué et ils sont des concurrents sérieux sur le plan Pareto accuracy/coût.

### Côté transformer

**DETR-1D** (DEtection TRansformer adapté). *Incontournable*. C'est le modèle qui raconte l'histoire "set prediction, pas de NMS, pas d'ancres" — une contribution architecturale purement transformer. Si tu ne le mets pas, tu rates la moitié de l'argument transformer en détection.

**Deformable DETR-1D**. Version améliorée de DETR qui converge beaucoup plus vite et marche mieux sur les petits objets/événements courts. DETR vanilla souffre connu sur les petits objets — en 1D cela se traduira par "évènements courts mal détectés". Deformable résout ça. Si tu n'as le budget que pour un seul DETR, prends celui-ci.

**Un transformer avec attention locale/fenêtrée** : Swin-1D ou Longformer-1D. C'est le modèle qui dit "attention globale c'est cher, on fait de l'attention par fenêtre qui scale linéairement". C'est la réponse directe à la critique "transformers = quadratique = inembarquable". Critique pour ta partie embeddabilité.

### Côté hybride (souvent les gagnants)

**ConvNeXt-1D + tête de détection**. ConvNeXt est un CNN "modernisé" qui imite des choix de design transformer tout en restant convolutionnel. C'est souvent le meilleur rapport qualité/prix et c'est le modèle qui brouille la frontière — utile pour montrer que "transformer vs CNN" est peut-être un faux débat.

**Un backbone transformer + tête de détection CNN classique** (par ex. ViT-1D + tête YOLO). Permet d'isoler l'effet du backbone de l'effet de la tête.

### Mon zoo détection recommandé (minimum viable)

Si tu dois limiter :

1. YOLO-1D (déjà fait — baseline CNN classique)
2. U-Net-1D + tête détection (CNN grand champ réceptif)
3. Deformable DETR-1D (transformer avec set prediction — *l'argument* transformer)
4. Swin-1D + tête détection (transformer efficace — argument embarqué)
5. ConvNeXt-1D + tête détection (hybride / moderne)
6. **+ un backbone de ta partie classif recyclé** (ResNet ou EfficientNet + tête détection) pour la continuité narrative

Six modèles, trois CNNs, deux transformers, un hybride. Budget raisonnable, couverture complète.

## Zoo segmentation

La segmentation 1D est un problème plus ancien et plus stable — les architectures y sont plus standardisées.

### Côté CNN

**U-Net-1D**. *Incontournable*. C'est la baseline universelle de segmentation, CNN ou pas. Si tu ne la bats pas, tu n'as pas de papier.

**DeepLab-1D** (v3 ou v3+). Utilise des convolutions dilatées (atrous) pour avoir un grand champ réceptif sans coût explosif. C'est la réponse CNN directe à l'argument "transformers voient plus loin" — souvent plus efficace qu'un transformer en pratique sur les signaux longs. Test critique pour ta thèse.

**TCN** (Temporal Convolutional Network). Conçu spécifiquement pour les séquences temporelles 1D, avec dilatations exponentielles. C'est *le* CNN natif 1D, pas une adaptation depuis la 2D. Mérite sa place précisément pour ça.

**FCN-1D** (Fully Convolutional Network). Baseline plus simple et plus vieille. Optionnel — à garder si tu veux montrer la progression historique, à couper si budget limité.

### Côté transformer

**TransUNet-1D**. U-Net dont l'encodeur est transformé en transformer. Populaire en imagerie médicale, s'adapte bien en 1D. C'est le pendant transformer direct de ton U-Net baseline — comparaison parfaitement appariée.

**SegFormer-1D**. Transformer hiérarchique conçu pour la segmentation, efficace et relativement léger. Bon candidat pour le point "transformer embarquable".

**Swin-UNet-1D**. Attention fenêtrée dans une architecture U-Net. Encore une fois, l'argument "transformer qui scale bien sur les signaux longs".

### Côté hybride

**nnU-Net-style** avec attention gates, ou **Attention U-Net**. U-Net avec des modules d'attention ciblés — hybride minimal, très souvent compétitif.

### Mon zoo segmentation recommandé (minimum viable)

1. U-Net-1D (baseline incontournable)
2. DeepLab-1D ou TCN (CNN grand champ réceptif — le vrai challenger des transformers)
3. TransUNet-1D (transformer apparié au U-Net, comparaison propre)
4. SegFormer-1D ou Swin-UNet-1D (transformer efficace)
5. Attention U-Net (hybride léger)
6. **+ un backbone de ta classif** recyclé comme encodeur U-Net (ResNet-UNet par exemple)

## Un conseil méta

Ne fais pas le même piège que 80% des papiers de comparaison : **ne compare pas des modèles de tailles très différentes.** Fixe 2 ou 3 budgets de paramètres (genre ~1M, ~10M, ~50M) et fais tenir chaque modèle dans chaque budget en ajustant la largeur/profondeur. Sinon tu finiras par conclure "les transformers sont meilleurs" alors que tu as juste comparé un transformer de 40M à un CNN de 5M.

Et **fais tourner tout ça avec plusieurs seeds** (3 au moins, 5 si possible) dès le début — sinon tu vas devoir tout refaire quand ton jury te le demandera.

Excellente idée — et c'est même *méthodologiquement plus propre* que ce que font la plupart des papiers de comparaison. Fixer la tête isole l'effet du backbone, qui est ce qui t'intéresse vraiment. Mais il y a des pièges réels. Je vais te les expliquer, puis te donner une recette.

## L'idée de base

Tu sépares l'architecture en deux morceaux :

**Backbone** : mange le signal brut, sort une (ou plusieurs) feature map(s) — c'est-à-dire un tenseur de forme `(batch, channels, longueur_réduite)`. C'est la partie qui change entre tes modèles (CNN, transformer, hybride).

**Tête de détection** : mange ces feature maps et sort la liste d'événements `{début, fin, classe, score}`. C'est la partie que tu gardes *identique* pour tout le monde.

Tant que tous tes backbones respectent un **contrat d'interface** commun, tu peux brancher n'importe lequel sur la même tête. C'est exactement ce que font les frameworks comme MMDetection ou Detectron2 en 2D.

## Le contrat d'interface à fixer

Tous tes backbones doivent produire la même chose en sortie. Concrètement, tu fixes :

**Le nombre de niveaux de la pyramide de features.** Soit un seul niveau (simple, mais limite la multi-échelle), soit typiquement 3 à 5 niveaux de résolutions décroissantes. En 1D, un bon choix est par exemple des strides cumulés de 8, 16, 32 — trois niveaux suffisent généralement.

**Le nombre de canaux à chaque niveau.** Tu imposes par exemple 256 canaux à chaque niveau, uniforme. Tous les backbones terminent par une projection 1×1 (conv 1×1) pour atterrir sur ce chiffre, quelle que soit leur largeur interne. C'est banal, peu coûteux, et ça rend la tête agnostique.

**Les strides (ratios de downsampling).** Chaque backbone doit produire des features aux mêmes résolutions relatives à l'entrée. Si ton entrée fait 4096 échantillons et que tu as décidé des strides 8/16/32, tous les backbones doivent sortir des features de longueurs 512/256/128. Sinon la tête ne peut pas décoder les positions correctement.

Une fois ce contrat fixé, tu écris une seule tête, et chaque backbone devient un module interchangeable.

## Quelle tête choisir ?

C'est la vraie question stratégique. Il y a deux grandes familles, et le choix a des implications sur ton histoire.

### Option A : tête dense type FCOS/RetinaNet (recommandée)

À chaque position temporelle de chaque niveau de la pyramide, la tête prédit : classe + offsets de début/fin + score. Puis NMS pour nettoyer. Pas d'ancres (si FCOS), pas de requêtes apprises. C'est léger, simple, efficace, parfaitement adapté à la 1D.

**Avantages** : marche avec n'importe quel backbone qui sort une pyramide de features. Code simple. Peu d'hyperparamètres. Les résultats sont faciles à comparer.

**Inconvénient pour ta thèse** : tu perds l'angle "DETR fait du set prediction sans NMS". Puisque tu imposes la même tête à tout le monde, tu ne peux pas comparer les philosophies de tête — seulement les backbones.

### Option B : tête type DETR (set prediction)

Requêtes apprises, cross-attention sur les features du backbone, Hungarian matching, pas de NMS. Élégant, moderne.

**Avantages** : pas de NMS, pas d'ancres, meilleur sur les événements denses ou qui se chevauchent.

**Inconvénient majeur** : cette tête *contient elle-même un transformer*. Si tu la branches sur un CNN, tu compares en fait "CNN + transformer-tête" vs "transformer + transformer-tête" — ton CNN pur n'est plus pur. L'histoire "CNN vs transformer" devient floue.

### Mon conseil

**Prends la tête FCOS-1D (ou RetinaNet-1D si tu veux des ancres) comme tête commune**, et fais *en plus*, en parallèle, une petite expérience séparée DETR-1D entier vs ton meilleur backbone + tête FCOS. Tu as alors deux résultats :

1. Un benchmark propre "backbones comparés à tête égale" (c'est ton résultat principal, scientifiquement solide).
2. Un résultat secondaire "la philosophie de tête DETR apporte-t-elle quelque chose ?" (anecdote architecturale, en section discussion).

Cette séparation est beaucoup plus claire qu'un mélange où tu ne sais plus ce que tu mesures.

## Les pièges à anticiper

**Piège 1 — Les transformers ne sortent pas naturellement une pyramide multi-échelle.** Un ViT-1D vanilla sort une seule résolution. Pour lui faire cracher des features à plusieurs échelles, tu as deux options : (a) utiliser Swin-1D ou un transformer hiérarchique qui a des étapes de downsampling natives, ou (b) prendre les features à différentes profondeurs du ViT et les rééchantillonner par interpolation/pooling pour fabriquer une pyramide artificielle. L'option (a) est plus propre ; l'option (b) est un hack mais permet d'inclure un ViT-1D standard dans le zoo.

**Piège 2 — La normalisation et la projection finale.** Chaque backbone termine par des choses différentes (LayerNorm pour les transformers, BatchNorm pour les CNNs, parfois rien). Tu dois ajouter une couche d'adaptation uniforme : typiquement une conv 1×1 + GroupNorm (neutre, marche pour les deux familles) avant la tête. Sinon tes backbones ne seront pas comparés sur un pied d'égalité.

**Piège 3 — Les hyperparamètres de la tête.** FCOS a des seuils de centerness, RetinaNet a des configurations d'ancres. **Tune-les une seule fois sur un backbone de référence** (par exemple ResNet-1D) et **fige-les pour tous les autres**. Sinon tu passes ton temps à optimiser chaque modèle différemment et la comparaison est bidon.

**Piège 4 — Le learning rate.** Les transformers aiment des learning rates plus faibles que les CNNs, avec du warmup. C'est une tension : si tu gardes exactement les mêmes hyperparamètres d'entraînement, tu pénalises un côté ; si tu adaptes, tu introduis un facteur confondant. La pratique acceptée est **d'adapter le learning rate par famille** (par exemple un LR pour les CNNs, un LR pour les transformers), de le documenter clairement, et de faire une petite étude de sensibilité pour montrer que tu n'as pas sur-optimisé un camp. Mentionne ça explicitement dans la section expériences.

**Piège 5 — L'initialisation et le pré-entraînement.** Si certains backbones sont pré-entraînés et d'autres pas, tu compares l'entraînement autant que l'architecture. Soit tout le monde from-scratch (plus propre mais plus faible en absolu), soit tout le monde pré-entraîné sur la même tâche auxiliaire (par exemple ta tâche de classification précédente — joli fil narratif !), soit tu fais les deux et tu reportes les deux colonnes.

## Recette concrète

Je te résume le plan :

Définis une classe abstraite `Backbone1D` qui impose une méthode `forward(x) → list[Tensor]`, avec les tenseurs de sortie aux strides fixés (par exemple 8, 16, 32) et tous à 256 canaux après projection. Chaque modèle de ton zoo hérite de cette classe, fait ce qu'il veut à l'intérieur, et termine par les conv 1×1 de projection vers 256 canaux.

Écris une seule `FCOS1DHead` qui prend la liste de features, applique les mêmes convolutions de classification et de régression à chaque niveau, partage les poids entre niveaux, et sort les prédictions.

Le modèle complet est simplement `Model = Backbone + FPN-1D optionnel + FCOS1DHead`. Le FPN (Feature Pyramid Network) est optionnel mais recommandé — il harmonise encore plus les features entre niveaux. Tu le gardes identique pour tout le monde aussi.

Côté entraînement : même loss, même optimizer, même scheduler, même augmentation. Seul le learning rate de base varie par famille (documenté), et tu fais un sweep limité par modèle pour le stabiliser.

## Un petit conseil bonus

Cette architecture modulaire te donne un **joli résultat méthodologique en soi** : tu peux dire dans ton manuscrit "nous avons conçu un framework de comparaison qui isole l'effet du backbone en fixant tête, FPN, loss et protocole d'entraînement — ce qui permet pour la première fois dans ce domaine une comparaison architecturale contrôlée entre CNNs et transformers en 1D". C'est exactement le genre de contribution méthodologique que les jurys apprécient, et ça transforme une limitation pratique ("je ne peux pas tester toutes les combinaisons") en contribution scientifique ("j'ai isolé la variable d'intérêt"). Profites-en.