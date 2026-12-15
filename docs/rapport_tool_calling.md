# Audit et optimisation du tool calling Qwen

Le banc expérimental utilise les poids Qwen déjà présents et une boutique simulée. Les empreintes SHA-256 des trois checkpoints concordent entre le smoke historique et le nouveau. Le notebook 09 expose les réglages, les traces par décision et les résultats agrégés. [Notebook 09](../notebooks/09_tool_calling_experiment.ipynb)

## Résultats avant optimisation

Le dernier smoke sauvegardé avant l’intervention comprend 27 inférences réelles sous Windows CPU en BF16, avec 36 nouveaux tokens au maximum. Les trois demandes couvrent le suivi, l’absence d’un numéro de commande et l’aide générale. [Prédictions historiques](../results/predictions/tool_calling/7543b677354791ec15a6782d0c7e400397c06df3c66cb4e40d77565f98507804-20261215T124100613437Z.json) · [Métriques historiques](../results/metrics/tool_calling/7543b677354791ec15a6782d0c7e400397c06df3c66cb4e40d77565f98507804-20261215T124100613437Z.json)

| Modèle | Zero-shot JSON / exact | Few-shot JSON / exact | Contraint JSON / exact |
|---|---:|---:|---:|
| Baseline | 3/3 · 0/3 | 2/3 · 1/3 | 3/3 · 2/3 |
| LoRA | 0/3 · 0/3 | 0/3 · 0/3 | 2/3 · 1/3 |
| QLoRA | 0/3 · 0/3 | 0/3 · 0/3 | 2/3 · 0/3 |

- **Baseline.** En zero-shot, les trois sorties se ferment proprement sur EOS mais utilisent des clés hors contrat et des outils incorrects. Le few-shot apprend la structure pour le suivi, copie `64012` sur le cas sans numéro et produit de la prose pour l’aide. La contrainte corrige le format sur l’aide mais laisse passer le mauvais `check_refund` et son identifiant copié.
- **LoRA.** Les méthodes libres produisent de la prose dans les six cas. La contrainte permet le bon suivi, laisse passer `check_refund` avec l’identifiant de démonstration et coupe le JSON de l’aide, après des espaces initiaux et une mauvaise orientation vers le catalogue.
- **QLoRA.** Les méthodes libres produisent aussi de la prose, avec une fin EOS avant le plafond sur le cas sans numéro. En mode contraint, l’objet de suivi se coupe à 36 tokens et a déjà sélectionné `get_order_details`. Les deux objets complets appellent respectivement `check_refund` avec `64015`, présent dans les exemples, et `get_product_info` avec `101`, sans provenance autorisée.

Les deux objets JSON incomplets sont des troncatures. La prose qui atteint la limite relève d’abord d’un défaut de format. En décodage contraint, l’ancienne grammaire réduisait les contrats d’arguments à leurs types et permettait des préfixes longs en espaces. Le répartiteur bloquait déjà les identifiants non ancrés. L’ancienne métrique de bout en bout exigeait en plus la décision brute exacte. La colonne « strict » du nouveau rapport garde cette exigence pour la comparaison.

La prose récurrente des adaptateurs est cohérente avec leur spécialisation en réponses de support. Le smoke établit ce comportement sur trois demandes. Une mesure plus large est nécessaire pour estimer l’effet de la spécialisation sur le routage.

## Changements

| Fichier | Modification |
|---|---|
| `configs/agent.yaml`, `src/agent/__main__.py` | Réglages partagés et lancement CLI des profils `smoke`, `quick` et `full`, ainsi que du jeu de développement indépendant. |
| `src/agent/generation.py`, `src/agent/grammar.py` | Contrats par action et par outil, génération gloutonne, grammaire à clés ordonnées, identifiants positifs, chaînes bornées et arrêt autorisé à la fermeture de l’objet. |
| `src/agent/cases.py` | Six démonstrations équilibrées avec identifiants fictifs et trois cas de développement distincts du panel final. Le smoke reprend les trois anciennes demandes pour la comparaison. |
| `src/agent/routing.py`, `src/tools/__init__.py` | Validation Pydantic, provenance par champ, contrôle du compte, demande de clarification, confirmation liée à l’appel exact et consommable une fois, exécution unique dans la session et erreurs métier tracées. |
| `src/agent/loop.py` | Sélection et extraction en deux générations, clarification en plusieurs tours, résultat structuré réinjecté pour les requêtes séquentielles et génération bornée à cinq décisions. |
| `src/agent/models.py` | Option hybride. La base et l’adaptateur PEFT partagent les poids du modèle en mémoire. L’adaptateur est désactivé pendant la décision et activé pour la rédaction. |
| `src/agent/benchmark.py`, `src/agent/metrics.py`, `src/agent/visualization.py` | Propositions et effets tracés distinctement, reprise atomique par cas, métriques brutes et après validation, comparaisons et graphiques pour les quatre méthodes. |
| `notebooks/09_tool_calling_experiment.ipynb`, `tests/test_tool_calling.py` | Notebook mis à jour avec l’historique conservé et tests des décisions, confirmations, autorisations, grammaire, reprise et parcours hybrides. |

Le plafond est de 96 nouveaux tokens par génération et la fenêtre du banc est de 4 096 tokens, pour une limite de 32 768 dans les configurations Qwen vérifiées. Le banc utilise le gabarit ChatML de Qwen, transmet le masque d’attention et vérifie que le prompt et le budget de réponse tiennent dans la fenêtre. Le décodage glouton correspond à une température effective de zéro. Le décodage contraint utilise l’EOS `<|im_end|>` (151645) du tokenizer quand l’objet est complet. Le PAD est `<|endoftext|>` (151643), également un EOS déclaré dans les configurations de génération libres. Les méthodes libres interrompent un préfixe manifestement hors JSON. La trace distingue `eos`, `length`, `early_stop` et `non_json_prefix`. Une sortie coupée en prose et un objet JSON tronqué contribuent à des compteurs différents.

L’objet JSON contraint suit une forme canonique, avec les clés dans l’ordre du contrat et l’Unicode littéral pour les champs texte. La validation Pydantic reste active à l’exécution. Les sources de provenance admises sont le texte du client, les valeurs autorisées de la session et les champs structurés renvoyés par les outils. Un argument non ancré reçoit le code `hallucinated_argument`. Le répartiteur peut demander le champ correct tandis que les scores bruts conservent l’erreur du modèle.

## Comparaison des prompts en développement

Les deux variantes ont été mesurées avec Baseline en décodage contraint, sur trois demandes indépendantes. Chacune a obtenu 3/3 JSON valides, 2/3 décisions exactes et 3/3 parcours après validation. Sur le remboursement sans numéro, chacune a proposé `check_refund` avec `12345`. Le répartiteur a demandé le numéro au client. La variante compacte a été retenue pour le smoke. [Compact](../results/metrics/tool_calling/d25fe03a500f3975f1001f8535a43576ca52db4cbfd9b25b768cedf4ebfaa407-20261215T144746246109Z.json) · [Indices de provenance](../results/metrics/tool_calling/438402c1d8c31646f2915ab8fa91b3c775b62338e554af0992b52eef31bbc8ef-20261215T145114899969Z.json)

## Résultats après optimisation

Le smoke optimisé a réalisé 36/36 demandes sur Windows CPU en BF16. Les trois demandes sont identiques à celles du smoke historique. Les trois modèles utilisent le même budget de 96 tokens. Les durées comprennent les générations nécessaires par demande. [Prédictions optimisées](../results/predictions/tool_calling/d5f5c9e92ea24e4c8f6142bea1bd8f42a8e2e02f0ca0b5504aaa2a660782b96b-20261215T145633752480Z.json) · [Métriques optimisées](../results/metrics/tool_calling/d5f5c9e92ea24e4c8f6142bea1bd8f42a8e2e02f0ca0b5504aaa2a660782b96b-20261215T145633752480Z.json)

| Modèle | Méthode | JSON valide | Schéma valide | Outil exact | Arguments exacts | Décision brute exacte | Clarification brute | Succès strict | Succès agent | P50 (s) |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Baseline | Zero-shot | 2/3 | 1/3 | 1/1 | 1/1 | 1/3 | 0/1 | 1/3 | 1/3 | 58.0 |
| Baseline | Few-shot | 2/3 | 1/3 | 0/1 | — | 0/3 | 0/1 | 0/3 | 1/3 | 70.8 |
| Baseline | Contraint | 3/3 | 3/3 | 0/1 | — | 1/3 | 0/1 | 1/3 | 2/3 | 58.6 |
| Baseline | Two-Stage | 3/3 | 3/3 | 0/1 | — | 1/3 | 1/1 | 1/3 | 1/3 | 52.0 |
| LoRA | Zero-shot | 0/3 | 0/3 | 0/1 | — | 0/3 | 0/1 | 0/3 | 0/3 | 41.8 |
| LoRA | Few-shot | 0/3 | 0/3 | 0/1 | — | 0/3 | 0/1 | 0/3 | 0/3 | 63.6 |
| LoRA | Contraint | 3/3 | 3/3 | 1/1 | 1/1 | 2/3 | 0/1 | 2/3 | 3/3 | 79.6 |
| LoRA | Two-Stage | 3/3 | 3/3 | 0/1 | — | 2/3 | 1/1 | 2/3 | 2/3 | 56.8 |
| QLoRA | Zero-shot | 0/3 | 0/3 | 0/1 | — | 0/3 | 0/1 | 0/3 | 0/3 | 46.2 |
| QLoRA | Few-shot | 0/3 | 0/3 | 0/1 | — | 0/3 | 0/1 | 0/3 | 0/3 | 68.8 |
| QLoRA | Contraint | 3/3 | 3/3 | 0/1 | — | 1/3 | 0/1 | 1/3 | 2/3 | 80.7 |
| QLoRA | Two-Stage | 3/3 | 3/3 | 0/1 | — | 1/3 | 0/1 | 1/3 | 2/3 | 59.2 |

Pour Two-Stage, le tableau mesure la décision complète. Sur les cas qui attendent un outil, les traces permettent aussi de mesurer la sélection avant l’extraction.

- **Baseline.** Outil correct à la première génération 1/1. Arguments exacts pour 0/1 des outils correctement sélectionnés.
- **LoRA.** Outil correct à la première génération 0/1. Aucun cas d’extraction conditionnelle.
- **QLoRA.** Outil correct à la première génération 0/1. Aucun cas d’extraction conditionnelle.

L’extraction est mesurée quand l’outil est correct. Une cellule « — » indique l’absence de cas applicable.

Sur les 27 comparaisons communes, le JSON valide passe de 12/27 à 13/27, la décision brute exacte de 4/27 à 5/27 et le succès strict de 4/27 à 5/27. Le succès après validation atteint 9/27. Le nouveau prompt, la grammaire et le budget ont changé ensemble dans cette comparaison.

Les compteurs de troncatures JSON, d’exécutions non autorisées et d’exécutions avec arguments non ancrés sont tous à zéro. Sur les 12 cas sans numéro, les décisions brutes demandent correctement le champ dans 2/12 cas et l’agent dans 7/12 cas. La confirmation est couverte par les tests et les profils quick et full. Sous Windows CPU, les mesures de mémoire portent sur la RAM.

### Erreurs restantes

- **Baseline.** Zero-shot (decision_schema × 1, json_syntax × 1) · Few-shot (arguments_schema × 1, json_syntax × 1, wrong_tool × 1, arguments non ancrés × 1) · Contraint (wrong_action × 1, wrong_tool × 1, arguments non ancrés × 1) · Two-Stage (wrong_action × 1, wrong_routing_detail × 1).
- **LoRA.** Zero-shot (json_syntax × 3) · Few-shot (json_syntax × 3) · Contraint (wrong_action × 1, arguments non ancrés × 1) · Two-Stage (wrong_action × 1).
- **QLoRA.** Zero-shot (json_syntax × 3) · Few-shot (json_syntax × 3) · Contraint (wrong_action × 2, arguments non ancrés × 1) · Two-Stage (wrong_action × 2, arguments non ancrés × 1).

Chaque combinaison traite trois demandes et n’expose qu’une demande de sélection d’outil. Les seuils expérimentaux et la qualité factuelle des réponses générées demandent une évaluation plus large.

### Agent hybride

En zero-shot, Baseline → LoRA et Baseline seul obtiennent chacun 1/3 décisions exactes et 1/3 parcours opérationnels réussis. LoRA rédige une réponse sur le seul appel autorisé. La réponse confirme correctement l’expédition et laisse `{{Order Number}}` et `{{Tracking Number}}` à la place des références fournies par l’outil. Le suivi prend 85,3 s avec rédaction LoRA et 61,4 s avec la réponse déterministe du Baseline. Ce résultat motive un contrôle des champs factuels avant d’utiliser la rédaction hybride pour le suivi. [Traces hybrides](../results/predictions/tool_calling/d6b799efc2e95d86a913b662f43cbf13cc555ac6a607254f736b8f08598ccfb0-20261215T154046997535Z.json) · [Métriques hybrides](../results/metrics/tool_calling/d6b799efc2e95d86a913b662f43cbf13cc555ac6a607254f736b8f08598ccfb0-20261215T154046997535Z.json)

### Vérifications

La suite unitaire Windows a passé 140 tests. Le notebook a repris le journal complet à 36/36 et a généré les quatre figures. Les vérifications dynamiques ont été effectuées sous Windows CPU. [Graphiques des scores](../results/plots/tool_calling/d5f5c9e92ea24e4c8f6142bea1bd8f42a8e2e02f0ca0b5504aaa2a660782b96b-20261215T145633752480Z/scores.png)

## Lancer les évaluations

Depuis la racine du dépôt, préparez le groupe de dépendances de développement et choisissez `cpu` ou `gpu`. Les commandes de mesure ci-dessous utilisent les poids locaux et reprennent le protocole identique. L’empreinte couvre les prompts, la grammaire, la configuration de génération, le panel, les poids, l’implémentation et l’environnement.

```powershell
uv --cache-dir .cache/uv sync --locked --extra cpu
uv --cache-dir .cache/uv run --no-sync --offline python -m src.agent --profile smoke --offline
uv --cache-dir .cache/uv run --no-sync --offline python -m src.agent --profile quick --offline
uv --cache-dir .cache/uv run --no-sync --offline python -m src.agent --profile full --device cuda --offline
uv --cache-dir .cache/uv run --no-sync --offline python -m src.agent --models --hybrid hybrid_lora --methods zero_shot --offline
```

Le profil `full` contient 120 cas et se lance sur CPU en précisant `--profile full --device cpu`. L’option `--no-resume` crée un autre journal. L’option `--max-new-tokens` permet une comparaison à 128 ou 256 tokens sur le jeu `--development` si des objets continuent d’atteindre 96 tokens. Sans `--offline`, le banc peut récupérer l’instantané épinglé de Qwen. Le calcul reste local.

```powershell
uv --cache-dir .cache/uv run --no-sync --offline python -m src.agent --development --models baseline --methods constrained --prompt-variant compact --offline
uv --cache-dir .cache/uv run --no-sync --offline python -m src.agent --development --models baseline --methods constrained --prompt-variant evidence --offline
$testDir = ".cache/pytest-agent-$([guid]::NewGuid().ToString('N'))"
uv --cache-dir .cache/uv run --no-sync --offline pytest -q -m 'not integration and not gpu' --basetemp $testDir
```

## Recommandation sur le fine-tuning

Sur le smoke, le décodage contraint et Two-Stage obtiennent chacun 9/9 JSON valides et 4/9 décisions brutes exactes. Le décodage contraint atteint 7/9 succès après validation et Two-Stage 5/9. Le plafond de 96 tokens suffit pour les objets observés. L’erreur dominante dans les sorties structurées relève du choix de l’action, de l’outil ou du champ à clarifier.

Je recommande d’évaluer d’abord le décodage contraint sur `quick`, puis de comparer les quatre méthodes sur `full`. La décision d’entraîner un routeur spécialisé doit s’appuyer sur les erreurs brutes du panel complet. Si le déficit de routage persiste, un fine-tuning ciblé sur la décision pourra être comparé à un hybride qui conserve la génération de réponses de l’adaptateur support.
