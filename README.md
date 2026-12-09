# E-Commerce-Support-AI

Ce projet vise à spécialiser Qwen2.5-1.5B-Instruct pour répondre aux demandes de support client e-commerce. Il comparera le modèle de base à deux variantes adaptées avec LoRA et QLoRA.

- Modèle de base — [Qwen2.5-1.5B-Instruct](https://huggingface.co/Qwen/Qwen2.5-1.5B-Instruct)
- Corpus — [Bitext Customer Support LLM Chatbot Training Dataset](https://huggingface.co/datasets/bitext/Bitext-customer-support-llm-chatbot-training-dataset)

Le dépôt contient le squelette initial du projet. Les notebooks décrivent les étapes à implémenter et les fichiers YAML définissent le protocole prévu.

## Environnement

Le projet utilise Python 3.11 et `uv`. Pour préparer l’environnement d’exploration et ouvrir JupyterLab depuis la racine du projet, exécuter ces commandes.

```shell
uv sync --extra cpu
uv run --extra cpu jupyter lab
```

Pour le futur entraînement sur GPU NVIDIA, le profil `gpu` sélectionne les roues PyTorch CUDA 12.8 et installe BitsAndBytes sur Linux et Windows x86-64. Le pilote NVIDIA doit prendre en charge CUDA 12.8. [Guide PyTorch avec uv](https://docs.astral.sh/uv/guides/integration/pytorch/)

```shell
uv sync --extra gpu
uv run --extra gpu jupyter lab
```

PyTorch et Transformers serviront à charger et exécuter le modèle, Datasets à préparer le corpus, PEFT et TRL à entraîner les adaptateurs et BitsAndBytes à quantifier le modèle de base pour QLoRA. Le fichier `.env.example` fournit un emplacement pour un jeton Hugging Face facultatif.

### Environnement vLLM

Sur Linux avec un GPU compatible, créer un environnement dédié afin que vLLM puisse installer la version de PyTorch qu’il exige. La sélection automatique du backend s’appuie sur le pilote installé. [Guide d’installation GPU de vLLM](https://docs.vllm.ai/en/stable/getting_started/installation/gpu/)

```shell
uv venv --python 3.11 .venv-vllm
uv pip install --python .venv-vllm/bin/python --torch-backend=auto vllm ipykernel
.venv-vllm/bin/python -m ipykernel install --user --name e-commerce-vllm --display-name "Python (vLLM)"
```

Dans JupyterLab, le notebook 08 utilise le noyau **Python (vLLM)**.

## Architecture

| Chemin | Rôle |
| --- | --- |
| `data/raw/` et `data/processed/` | Corpus brut et partitions préparées |
| `notebooks/` | Parcours d’exploration, de préparation, d’entraînement et d’évaluation |
| `src/` | Modules Python dédiés au prétraitement, à l’entraînement, à l’évaluation et à l’inférence |
| `configs/` | Paramètres des expériences LoRA et QLoRA |
| `models/lora/` et `models/qlora/` | Adaptateurs et points de contrôle futurs |
| `results/metrics/`, `results/plots/` et `results/predictions/` | Sorties d’évaluation |
| `tests/` | Emplacement des futurs tests |

Les notebooks décrivent les expériences. Les traitements réutilisables seront regroupés dans les modules de `src/` et les paramètres d’expérience resteront dans les fichiers YAML.

## Parcours des notebooks

1. `01_data_exploration.ipynb` — Schéma, distributions et qualité des données.
2. `02_nlp_preprocessing.ipynb` — Nettoyage, découpage et format de conversation.
3. `03_model_exploration.ipynb` — Configuration, tokenizer et format de dialogue de Qwen.
4. `04_baseline_evaluation.ipynb` — Évaluation du modèle de base.
5. `05_lora_finetuning.ipynb` — Entraînement des adaptateurs LoRA.
6. `06_qlora_finetuning.ipynb` — Entraînement QLoRA avec quantification NF4 à 4 bits.
7. `07_models_evaluation.ipynb` — Comparaison des trois variantes sur le jeu de test.
8. `08_vllm_inference.ipynb` — Chargement des modèles et essais d’inférence avec vLLM.

## Protocole prévu

- Réserver 80 % du corpus à l’entraînement, 10 % à la validation et 10 % au test avec une graine fixée à 42.
- Planifier au plus 10 époques pour LoRA et QLoRA, avec une évaluation à chaque époque et un arrêt anticipé après deux évaluations sans amélioration de la perte de validation. Retenir le meilleur point de contrôle.
- Comparer les trois variantes sur le même jeu de test avec BLEU, ROUGE et BERTScore. Compléter avec une évaluation humaine de la pertinence, de l’exactitude, de la clarté et du ton sur un sous-ensemble commun.
