# E-Commerce-Support-AI

Ce projet vise à spécialiser Qwen2.5-1.5B-Instruct pour répondre aux demandes de support client e-commerce. Il comparera le modèle de base à deux variantes adaptées avec LoRA et QLoRA.

- Modèle de base — [Qwen2.5-1.5B-Instruct](https://huggingface.co/Qwen/Qwen2.5-1.5B-Instruct)
- Corpus — [Bitext Customer Support LLM Chatbot Training Dataset](https://huggingface.co/datasets/bitext/Bitext-customer-support-llm-chatbot-training-dataset)

Le dépôt contient le squelette initial du projet. Les notebooks décrivent les étapes à implémenter et les fichiers YAML définissent le protocole prévu.

## Environnement

Le projet utilise Python 3.11.18 et `uv`. Depuis la racine, copier `.env.example` vers `.env` avec `Copy-Item .env.example .env` sous PowerShell ou `cp .env.example .env` sous Linux. Le jeton `HF_TOKEN` est facultatif. Les commandes JupyterLab chargent `.env` et transmettent ses variables aux noyaux.

### Exploration sur CPU

```shell
uv python install 3.11.18
uv sync --locked --extra cpu
uv run --locked --extra cpu --env-file .env -- jupyter lab
```

Les notebooks 01 à 07 utilisent le noyau **Python 3 (ipykernel)** de `.venv`. PyTorch, Transformers, Datasets, PEFT, TRL et BitsAndBytes sont installés sur Windows et Linux x86-64. Le fichier `requirements.txt` est l’export verrouillé du profil CPU. Dans un environnement virtuel dédié, l’installer avec `uv pip sync --torch-backend cpu --require-hashes requirements.txt`.

Après une mise à jour du verrou principal, régénérer l’export CPU avec la commande suivante.

```shell
uv export --locked --extra cpu --no-dev --no-annotate -o requirements.txt
```

### Entraînement sur GPU NVIDIA

Le profil `gpu` sélectionne PyTorch CUDA 12.8 sur Windows et Linux x86-64. Vérifier le pilote avec `nvidia-smi` avant l’installation. [Guide PyTorch avec uv](https://docs.astral.sh/uv/guides/integration/pytorch/) · [Notes de version de CUDA 12.8](https://docs.nvidia.com/cuda/archive/12.8.0/cuda-toolkit-release-notes/index.html)

```shell
nvidia-smi
uv sync --locked --extra gpu
uv run --locked --extra gpu --env-file .env -- jupyter lab
```

Exécuter cette cellule pour vérifier le noyau actif, la version CUDA de PyTorch et l’accès au GPU. Le dernier test effectue un calcul sur le GPU dès que CUDA est disponible.

```python
import sys

import torch

print(sys.executable)
print("PyTorch", torch.__version__, "CUDA", torch.version.cuda)
print("CUDA disponible", torch.cuda.is_available())
if torch.cuda.is_available():
    print(torch.cuda.get_device_name(0), torch.cuda.get_device_capability(0))
    print(torch.ones(2, device="cuda").sum().item())
```

### Inférence avec vLLM

Le projet UV `configs/vllm` verrouille vLLM 0.35.0 avec sa pile PyTorch CUDA 13.0. Exécuter les commandes depuis une copie du dépôt sous Linux x86-64 ou WSL2, avec glibc 2.28 ou ultérieure et un GPU NVIDIA compatible CUDA 13.0 de capacité de calcul 7.5 ou supérieure. [Installation GPU de vLLM](https://docs.vllm.ai/en/stable/getting_started/installation/gpu/) · [Compatibilité des pilotes CUDA](https://docs.nvidia.com/deploy/cuda-compatibility/latest/minor-version-compatibility.html)

```shell
nvidia-smi
uv sync --locked --extra cpu
uv sync --project configs/vllm --locked --python 3.11.18
uv run --project configs/vllm --locked --env-file .env -- python -m ipykernel install --prefix .venv --name e-commerce-vllm --display-name "Python (vLLM)"
uv run --locked --extra cpu --env-file .env -- jupyter lab
```

Dans le notebook 08, sélectionner **Python (vLLM)** et exécuter `import vllm` puis `print(vllm.__version__)` avec la vérification CUDA ci-dessus.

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
