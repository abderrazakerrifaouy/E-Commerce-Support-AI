# E-Commerce Support AI

Le projet adapte Qwen2.5-1.5B-Instruct au support client e-commerce et compare le modèle d’origine à deux variantes PEFT, LoRA et QLoRA. Le modèle LoRA retenu pour le déploiement est disponible sous forme d’export BF16. Son rechargement et sa génération ont été testés sur CPU. Le démarrage vLLM, le benchmark comparatif d’inférence et l’intégration de bout en bout restent à valider sur Linux CUDA.

## Données et modèle

Le corpus Bitext contient 26 872 paires de demandes et réponses, réparties entre 27 intentions et 11 catégories dans les données utilisées. Le prétraitement normalise le texte, contrôle les champs manquants et les paires dupliquées, et préserve les sauts de ligne et variables des gabarits. Les textes identiques et leurs groupes transitifs restent dans la même partition. La répartition stratifiée par intention utilise la graine 42 et produit 21 498 exemples d’entraînement, 2 687 de validation et 2 687 de test. Les conversations suivent le gabarit de chat Qwen et utilisent un plafond de 584 tokens pour les entraînements. [Corpus Bitext](https://huggingface.co/datasets/bitext/Bitext-customer-support-llm-chatbot-training-dataset) · [Prétraitement et contrôles](notebooks/02_nlp_preprocessing.ipynb)

Qwen2.5-1.5B-Instruct est un modèle causal de 1,54 milliard de paramètres, avec 28 couches et une attention GQA de 12 têtes de requête pour 2 têtes clé-valeur. Le projet fixe la révision du checkpoint et déploie un contexte de 2 048 tokens par défaut. [Fiche Qwen2.5-1.5B-Instruct](https://huggingface.co/Qwen/Qwen2.5-1.5B-Instruct)

| Variante | Configuration | Époques terminées | Meilleure époque | Perte de validation | Durée |
| --- | --- | ---: | ---: | ---: | ---: |
| LoRA | Rang 16, alpha 32, dropout 0,05 sur `q_proj`, `k_proj`, `v_proj`, `o_proj` | 6 | 4 | 0,5932 | 12 081 s |
| QLoRA | Même architecture d’adaptateur, base BitsAndBytes NF4 4 bits, double quantification, calcul BF16 | 10 | 9 | 0,6050 | 9 401 s |

Les deux entraînements utilisent un taux d’apprentissage de 2 × 10⁻⁴ et retiennent le meilleur checkpoint sur la perte de validation. LoRA a été retenu pour déploiement à l’étape 10 752 sur ce critère. Les rapports disponibles ne renseignent pas la VRAM ni le GPU des entraînements. [Rapport d’entraînement](results/metrics/training_comparison.csv) · [Config LoRA](configs/lora.yaml) · [Config QLoRA](configs/qlora.yaml)

## Résultats disponibles

| Évaluation | Modèle | Cas | BLEU | ROUGE-L F1 | BERTScore F1 |
| --- | --- | ---: | ---: | ---: | ---: |
| Test complet | Baseline | 2 687 | 6,01 | 0,2359 | 0,8011 |
| Aperçu CPU commun | Baseline | 4 | 8,39 | 0,2654 | 0,8198 |
| Aperçu CPU commun | LoRA | 4 | 18,71 | 0,3583 | 0,8486 |
| Aperçu CPU commun | QLoRA | 4 | 18,89 | 0,4684 | 0,8711 |

Le dépôt contient l’évaluation complète du Baseline et l’aperçu commun aux trois modèles. Le rapport complet de la comparaison Vast.ai mentionnée dans le brief est absent des fichiers disponibles. Les quatre demandes de l’aperçu sont insuffisantes pour établir un classement sur le test complet. Le dépôt contient aussi un diagnostic d’inférence Transformers sur CPU aux niveaux 1 et 2. [Baseline complet](results/metrics/baseline_test.json) · [Aperçu commun](results/metrics/models_comparison_preview.csv) · [Diagnostic CPU](results/metrics/inference_benchmark_cpu_preview.json)

La prélecture Codex documente des réponses tronquées, des détails de politique commerciale non étayés et des promesses d’action sans accès. Le LoRA retenu promet notamment d’initier une annulation dans un cas et répond aux deux demandes hors domaine du panel ciblé. Une revue humaine à l’aveugle est prévue dans le notebook 07. Le service génère du texte et n’accède ni aux commandes réelles ni aux politiques privées d’une boutique. [Rapport de prélecture](results/metrics/human_review_summary.json) · [Notebook 07](notebooks/07_models_evaluation.ipynb)

## Architecture du dépôt

| Chemin | Contenu |
| --- | --- |
| `notebooks/01–04` | Exploration, préparation de Bitext, étude de Qwen et évaluation du Baseline |
| `notebooks/05–07` | LoRA, QLoRA, comparaison et sélection de l’export |
| `notebooks/08_vllm_inference.ipynb` | Contrôles, serveur, conversation, concurrence, benchmark et graphiques |
| `src/preprocessing.py`, `src/training.py`, `src/evaluation.py` | Données, entraînement et évaluation |
| `src/inference.py`, `src/api.py`, `src/inference_benchmark.py` | Export, API locale Transformers, client HTTP, cycle de vie vLLM et mesure des performances |
| `configs/`, `scripts/` | Paramètres des entraînements et du serveur, environnement vLLM et commandes Vast.ai |
| `data/`, `models/` | Corpus, partitions, adaptateurs, rapports d’entraînement et export final |
| `results/`, `tests/` | Prédictions, métriques, graphiques et tests |

## Windows

Installez UV, puis lancez ces commandes depuis le dépôt dans PowerShell.

```powershell
uv python install 3.11.18
uv sync --locked --extra cpu
if (-not (Test-Path .env)) { Copy-Item .env.example .env }
uv run --no-sync --env-file .env -- python -m src.inference inspect-final
uv run --no-sync --env-file .env -- python -m pytest -ra
uv run --no-sync --env-file .env -- jupyter lab
```

Utilisez le noyau `Python 3 (ipykernel)` de `.venv` pour les notebooks CPU. L’inspection requiert `models/final/`. Pour le construire à partir des poids LoRA, remplacez `inspect-final` par `prepare-final`. Windows convient aux contrôles CPU et à l’export. Le serveur vLLM du projet s’exécute sous Linux. [Installation GPU vLLM](https://docs.vllm.ai/en/v0.35.0/getting_started/installation/gpu/)

## API locale FastAPI et Transformers

Depuis la racine du dépôt, avec l’export complet dans `models/final/`, lancez l’API sur CPU.

```powershell
uv sync --locked --extra cpu
uv run --extra cpu uvicorn src.api:app --host 127.0.0.1 --port 8000
```

Chaque processus charge l’export BF16 et le tokenizer local au démarrage. Gardez un seul worker sur CPU. Une requête reçue pendant une génération obtient HTTP 429 avec un en-tête `Retry-After`. Les routes `/health` et `/v1/models` restent disponibles pendant la génération. La documentation interactive est accessible sur `http://127.0.0.1:8000/docs` et le référentiel sur `http://127.0.0.1:8000/redoc`. [Cycle de vie FastAPI](https://fastapi.tiangolo.com/advanced/events/)

Pour utiliser une carte CUDA dans PowerShell, choisissez explicitement le périphérique et le profil UV GPU. Le démarrage échoue si le périphérique demandé n’est pas disponible. Le modèle est chargé en BF16 si le GPU le supporte nativement, sinon en FP16.

```powershell
$env:ECOMMERCE_API_DEVICE = 'cuda:0'
uv run --extra gpu uvicorn src.api:app --host 127.0.0.1 --port 8000
```

### Envoyer une demande, puis un suivi en streaming

```powershell
$url = 'http://127.0.0.1:8000/v1/chat/completions'
Invoke-RestMethod 'http://127.0.0.1:8000/health'
$payload = @{
    model = 'e-commerce-support'
    messages = @(@{role = 'user'; content = 'How can I find my tracking number?' })
    max_tokens = 32
}
$first = Invoke-RestMethod $url -Method Post -ContentType 'application/json' -Body ($payload | ConvertTo-Json -Depth 6)
$first.choices[0].message.content

$payload.messages += $first.choices[0].message
$payload.messages += @{role = 'user'; content = 'Can I check without signing in?' }
$payload.stream = $true
$payload.stream_options = @{include_usage = $true}
$payload | ConvertTo-Json -Depth 6 -Compress | curl.exe -N -H 'Content-Type: application/json' --data-binary '@-' $url
```

`POST /v1/chat/completions` utilise le format de chat OpenAI pour les messages texte. Envoyez l’historique complet à chaque tour et terminez par une demande `user`. L’API applique le prompt système de `models/final/request.json` et le gabarit Qwen. Si vous fournissez un message `system`, sa valeur doit correspondre au prompt de l’export. Les valeurs par défaut sont celles de l’export, avec 96 nouveaux tokens au plus et une température de 0. Le total du dialogue formaté et du budget de réponse doit tenir dans 2 048 tokens. La requête est rejetée avec HTTP 400 si elle dépasse ce budget. Le streaming utilise les événements SSE et se termine par `[DONE]` lorsque la génération réussit. [Format de chat vLLM](https://docs.vllm.ai/en/v0.35.0/serving/online_serving/openai_compatible_server/)

Le prompt précise que le service ne peut ni consulter ni modifier de commandes, paiements ou comptes réels. Pour les demandes d’intervention directe reconnues en français ou en anglais, l’API indique cette limite et oriente vers les canaux officiels de la boutique. Les autres réponses sont générées par le modèle et restent soumises aux limites de fiabilité observées pendant l’évaluation.

```powershell
uv run --extra cpu python -m pytest tests/test_api.py
```

## Vast.ai

Réservez une instance Linux x86_64 avec un GPU NVIDIA BF16, glibc 2.28 ou ultérieure et un pilote compatible CUDA 13.0, de branche R580 ou plus récente. Les RTX 4090 (SM 8.9) et RTX 5090 (SM 12.0) sont des cibles. Le script de contrôle vérifie le GPU visible et exécute une opération CUDA dans les deux environnements. Le serveur et le benchmark constituent les tests d’acceptation sur la carte choisie. [Architecture GPU NVIDIA](https://developer.nvidia.com/cuda/gpus) · [Pilotes CUDA](https://docs.nvidia.com/deploy/cuda-compatibility/latest/minor-version-compatibility.html) · [Installation GPU vLLM](https://docs.vllm.ai/en/v0.35.0/getting_started/installation/gpu/)

| Environnement UV | Versions verrouillées |
| --- | --- |
| Racine, profil CPU | Python 3.11.18, PyTorch 2.15.0+cpu, Transformers 4.57.6, PEFT 0.22.0, TRL 0.26.2, BitsAndBytes 0.50.2 |
| Racine, profil GPU x86_64 | PyTorch 2.11.0+cu128, mêmes versions Transformers, PEFT, TRL et BitsAndBytes, Liger 0.7.0 sous Linux |
| `configs/vllm`, Linux x86_64 | Python 3.11.18, vLLM 0.35.0, PyTorch 2.14.0 avec pile CUDA 13, Transformers 5.25.1 |

Les verrous sont indépendants. Utilisez la racine pour PEFT, l’export et pytest. Le benchmark exécute Transformers et vLLM dans la pile `configs/vllm`. UV installe depuis les deux verrous au setup. Les autres scripts réutilisent les environnements déjà synchronisés. PEFT 0.22.0 signale que le support de Transformers 4 est déprécié. Cette combinaison passe les tests locaux de la révision. [Gestion des verrous UV](https://docs.astral.sh/uv/concepts/projects/sync/)

### Transférer les artefacts

- Pour servir directement, copiez le dossier complet `models/final/` avec les Safetensors, le tokenizer, le gabarit de chat, les configurations et `deployment.json`. Les poids de cet export occupent environ 3,09 Go.
- Pour reconstruire l’export, copiez `models/lora/best_adapter/adapter_model.safetensors` et sa configuration. Le dépôt fournit `models/lora/trainer_state.json`. La révision Qwen doit être disponible dans le cache Hugging Face ou téléchargeable.
- Pour reprendre l’évaluation des modèles, copiez aussi les poids de `models/qlora/best_adapter/` et la partition préparée valide, avec ses sous-dossiers `train/`, `validation/` et `test/`. Utilisez le chemin `data/processed/bitext_qwen_stratified/` sur Vast.ai. L’API et le benchmark d’inférence n’utilisent pas ce dataset. Si le rapport comparatif complet existe sur la précédente instance Vast.ai, récupérez-le avec ses prédictions et son protocole.
- Copiez le code de cette révision sur l’instance. Si cette révision a été publiée sur `origin/main`, récupérez-la avec `git pull --ff-only origin main`. Créez `.env` localement au besoin à partir de `.env.example` pour les paramètres `HF_HOME` et `VLLM_API_KEY`.

### Installer et lancer

```bash
export CUDA_VISIBLE_DEVICES=0
bash scripts/setup_vast.sh
bash scripts/check_environment.sh
bash scripts/prepare_final_model.sh
bash scripts/start_vllm.sh
```

Le premier démarrage peut compiler ou télécharger des kernels selon la carte. Pour les précharger lors du setup, utilisez `VLLM_DOWNLOAD_KERNELS=1 bash scripts/setup_vast.sh`. Pour JupyterLab, ouvrez un tunnel depuis votre poste et sélectionnez **Python (vLLM)** pour le notebook 08. Les variables de contrôle initiales lancent les vérifications de l’API puis le benchmark `smoke`. [Kernels GPU vLLM](https://docs.vllm.ai/en/v0.35.0/getting_started/installation/gpu/)

```bash
uv run --no-sync -- jupyter lab --ip 127.0.0.1 --port 8888
```

Avec un fichier `.env`, ajoutez `--env-file .env` avant `--` pour que Jupyter et son noyau héritent des réglages. Les scripts Vast.ai chargent automatiquement ce fichier lorsqu’il est présent.

## API vLLM sur Vast.ai

Le profil [serve.yaml](configs/vllm/serve.yaml) règle l’adresse et le port, les délais d’attente, la génération et le budget du GPU. Par défaut, le service écoute sur `127.0.0.1:8000`, utilise BF16 et un budget de 80 % de VRAM, accepte 8 séquences actives, 4 096 tokens par itération et des sorties de 96 tokens à température 0. Le moteur vLLM gère PagedAttention et le continuous batching. Le prefix caching et le chunked prefill sont activés dans le YAML. Les logs sont ajoutés à `.cache/vllm/server.log`. Le serveur démarré au terminal s’arrête avec Ctrl+C. [Options du serveur vLLM](https://docs.vllm.ai/en/v0.35.0/cli/serve/) · [Optimisation vLLM](https://docs.vllm.ai/en/v0.35.0/configuration/optimization/)

Le lanceur accepte uniquement une adresse loopback. Pour accéder depuis votre poste, utilisez un tunnel SSH vers l’instance. Si `VLLM_API_KEY` est définie, fournissez-la comme jeton Bearer pour les requêtes `/v1`. Gardez les autres routes vLLM derrière le tunnel, car la protection native ne couvre qu’une partie des routes. [Sécurité vLLM](https://docs.vllm.ai/en/v0.35.0/usage/security/)

Depuis l’instance, avec le profil YAML par défaut et le serveur actif, vérifiez les trois routes via cURL. Dans le terminal client, exportez la même clé que celle du serveur si elle est utilisée.

```bash
auth=()
if [[ -n "${VLLM_API_KEY:-}" ]]; then
  auth=(-H "Authorization: Bearer $VLLM_API_KEY")
fi
curl --fail-with-body http://127.0.0.1:8000/health
curl --fail-with-body "${auth[@]}" http://127.0.0.1:8000/v1/models
curl --fail-with-body "${auth[@]}" -H 'Content-Type: application/json' \
  --data-binary @models/final/request.json http://127.0.0.1:8000/v1/chat/completions
```

Le client Python lit le modèle servi, le prompt système et les réglages de génération du projet. Exécutez cet exemple depuis la racine avec le Python UV de l’un des deux environnements.

```python
from src.inference import VLLMClient, answer_text, load_vllm_config

client = VLLMClient.from_config(load_vllm_config())
client.health()
print(client.models())

question = "How can I check the delivery status of my order?"
first = answer_text(client.chat(question))
history = [{"role": "user", "content": question}, {"role": "assistant", "content": first}]
for fragment in client.stream_chat("Can I check without signing in?", history=history):
    print(fragment, end="", flush=True)
print()
```

## Tests et benchmark

Arrêtez d’abord le serveur de démonstration et les autres charges d’inférence sur la carte. Les tests d’intégration GPU et le benchmark démarrent et arrêtent leurs propres serveurs.

```bash
bash scripts/run_tests.sh -m 'not gpu'
bash scripts/run_tests.sh -m 'gpu'
bash scripts/run_benchmark.sh --profile smoke
bash scripts/run_benchmark.sh --profile full
```

La sélection GPU couvre le test QLoRA/Liger et un test qui démarre un serveur vLLM réel sur un port de boucle locale, vérifie l’authentification, la génération, le prompt, le streaming multi-tour, quatre requêtes concurrentes et l’arrêt. Les tests ignorent explicitement les cas GPU lorsque CUDA est indisponible. Les tests HTTP locaux sur serveur de test vérifient le client et le protocole. Le test CPU de rechargement de l’export réel requiert `models/final/`.

Le profil `smoke` mesure 4 demandes par niveau (1 et 4) jusqu’à 16 nouveaux tokens. Le profil `full` mesure 64 requêtes par niveau (1, 4, 8, 16, 32) avec le plafond du YAML. Pour arrêter au niveau 16, ajoutez `--max-concurrency 16`. Les moteurs utilisent successivement le même modèle BF16, la même carte, le même tokenizer, le même prompt et les mêmes requêtes avec un warmup par niveau de concurrence. Avec 8 séquences actives par défaut, les autres requêtes en vol attendent dans la file de vLLM. Le rapport mesure la latence d’un lot local Transformers et celle du client HTTP loopback pour vLLM. Le TTFT observe le premier événement de token et le TPOT utilise la durée entre le premier et le dernier token. Les percentiles sont calculés sur les requêtes réussies. La VRAM et l’utilisation sont échantillonnées sur le GPU par NVML. Une mesure NVML non prise en charge est laissée vide. Un lot Transformers en OOM est compté en échec et les autres essais continuent. Une exécution avec échecs reste partielle et les gains des niveaux affectés sont laissés vides.

Le premier rapport GPU écrit `results/metrics/inference_benchmark.json` et `inference_benchmark.csv` avec date, versions, GPU, configuration, demandes et agrégats. Les graphiques sont `inference_latency_comparison.png`, `inference_throughput_comparison.png`, `inference_ttft_comparison.png`, `inference_memory_comparison.png` et `inference_speedup.png` sous `results/plots/`. Les exécutions suivantes conservent les noms de fichiers dans `results/runs/<profil>-<horodatage>/`. Passez `--results-dir results/full` si vous souhaitez un dossier dédié dès le premier benchmark complet. Le code affiche le chemin du rapport réellement créé.

Sur Windows, les deux verrous UV ont passé le contrôle. La suite a donné **110 tests réussis et 2 ignorés** faute de Linux CUDA, dont le test d’intégration vLLM. L’API locale a été vérifiée avec Uvicorn et le vrai modèle BF16 sur CPU. Le notebook 08 a exécuté son parcours CPU et le diagnostic d’inférence Transformers a réussi 4 requêtes sur 4. Les validations GPU restantes sont détaillées dans le [guide de déploiement](models/final_model.md).
