# Déployer le modèle LoRA final

L’export fusionne Qwen2.5-1.5B-Instruct et le meilleur adaptateur LoRA à l’étape 10 752 (perte de validation 0,5932). Le dossier `models/final/` contient les poids BF16 Safetensors, le tokenizer, le gabarit de chat, les configurations et une requête de génération. `deployment.json` enregistre la provenance du checkpoint, les empreintes de l’adaptateur, les tailles des fichiers et le résultat du test de rechargement et de génération avec Transformers sur CPU. [Fusion PEFT](https://huggingface.co/docs/peft/en/package_reference/peft_model#peft.PeftModel.merge_and_unload)

## Réutiliser ou construire l’export

Transférez le dossier `models/final/` complet pour servir directement. Si le dossier est absent, transférez les poids de `models/lora/best_adapter/` avec sa configuration et conservez le `trainer_state.json`. Le script prépare le modèle dans un dossier temporaire et valide le rechargement avant de publier l’export. Un dossier final existant est inspecté. Une erreur de lecture signale le fichier concerné. En cas de transfert incomplet, complétez l’export ou construisez dans un nouveau dossier avec `--model-dir chemin/vers/export`.

```bash
bash scripts/setup_vast.sh
bash scripts/check_environment.sh
bash scripts/prepare_final_model.sh
uv run --no-sync -- python -m src.inference inspect-final
```

## Valider vLLM sur Linux CUDA

La commande suivante démarre un serveur vLLM, vérifie les routes `/health` et `/v1/models`, puis teste une génération, les tokens du prompt, un suivi en streaming et quatre requêtes concurrentes. Elle arrête ensuite le serveur et enregistre le rapport dans `models/final/vllm_smoke.json` ou un fichier horodaté si le rapport existe déjà. Utilisez `--no-save-smoke-report` pour un dossier de modèle en lecture seule. Si une clé est configurée, le contrôle vérifie aussi le rejet des requêtes anonymes à `/v1/models`.

```bash
uv run --project configs/vllm --no-sync -- python -m src.inference check-vllm
```

Pour charger `.env` hors des scripts Bash, ajoutez `--env-file .env` avant `--`. Libérez le port configuré et la carte avant ce contrôle. Pour garder le serveur actif, lancez `bash scripts/start_vllm.sh`. Le fichier [serve.yaml](../configs/vllm/serve.yaml) règle l’adresse locale, le nom du modèle, les timeouts et les limites de génération. Les logs du serveur sont dans `.cache/vllm/server.log`. [API compatible OpenAI](https://docs.vllm.ai/en/v0.35.0/serving/online_serving/openai_compatible_server/) · [Options du serveur](https://docs.vllm.ai/en/v0.35.0/cli/serve/)

## État des validations

| Tâche | Validation attendue |
| --- | --- |
| 19 | Serveur vLLM réel et réponse valide via l’API |
| 20 | Benchmark Transformers et vLLM exécuté sur la même carte, avec rapports sauvegardés |
| 21 | Tests CPU et GPU et parcours de bout en bout sur un serveur vLLM réel |
| 22 | Documentation de reproduction et d’état des validations |

L’export BF16 a été rechargé sur CPU. L’aperçu de comparaison sur quatre demandes et le benchmark CPU existants restent disponibles. Le test du serveur, le benchmark comparatif CUDA et les tests d’intégration GPU attendent une exécution sur Vast.ai. Le [README](../README.md) détaille les commandes, les artefacts et les limites observées.
