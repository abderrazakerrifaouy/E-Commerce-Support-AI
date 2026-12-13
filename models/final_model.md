# Déploiement du modèle LoRA final

L’export assemble Qwen2.5-1.5B-Instruct et le meilleur adaptateur LoRA, sélectionné à l’étape `10752` sur la loss de validation (`0,5932`). Les fichiers du modèle, son tokenizer et son gabarit de dialogue sont regroupés dans `models/final/`. Le dossier généré est exclu de Git. Transférer le dossier entier ou le reconstruire depuis les poids de `models/lora/best_adapter/`.

## Construire et contrôler l’export

Depuis la racine du dépôt avec l’environnement UV CPU du projet, exécuter les commandes suivantes. La fusion en BF16 est suivie d’un rechargement local et d’un essai de génération avec Transformers. Le manifeste `deployment.json` indique la révision de Qwen, le checkpoint LoRA, l’empreinte de l’adaptateur et les contrôles effectués. [Fusion d’un adaptateur PEFT](https://huggingface.co/docs/peft/en/package_reference/peft_model#peft.PeftModel.merge_and_unload) · [Modèle Qwen](https://huggingface.co/Qwen/Qwen2.5-1.5B-Instruct)

```shell
uv run --locked --extra cpu -- python -m src.inference export-final
uv run --locked --extra cpu -- python -m src.inference inspect-final
```

## Vérifier et servir avec vLLM

Depuis la racine du dépôt sur Linux avec CUDA et l’environnement `configs/vllm`, lancer le test de chat. Il contrôle les tokens du prompt et la présence de texte généré, puis sauvegarde le résultat dans `models/final/vllm_smoke.json`. L’architecture `Qwen2ForCausalLM` figure dans la liste des modèles pris en charge par vLLM 0.35.0. [Modèles pris en charge](https://docs.vllm.ai/en/v0.35.0/models/supported_models/) · [Installation GPU](https://docs.vllm.ai/en/v0.35.0/getting_started/installation/gpu/)

```shell
uv run --project configs/vllm --locked -- python -m src.inference check-vllm
uv run --project configs/vllm --locked -- vllm serve models/final --served-model-name e-commerce-support --dtype bfloat16 --load-format safetensors --max-model-len 2048 --host 127.0.0.1
```

`request.json` fournit une requête reproductible pour l’API de chat. Elle inclut le prompt système évalué, une température nulle et la limite de 96 nouveaux tokens. Le client reprend ce message système dans chaque nouvelle conversation. [Configuration du serveur vLLM](https://docs.vllm.ai/en/v0.35.0/cli/serve/)

```shell
curl --fail-with-body -H 'Content-Type: application/json' --data-binary @models/final/request.json http://127.0.0.1:8000/v1/chat/completions
```

Les essais sans outils ont relevé une promesse d’intervention dans une annulation et l’acceptation des deux demandes hors domaine pour LoRA. La préparation du modèle conserve le prompt évalué et les résultats de ces cas figurent dans le rapport de relecture.
