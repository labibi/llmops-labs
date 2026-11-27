# LLMOps Académie : les labs

Ce dépôt contient **le code des travaux pratiques** de la formation [LLMOps Académie](https://llmops-academie.vercel.app).
Les cours, les quiz et le suivi de progression sont sur la plateforme ; ici, vous trouvez uniquement ce que vous exécutez sur votre machine.

## Comment l'utiliser

1. **Suivez la formation sur la plateforme**, dans l'ordre (page « Par où commencer »).
   Chaque module se termine par un lab : la page du lab, sur la plateforme, vous explique quoi faire.
2. **Clonez ce dépôt une seule fois** :

   ```bash
   git clone https://github.com/labibi/llmops-labs.git
   cd llmops-labs
   ```

3. **Mettez-le à jour** avant chaque nouveau module (de nouveaux labs arrivent) :

   ```bash
   git pull
   ```

## Contenu

| Dossier | Module | Ce que vous faites | GPU |
|---|---|---|---|
| [`_stack/`](_stack) | tous | La stack partagée : Ollama, LiteLLM, Qdrant, Langfuse, Prometheus, Grafana (Docker Compose) | non |
| [`lab-00-mise-en-place/`](lab-00-mise-en-place) | 00 | Démarrer la stack, premier appel à un modèle, mesurer TTFT et débit, protéger ses secrets | non |
| [`lab-01-anatomie-llm/`](lab-01-anatomie-llm) | 01 | Disséquer un vrai modèle sur CPU : paramètres, tokens, attention, cache KV | non |
| [`lab-02-quantization/`](lab-02-quantization) | 02 | Comparer deux quantizations : mémoire, vitesse, qualité, avec intervalles de confiance | non |

Chaque lab suit la même organisation :

```text
lab-XX-nom/
├── README.md           étapes, critères de validation, dépannage (versions en en-tête)
├── requirements.txt    versions figées
├── docker-compose.yml  pour exécuter le lab sans installer Python
├── starter/            ← VOTRE code : complétez les TODO
├── solution/           la correction (à ouvrir seulement si vous bloquez)
├── check.py            vérification automatique : « Lab validé ✅ »
└── tests/              tests hors ligne (CI)
```

## Prérequis

- Docker avec Docker Compose v2, 8 Go de RAM minimum (16 conseillés), 20 à 40 Go de disque.
- Python 3.12 et [uv](https://docs.astral.sh/uv/) (ou passez par le `docker-compose.yml` de chaque lab).
- Aucun GPU : tous les labs actuels tournent sur CPU et gratuitement.

Le module 0 de la formation détaille l'installation pas à pas.

## Sécurité

Les fichiers `.env` contiennent vos clés : ils sont ignorés par git (voir `.gitignore`). Ne les commitez jamais. Le `check.py` du lab 00 vérifie que vos secrets ne partent pas dans git.
