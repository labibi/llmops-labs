# Lab 01 : anatomie d'un LLM sur CPU

> **Versions vérifiées le 2026-11-27** : Python 3.12 · torch 2.15.0 · transformers 5.24.1 · modèle `Qwen/Qwen2.5-0.5B-Instruct`
> **Durée** : 1 h 30 · **GPU** : aucun · **Coût** : 0 € · **Module** : 01 Fondamentaux des LLM

## Objectifs

1. Charger un vrai LLM sur CPU et retrouver **exactement** son nombre de paramètres à partir de son `config.json`.
2. Mesurer le coût de la tokenisation (français et anglais, chat template).
3. Observer la distribution du token suivant et l'effet de la température.
4. Extraire les cartes d'attention et mettre en évidence l'*attention sink*.
5. Calculer la taille du cache KV par token.

## Prérequis

- 4 Go de RAM libres, environ 2 Go d'espace disque (modèle et bibliothèques).
- Python 3.12 avec [uv](https://docs.astral.sh/uv/) (recommandé), **ou** Docker.

## Installation

```bash
cd lab-01-anatomie-llm
uv venv --python 3.12 && source .venv/bin/activate
# PyTorch CPU : beaucoup plus léger que la version CUDA par défaut
uv pip install torch==2.15.0 --index-url https://download.pytorch.org/whl/cpu
uv pip install -r requirements.txt
```

Sans Python local : `docker compose run --rm lab starter` (votre code) ou `docker compose run --rm lab` (la solution).

## Étapes

Ouvrez `starter/anatomie.py` et complétez les TODO dans l'ordre. Relancez le script après chaque étape :

```bash
python starter/anatomie.py      # télécharge le modèle (≈ 1 Go) au premier lancement
python check.py                 # vérifie results.json
```

| TODO | Ce qu'on attend | Leçon |
|---|---|---|
| 1 | Paramètres comptés par PyTorch **et** par la formule, identiques au total publié | 1.1 |
| 2 | Tokens FR / EN et surcoût du chat template | 1.3 |
| 3 | Logits de la dernière position → top-10 et entropie selon la température | 1.2, module 2 |
| 4 | Part d'attention envoyée au premier token, couche par couche | 1.2 |
| 5 | Octets de cache KV par token (FP16) | 1.2, 2.4 |

Le script produit `results.json` et, si matplotlib est installé, `attention.png` (carte d'attention d'une couche du milieu).

## Critères de validation

`python check.py` doit afficher **Lab validé ✅**, ce qui signifie :

- [ ] le comptage PyTorch et la formule donnent tous deux **494 032 768** paramètres ;
- [ ] le français coûte plus de tokens que l'anglais, et le chat template ajoute des tokens ;
- [ ] l'entropie augmente avec la température ;
- [ ] l'attention moyenne vers le premier token est **au moins le double** d'une attention uniforme ;
- [ ] le cache KV vaut **12 288 octets par token** en FP16.

## Pour aller plus loin

- Remplacez le modèle par `Qwen/Qwen2.5-1.5B-Instruct` : que deviennent le cache KV et la part de l'embedding dans les paramètres ?
- Tracez l'attention sink couche par couche (`sink_par_couche`) : à partir de quelle couche apparaît-il ?
- Comparez la tokenisation de vos propres documents avec celle d'un autre modèle (`unsloth/Llama-3.2-1B-Instruct`).

## Dépannage

| Symptôme | Cause probable | Solution |
|---|---|---|
| `output_attentions` renvoie `None` | implémentation d'attention optimisée (SDPA) | charger avec `attn_implementation="eager"` (déjà fait) |
| Téléchargement très lent | Hub Hugging Face sans authentification | définir `HF_TOKEN` (compte gratuit) |
| `Killed` pendant le chargement | RAM insuffisante | fermer des applications, ou passer à `Qwen/Qwen2.5-0.5B-Instruct` en `dtype=torch.bfloat16` |
| `apply_chat_template` renvoie un dict | comportement de transformers 5.x | utiliser `["input_ids"]` |

La solution complète se trouve dans `solution/anatomie.py`. Essayez d'abord par vous-même.
