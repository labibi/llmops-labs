# Lab 02 : mesurer l'effet de la quantization

> **Versions vérifiées le 2026-11-27** : Python 3.12 · openai 3.60.0 · Ollama 0.40.18 · modèles Qwen2.5 0.5B Instruct en GGUF Q4_K_M et Q8_0
> **Durée** : 1 h 30 · **GPU** : aucun · **Coût** : 0 € · **Module** : 02 Inférence

## Objectifs

1. Servir deux quantizations du **même** modèle et mesurer leur mémoire réelle.
2. Mesurer TTFT (médiane et p95) et débit de génération sur **votre** machine.
3. Comparer la qualité sur 20 questions, puis **quantifier l'incertitude** de cette comparaison.
4. En tirer une recommandation argumentée (et savoir quand on ne peut pas conclure).

## 1. Récupérer les deux variantes

Avec la stack démarrée (`_stack`) :

```bash
cd _stack
docker compose exec ollama ollama pull qwen2.5:0.5b-instruct-q4_K_M
docker compose exec ollama ollama pull qwen2.5:0.5b-instruct-q8_0
```

Si un tag n'existe pas (les tags du registre Ollama évoluent), importez les GGUF officiels de Qwen depuis Hugging Face (`Qwen/Qwen2.5-0.5B-Instruct-GGUF`, fichiers `qwen2.5-0.5b-instruct-q4_k_m.gguf` et `qwen2.5-0.5b-instruct-q8_0.gguf`) avec `Modelfile.template` (leçon 0.3).

## 2. Lancer le benchmark

```bash
cd lab-02-quantization
uv venv --python 3.12 && source .venv/bin/activate && uv pip install -r requirements.txt
python starter/bench.py          # complétez d'abord les 3 TODO
python check.py
```

## Résultats de référence (machine de test : 4 vCPU cloud, sans GPU)

| Variante | Mémoire (`/api/ps`) | Exactitude (IC 95 %) | TTFT p50 | Débit |
|---|---|---|---|---|
| Q4_K_M | 598 Mo | 70 % (48–86 %) | 62 ms | 46 tokens/s |
| Q8_0 | 826 Mo | 60 % (39–78 %) | 36 ms | 64 tokens/s |

Accord entre les deux variantes : 70 % de réponses identiques.

Deux résultats contre-intuitifs, à comprendre plutôt qu'à mémoriser :

- **Q8_0 est plus rapide que Q4_K_M ici.** Sur ce CPU et pour un modèle aussi petit, le coût de déquantification des formats « K » l'emporte sur l'économie de bande passante. Sur un GPU, ou avec un modèle de 7 B limité par la mémoire, l'ordre s'inverse souvent. **Mesurez sur votre matériel.**
- **Q4 « bat » Q8 en exactitude.** C'est du bruit : deux questions d'écart sur 20, avec des intervalles de confiance qui se chevauchent largement. Un jeu de 20 questions ne permet pas de conclure. C'est la leçon centrale du module 8.

## Critères de validation

- [ ] les deux variantes sont mesurées, et la mémoire vient de `/api/ps` ;
- [ ] TTFT p50/p95 et débit sont calculés ;
- [ ] les intervalles de confiance sont calculés ;
- [ ] `python check.py` affiche « Lab validé ✅ ».

## Questions d'analyse

1. Combien de questions faudrait-il pour détecter un écart réel de 5 points d'exactitude ? (Indice : la demi-largeur de l'intervalle diminue en 1/√n.)
2. Relancez avec `temperature=1.0` : que deviennent l'exactitude et l'accord entre variantes ? Pourquoi évalue-t-on en décodage glouton ?
3. Ajoutez `qwen2.5:1.5b` (Q4_K_M) : gagne-t-on plus en passant de 0,5 B à 1,5 B qu'en passant de Q4 à Q8 ?
4. Pour un service qui doit tenir 10 utilisateurs simultanés sur ce CPU, quelle variante choisiriez-vous ? Justifiez avec vos chiffres.

## Dépannage

| Symptôme | Solution |
|---|---|
| `model not found` | vérifiez `docker compose exec ollama ollama list` et les noms passés en argument : `python starter/bench.py <variante1> <variante2>` |
| Mémoire `?` | le modèle a été déchargé : augmentez `OLLAMA_KEEP_ALIVE` ou relancez |
| Chiffres très variables | fermez les autres applications ; lancez deux fois et comparez |
