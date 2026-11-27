# Lab 00 : mise en place de la stack et premier appel

> **Versions vérifiées le 2026-11-27** : Python 3.12 · openai 3.60.0 · LiteLLM v1.111.0 (`litellm/litellm:v1.111.0`) · Ollama 0.40.18
> **Durée** : 1 h · **GPU** : aucun · **Coût** : 0 € · **Module** : 00 Mise en place

## Objectifs

1. Démarrer la stack de référence (Ollama et LiteLLM) avec une clé de passerelle **personnelle**.
2. Appeler un modèle local via l'API compatible OpenAI, en mode simple puis en streaming.
3. Mesurer le TTFT, la durée totale et le débit (tokens par seconde) sur **votre** machine.
4. Vérifier qu'aucun secret ne peut partir dans git.

## Étapes

### 1. Configurer et démarrer la stack

```bash
cd _stack
cp .env.example .env
# Remplacez LITELLM_MASTER_KEY par une clé à vous (elle doit commencer par sk-) :
echo "sk-$(openssl rand -hex 16)"
docker compose up -d
docker compose logs -f ollama-pull      # téléchargement des modèles (≈ 1,3 Go), puis Ctrl+C
docker compose ps                       # ollama et litellm doivent être « healthy »
```

### 2. Installer le client

```bash
cd ../lab-00-mise-en-place
uv venv --python 3.12 && source .venv/bin/activate
uv pip install -r requirements.txt
```

### 3. Compléter le code

Ouvrez `starter/hello_llm.py` et complétez les trois TODO : l'appel simple, l'activation du streaming avec usage, puis la mesure du premier token.

```bash
python starter/hello_llm.py                       # modèle par défaut : local/qwen2.5-1.5b
python starter/hello_llm.py local/qwen2.5-0.5b    # ou un autre alias
python starter/hello_llm.py groq/gpt-oss-20b      # si vous avez ajouté GROQ_API_KEY
```

Sans Python local : `docker compose run --rm lab starter`.

### 4. Vérifier

```bash
python check.py
```

## Critères de validation

- [ ] `_stack/.env` existe, n'est **pas** suivi par git, et la clé par défaut a été changée ;
- [ ] aucune clé d'API dans les fichiers indexés (`git add`) ;
- [ ] LiteLLM répond et accepte votre clé ;
- [ ] votre script produit `results.json`, avec un usage et un TTFT mesurés en streaming.

## Questions pour aller plus loin

- Comparez `local/qwen2.5-0.5b`, `local/qwen2.5-1.5b` et un modèle Groq : TTFT, débit, qualité. Lequel a le TTFT le plus faible, et pourquoi ce n'est pas forcément le plus rapide au total ?
- Lancez deux scripts en même temps : que devient le débit de chacun ? (indice : `OLLAMA_NUM_PARALLEL`)
- Regardez les en-têtes `x-litellm-*` d'une réponse (`curl -i`) : quel temps la passerelle ajoute-t-elle ?

## Dépannage

| Symptôme | Cause probable | Solution |
|---|---|---|
| `401` de LiteLLM | la clé utilisée n'est pas `LITELLM_MASTER_KEY` | le script lit `_stack/.env` ; sinon, exportez `LLM_API_KEY` |
| `Connection refused` sur :4000 | LiteLLM attend qu'Ollama soit sain | `docker compose ps`, puis `docker compose logs litellm` |
| `model 'qwen2.5:1.5b' not found` | téléchargement non terminé | `docker compose logs ollama-pull` |
| Réponses très lentes | modèle trop gros pour la RAM, ou swap | utilisez `local/qwen2.5-0.5b`, augmentez la mémoire de Docker Desktop |
| La clé changée n'est pas prise en compte | conteneur non recréé | `docker compose up -d litellm` |
