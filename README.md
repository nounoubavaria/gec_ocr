# DOC OCR

Moteur OCR containerisé pour l'extraction de texte depuis des fichiers PDF, avec deux méthodes : Tesseract (rapide) et DeepSeek-OCR (avancé via LLM).

## Fonctionnalités

- **Double moteur OCR** : Tesseract ou DeepSeek-OCR
- **Multilingue** : Anglais, Français, Arabe (Tesseract)
- **6 modes d'extraction** : ocr, text, markdown, layout, figure, grounding (DeepSeek)
- **Support GPU** : Accélération NVIDIA optionnelle

## Démarrage rapide

```bash
# Lancer les services
docker-compose up -d --build

# Télécharger le modèle DeepSeek-OCR (~6.7GB)
docker exec ollama-service ollama pull deepseek-ocr

# Vérifier le statut
curl http://host@adress:8000/health
```

### Activer le GPU (optionnel)

Décommenter la section `deploy` dans `docker-compose.yml`, puis :
```bash
docker-compose down && docker-compose up -d
```

## API

| Endpoint | Méthode | Description |
|----------|---------|-------------|
| `/extract` | POST | Extraction via Tesseract |
| `/extract-llm` | POST | Extraction via DeepSeek-OCR |
| `/health` | GET | État du service |
| `/llm-status` | GET | État d'Ollama |

## Utilisation

```bash
# Tesseract (rapide)
curl -X POST "http://host@adress:8000/extract" -F "file=@document.pdf"

# DeepSeek-OCR (avancé)
curl -X POST "http://host@adress:8000/extract-llm" -F "file=@document.pdf" -F "mode=markdown"
```

**Modes DeepSeek-OCR** : `ocr`, `text`, `markdown`, `layout`, `figure`, `grounding`

## Performance

| Moteur | Vitesse | GPU |
|--------|---------|-----|
| Tesseract | ~1-2s/page | Non |
| DeepSeek (CPU) | ~1-3min/page | Non |
| DeepSeek (GPU) | ~10-30s/page | Oui |

## Structure

```
src/
├── main.py           # Application FastAPI
├── ocr_engine.py     # Moteur Tesseract
└── llm_extractor.py  # Intégration DeepSeek-OCR
```

## Dépannage

```bash
docker-compose ps                              # Statut des conteneurs
docker exec ollama-service nvidia-smi          # Vérifier GPU
docker exec ollama-service ollama list         # Modèles installés
```
