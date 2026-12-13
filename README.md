# RAG for Books

Assistant de lecture qui répond aux questions sur des livres PDF et en prépare des résumés. Les réponses aux questions s'appuient sur les passages retrouvés et citent le fichier et la page source.

## Fonctionnalités

- Import de plusieurs livres PDF.
- Extraction du texte et découpage en passages.
- Indexation avec les embeddings Google `gemini-embedding-001`.
- Recherche sémantique et réponses générées par `gemini-3.5-flash-lite`.
- Résumé global du livre choisi.
- Affichage des extraits et pages sources, et téléchargement du PDF pendant la session.

L'index est conservé en mémoire pendant la session Streamlit uniquement. Les PDF numérisés sans couche texte nécessitent de l'OCR et ne sont pas encore pris en charge.

## Prérequis

- Python 3.11 ou plus récent.
- Une clé API Google AI Studio / Gemini. Créez-la dans [Google AI Studio](https://aistudio.google.com/apikey).
- Connexion Internet pour appeler l'API Gemini.

L'accès gratuit dépend des modèles disponibles, des quotas et de l'éligibilité du projet Google. Les limites peuvent entraîner des erreurs de quota. Consultez les tarifs et quotas actuels dans la [documentation Gemini](https://ai.google.dev/gemini-api/docs/pricing). Sur le niveau gratuit, Google peut utiliser les données envoyées pour améliorer ses produits. N'envoyez pas de documents confidentiels.

## Installation et lancement — Windows PowerShell

Ouvrez le terminal VS Code dans le dossier du dépôt, puis exécutez :

```powershell
python --version
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
$env:GEMINI_API_KEY = "votre-cle-api"
.\.venv\Scripts\python.exe -m streamlit run app.py
```

Remplacez `votre-cle-api` par la clé créée dans Google AI Studio. Si vous préférez, ne définissez pas la variable et saisissez la clé dans la barre latérale de l'application. La commande utilise directement Python du venv; l'activation de celui-ci n'est pas nécessaire.

Pour arrêter Streamlit, revenez au terminal et faites `Ctrl+C`.

## macOS / Linux

```bash
python3 --version
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
export GEMINI_API_KEY="votre-cle-api"
python -m streamlit run app.py
```

## Utilisation

1. Démarrez l'application.
2. Saisissez la clé Gemini si elle n'est pas définie dans l'environnement.
3. Importez un ou plusieurs PDF et cliquez sur **Indexer les livres**.
4. Choisissez un livre, puis posez une question ou ouvrez **Résumer le livre**.
5. Consultez les passages cités sous les réponses.

## Modèles configurés

Les identifiants sont définis en haut de `app.py` :

- Génération de réponses et résumés : `gemini-3.5-flash-lite`.
- Embeddings pour documents et questions : `gemini-embedding-001`.

## Limites

- L'index n'est pas persistant et est recréé après fermeture ou changement des PDF.
- Pas d'OCR pour les pages scannées sans couche texte.
- Indexation et génération appellent l'API Google; il faut rester dans les quotas de son compte.
- Sur l'offre gratuite, le contenu envoyé peut être utilisé pour améliorer les produits Google.
