# RAG for Books

Un assistant de lecture qui répond aux questions sur les livres PDF que vous lui fournissez. Il peut aussi préparer un résumé d'un livre précis. Les réponses s'appuient sur les passages retrouvés et indiquent le nom du fichier et la page source.

## Fonctionnalités

- Importer un ou plusieurs PDF.
- Indexer leur texte avec des embeddings OpenAI et une recherche vectorielle en mémoire.
- Poser une question sur un livre sélectionné ou demander un résumé global.
- Voir les extraits utilisés, avec le numéro de page.
- Télécharger à nouveau les PDF fournis pendant la session.

Le prototype traite les PDF dans la mémoire de la session Streamlit. L'index n'est pas conservé après la fermeture ou le redémarrage de la session. Les PDF numérisés sans couche texte ne sont pas encore pris en charge par OCR.

## Démarrer

Prérequis : Python 3.10 ou supérieur et une clé API OpenAI.

```bash
python -m venv .venv
```

Windows PowerShell :

```powershell
.venv\Scripts\Activate.ps1
pip install -r requirements.txt
$env:OPENAI_API_KEY="votre-cle-api"
streamlit run app.py
```

macOS / Linux :

```bash
source .venv/bin/activate
pip install -r requirements.txt
export OPENAI_API_KEY="votre-cle-api"
streamlit run app.py
```

Puis ouvrez l'adresse locale indiquée par Streamlit. La clé API peut aussi être saisie dans la barre latérale; elle reste alors dans la session du navigateur et n'est pas écrite dans un fichier par l'application.

## Utilisation

1. Ajoutez un ou plusieurs PDF.
2. Choisissez « Indexer les livres ».
3. Sélectionnez le livre à étudier.
4. Posez une question ou choisissez « Résumer ce livre ».
5. Vérifiez les pages et extraits affichés avec la réponse.

Utilisez uniquement des livres que vous avez le droit de traiter. Le contenu des PDF et les requêtes sont envoyés à l'API OpenAI pour créer les embeddings et les réponses.

## Configuration

Par défaut, l'application utilise `text-embedding-3-small` pour les embeddings et `gpt-4.1-mini` pour les réponses. Les noms de modèles peuvent être modifiés dans `app.py`.

## Limites du prototype

- Index temporaire en mémoire, sans compte utilisateur ni base persistante.
- Extraction des PDF avec une couche texte uniquement; pas encore d'OCR.
- La recherche est limitée aux documents importés dans la session en cours.
- Les résumés s'appuient sur le contenu extrait; vérifiez les citations dans le PDF d'origine.

## Structure

- `app.py` : interface Streamlit, extraction PDF, indexation et réponses RAG.
- `requirements.txt` : dépendances Python.
