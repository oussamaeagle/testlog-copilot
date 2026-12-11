# TestLog Copilot – assistant IA pour les rapports d'anomalies

Assistant qui **classe**, **résume** et **répond aux questions** sur une base de rapports d'anomalies, construit sur **1 837 bugs publics de Firefox** (Bugzilla de Mozilla, 8 composants, 2020–2026). On y trouve aussi bien des rapports utilisateurs que des échecs de tests automatisés intermittents, c'est-à-dire le quotidien d'une équipe de validation.

**Stack :** Python, scikit-learn, LangChain (`langchain-core` : documents, retriever, prompts, chaînes), Claude (SDK `anthropic`), SQL (SQLite), Streamlit, pytest.

## Résultats

### Classement automatique vers le composant responsable

Jeu de test de 368 rapports (20 %, stratifié), jamais vus pendant l'entraînement ni le choix du modèle.

| Modèle | F1 macro | Exactitude |
|---|---:|---:|
| **TF-IDF (mots + caractères) + SVM linéaire** | **0,899** | 0,897 |
| Même modèle, découpage temporel (test = 20 % de bugs les plus récents) | 0,849 | 0,883 |
| Référence : classe majoritaire | 0,030 | 0,136 |

En validation croisée (5 plis), le SVM linéaire (0,873) devance la régression logistique (0,871) et Naive Bayes (0,841). Le F1 par composant va de 0,85 (Tabbed Browser, souvent confondu avec Sidebar depuis l'arrivée des onglets verticaux) à 0,97 (Downloads Panel). Détail : [`reports/classification_metrics.json`](reports/classification_metrics.json).

### Questions-réponses : part de réponses correctes

Jeu de 140 questions généré depuis la base ([`eval/qa_set.jsonl`](eval/qa_set.jsonl)), réponses attendues calculées en SQL, notation automatique sans juge LLM ([`eval/run_eval.py`](eval/run_eval.py)).

| Famille de questions | n | Mode hors-ligne |
|---|---:|---:|
| Champ d'un bug (« Quelle est la sévérité du bug 1964361 ? ») | 40 | 100 % |
| Statistiques (« Combien de bugs S2 dans Sidebar ? », « Quel composant a le plus de bugs en 2025 ? ») | 40 | 100 % |
| Recherche d'un bug à partir d'une description vague (bon bug en 1re position) | 60 | 83,3 % (91,7 % dans le top 5) |
| **Total** | **140** | **92,9 %** |

Les 100 % des deux premières familles mesurent surtout le pipeline SQL : en mode hors-ligne, le traducteur de questions est fait de règles écrites pour ces formulations. Le mode LLM (Claude génère le SQL et rédige la réponse) accepte des questions libres ; son score se mesure avec `python eval/run_eval.py --mode llm` (identifiants Anthropic nécessaires).

## Fonctionnement

```
question ──► routeur ──► SQL (lecture seule) ──────────┐
                │        Claude : texte → SQL         │
                │        hors-ligne : règles          ├──► réponse citant les bugs [bug N]
                └──────► retriever LangChain (TF-IDF) ┘    Claude ou mise en forme directe
```

- **Classement** ([`src/classify.py`](src/classify.py)) : TF-IDF sur le titre (pondéré) et la description, n-grammes de mots et de caractères. Option `--llm N` : classement zero-shot par Claude sur N bugs du test, pour comparer au modèle classique.
- **Résumé** ([`src/summarize.py`](src/summarize.py)) : Claude produit un résumé structuré (problème, reproduction, attendu / obtenu, impact, piste). En mode hors-ligne, un résumé extractif repère les rubriques des rapports Mozilla (*STR*, *Expected*, *Actual*) et complète avec les phrases les plus représentatives.
- **Questions-réponses** ([`src/copilot.py`](src/copilot.py)) : combine une requête SQL sur une connexion SQLite **en lecture seule** (seules les requêtes `SELECT` uniques sont acceptées) et un retriever LangChain ([`src/retriever.py`](src/retriever.py)).
- **LLM** ([`src/llm.py`](src/llm.py)) : Claude, appelé via le SDK officiel et exposé comme `Runnable` LangChain (`prompt | claude`). Le mode s'active tout seul si des identifiants sont présents ; sinon tout fonctionne en local, sans appel externe.

## Lancer le projet

```bash
pip install -r requirements.txt
python run_all.py                     # base SQLite, classifieur, jeu de questions, évaluation hors-ligne
streamlit run app/streamlit_app.py    # interface : Questions · Classer · Résumer · Explorer
pytest -q
```

Pour activer Claude : définir `ANTHROPIC_API_KEY` (modèle par défaut `claude-opus-5-5`, modifiable via `TESTLOG_MODEL`), puis `python run_all.py --llm` pour mesurer le mode LLM.

Pour recollecter les données : `python src/fetch_bugs.py --per-component 250` (API REST publique de bugzilla.mozilla.org).

## Structure

```
data/bugs.csv            rapports collectés (titre, composant, sévérité, description initiale, ...)
src/fetch_bugs.py        collecte via l'API REST Bugzilla
src/data.py              nettoyage + base SQLite
src/classify.py          classement (comparaison de modèles, test, contrôle temporel, option LLM)
src/retriever.py         retriever LangChain TF-IDF
src/llm.py               Claude + chaînes LangChain (classement, résumé, SQL, réponse)
src/summarize.py         résumé LLM / extractif
src/copilot.py           questions-réponses SQL + recherche
eval/                    jeu de questions et évaluation
app/streamlit_app.py     interface
reports/                 métriques
tests/                   tests pytest
```

## Limites

- Le jeu ne contient que des bugs **résolus** de 8 composants Firefox ; un nouveau rapport issu d'un autre composant sera forcément rangé dans l'un des 8.
- Les questions de la famille « recherche » sont construites à partir des titres dégradés (40 % des mots retirés), pas à partir de vraies requêtes de testeurs.
- Une partie des rapports sont des échecs de tests intermittents aux titres quasi identiques, ce qui explique la plupart des erreurs de recherche.

## Données

Rapports publics de [bugzilla.mozilla.org](https://bugzilla.mozilla.org), collectés via l'API REST. Les contenus appartiennent à leurs auteurs.
