# Telixia — Frontend (Session 5)

Interface de **Telixia, Telecom Intelligence Copilot** : un copilote RAG gouverné qui répond aux questions sur les offres et contrats Orange, **en streaming**, avec **chaque affirmation reliée à sa source** et les **métriques de performance** de chaque réponse.

- **Stack** : Next.js 14 (App Router) · React 18 · TypeScript strict · Tailwind CSS · `@microsoft/fetch-event-source` · `react-markdown` + `remark-gfm` · `recharts` · `lucide-react`
- **Backend** : API FastAPI de la session 4 (`backend/`), en SSE sur `POST /api/v1/chat/stream`

---

## Démarrage

Prérequis : Node ≥ 18, l'API Telixia lancée sur le port 8000 (Docker : PostgreSQL + Qdrant).

```powershell
# 1. Backend (depuis telixia/, venv activé)
docker compose up -d
cd backend
python -m uvicorn main:app --port 8000

# 2. Frontend (autre terminal)
cd frontend
copy .env.local.example .env.local    # NEXT_PUBLIC_API_URL=http://127.0.0.1:8000
npm install
npm run dev                           # http://localhost:3000
```

| Variable | Rôle |
|---|---|
| `NEXT_PUBLIC_API_URL` | Adresse de l'API FastAPI. Préfixe `NEXT_PUBLIC_` : seule variable lue par le navigateur, intégrée au build. **Jamais de secret ici.** |

Le navigateur appelle directement l'API (pas de proxy Next.js, qui peut bufferiser le flux). Le backend autorise `http://localhost:3000` en CORS.

---

## Visite guidée

### 1. Accueil

![Écran d'accueil](docs/screenshots/01-accueil.png)

1. **Statut RAG en direct** : interroge `GET /health` toutes les 30 s (vert = PostgreSQL, Qdrant, LLM et modèles OK ; ambre = dégradé ; rouge = API injoignable).
2. **Thème clair / sombre** : appliqué instantanément (variables CSS), mémorisé dans `localStorage`, suit le réglage du système à la première visite, sans flash au chargement (script inline exécuté avant le premier rendu).
3. **Questions suggérées** : un clic envoie la question.
4. **Zone de saisie** : s'agrandit avec le texte, Entrée pour envoyer, Maj+Entrée pour aller à la ligne, compteur limité à 2000 caractères (mêmes limites que la validation Pydantic côté API).
5. **Panneau Performances repliable** (préférence mémorisée) ; sur petit écran, il devient un panneau coulissant.

### 2. Réponse en cours de génération

![Streaming](docs/screenshots/02-streaming.png)

1. **Indicateur d'étape** alimenté par les événements `status` : « Recherche… » puis « Rédaction de la réponse… ». Les **sources arrivent avant le premier mot** (`5 sources trouvées`).
2. **Bouton Stop** : `AbortController.abort()` ferme la connexion ; le backend détecte la déconnexion et arrête la lecture du flux LLM au token suivant (aucun quota gaspillé). L'interface affiche « Génération interrompue » avec « Relancer ».
3. **TTFT mesuré dans le navigateur** (`performance.now()`), complété à la fin par la mesure serveur.

### 3. Panneau de source (clic sur un badge `[n]`)

![Panneau de source](docs/screenshots/03-panneau-source.png)

1. **Confiance estimée** : score du reranker transformé en 0–100 %, avec le score brut affiché (voir *Calibration*).
2. **Extrait transmis au modèle** : le texte complet de la section, exactement ce que le LLM a lu.
3. **Provenance** chargée à l'ouverture via `GET /api/v1/documents/{doc_id}` : type de document, date de publication, nombre de pages, date d'ingestion et **empreinte SHA-256 du PDF** (preuve de la version exacte utilisée).
4. **Ouvrir le PDF** à la bonne page (`#page=N`) et **Copier la référence**.

Échap ferme le panneau ; le focus clavier va sur le bouton de fermeture.

### 4. Question de comparaison et métriques

![Question de comparaison](docs/screenshots/04-comparaison.png)

1. **Badges de citation dans le texte** : vert = source réellement citée (validée par le contrôle de conformité du backend). Les `[n]` du texte deviennent des boutons (transformation Markdown → lien `#cite-n` → composant).
2. **Pied de réponse** : statut du contrôle (« Citations vérifiées »), « Analyse approfondie », « Depuis le cache », liste des sources (grises si non citées) et confiance de chaque source citée.
3. **Raisonnement adaptatif** : niveau choisi par le moteur et pourquoi (voir plus bas).
4. **Note honnête sur la confiance** : pour une réponse de synthèse, la confiance par passage est basse par construction ; l'interface l'explique au lieu d'afficher une fausse alerte.
5. **KPI** : TTFT, latence totale (navigateur + serveur), débit en tokens/s, confiance estimée, puis latence par étape (graphe `recharts`).

### 5. Refus hors périmètre

![Refus](docs/screenshots/05-refus.png)

1. Question sur un concurrent : Telixia répond par la **phrase de refus fixe** au lieu d'inventer.
2. Le contrôle de conformité classe la réponse **« Hors périmètre »**.

---

## Architecture

```
app/page.tsx                 assemble la page (seul composant qui utilise le hook)
hooks/useChatStream.ts       toute la logique réseau : SSE, buffer de tokens, Stop, mesures
hooks/useTheme.ts            thème clair/sombre
components/
  Header.tsx, RagStatus.tsx, ThemeToggle.tsx, TelixiaLogo.tsx
  ChatWindow.tsx             liste des messages + défilement intelligent
  ChatInput.tsx              zone de saisie
  WelcomeScreen.tsx          écran d'accueil
  MessageBubble.tsx          un message (Markdown, badges, états) — React.memo
  CitationPill.tsx           badge [n]
  SourceDrawer.tsx           panneau de source + provenance
  AnalyticsPanel.tsx         métriques
lib/types.ts                 contrat d'API (miroir des DTO Pydantic)
lib/format.ts                seuils de confiance, formats, [n] → liens
tailwind.config.ts, app/globals.css   design system (tokens CSS clair/sombre)
```

**Séparation des responsabilités** : un hook personnalisé contient toute la logique (réseau, état, mesures), les composants ne font qu'afficher ce qu'ils reçoivent.

### Contrat SSE

| Événement | Contenu | Usage dans l'interface |
|---|---|---|
| `status` | `step` (`retrieval` / `generation`), `message` | indicateur d'étape |
| `sources` | `citations[]` : n, titre, section, page, URL, `rerank_score`, `confidence`, texte complet | panneau de source, badges |
| `token` | `content` | texte affiché au fil de l'eau |
| `done` | réponse, sources marquées `cited`, `check`, `cached`, `total_latency_ms`, `ttft_ms`, `timings`, `usage`, `reasoning` | métriques, statut final |
| `error` | `message` | bandeau d'erreur + Réessayer |

Les types sont une **union discriminée** sur `type` : dans `switch (event.type)`, TypeScript connaît les champs de chaque branche, et un `never` dans `default` fait échouer la compilation si un type d'événement n'est pas géré.

---

## Choix techniques

**Pourquoi `fetch-event-source` et pas `EventSource`** : `EventSource` ne fait que des GET, sans corps ni en-têtes. Notre question part en POST avec un JSON validé. Options : `openWhenHidden: true` (changer d'onglet ne relance pas la question) et `onerror` qui relance l'erreur (**pas de nouvelle tentative automatique**, qui rappellerait le LLM gratuit).

**Performance du rendu** : les tokens vont dans un `useRef` (pas de re-rendu) et sont reportés dans l'état au plus une fois par image via `requestAnimationFrame`, au lieu d'un `setState` par token. Mises à jour fonctionnelles (pas de closure périmée), clés stables, `React.memo` sur les messages : pendant le streaming, seul le message en cours est re-rendu.

**Sécurité** : réponses rendues avec `react-markdown` (jamais `dangerouslySetInnerHTML`), le HTML brut éventuel du LLM est ignoré (pas d'XSS). Liens externes en `rel="noopener noreferrer"`.

**Cache** : une réponse vérifiée déjà calculée est rejouée instantanément (badge « Depuis le cache »). Le panneau affiche alors le temps réel (≈ 0,01 s) et, à part et étiqueté « exécution d'origine », les durées et tokens du calcul initial.

### Calibration de la confiance

Le reranker (`mmarco` cross-encoder) renvoie un logit non borné (≈ −10 à 11). Le backend le convertit :

```
confiance = 1 / (1 + e^(−(score − 6,0) / 1,5))
```

Seuils d'affichage : vert > 85 %, ambre 70–85 %, rouge < 70 %. Les paramètres 6,0 / 1,5 ont été **vérifiés sur données** (`eval/calibrate_confidence.py`, 15 questions du jeu doré + 8 hors périmètre, sans appel au LLM) : 11/15 questions du périmètre en vert, 8/8 hors périmètre en rouge. La régression logistique proposait 2,94 / 1,87 (13/15 en vert) mais affichait la question SFR en vert à 90 % : rejeté, car un concurrent affiché « fiable » est l'erreur la plus coûteuse pour un outil gouverné. C'est une **confiance estimée**, pas une probabilité garantie.

### Raisonnement adaptatif

Le LLM (Nemotron via l'endpoint gratuit NVIDIA) peut « réfléchir » avant de répondre. C'est utile pour les synthèses mais coûteux en temps : ce raisonnement caché précède le premier mot visible.

| Mesure | `none` | `low` |
|---|---|---|
| TTFT question factuelle | ≈ 2 s | 8 à 48 s |
| Tokens générés | 15–30 | 230–1 200 |
| Question de comparaison | refus | réponse construite à partir de plusieurs sources |

Le moteur choisit donc **par question** :
- question de comparaison / synthèse (`comparez`, `différences`, `moins cher`, `toutes les offres`…, accents et fautes tolérés) → **approfondi** ;
- sinon → **rapide** ;
- **escalade** : si la réponse rapide est un refus alors que des sources pertinentes existent, la question est reposée en mode approfondi. Le refus rapide n'est jamais montré (ses tokens sont retenus tant qu'ils ressemblent au début de la phrase de refus).

---

## Limites connues

- **TTFT sur l'endpoint gratuit** : notre pipeline (encodage + recherche + reranking) prend ≈ 1–1,5 s ; le reste est la file d'attente du LLM gratuit et, en mode approfondi, son raisonnement (12 à 45 s observés sur les comparaisons). Un endpoint payant ou auto-hébergé supprimerait la file d'attente.
- **Confiance et questions de synthèse** : le reranker juge chaque passage contre la question entière ; une question de comparaison obtient donc des scores bas même quand la réponse est correcte. L'interface le signale.
- **Questions en anglais** : documents en français → scores du reranker plus bas en cross-langue.
- **Routage par mots-clés** : simple et transparent, mais ne couvre pas toutes les formulations ; l'escalade sert de filet de sécurité. Piste : un petit classifieur entraîné.

---

## Tests

```powershell
cd backend
python -m pytest      # API (contrat SSE, erreurs) + routage du raisonnement
```

Vérifications manuelles : thèmes et persistance après rafraîchissement, streaming, Stop (requête annulée dans l'onglet Réseau, F12), badges et panneau de source, panneau Performances replié/déplié, affichage étroit, console sans erreur.
