# Fiche d'Évaluation MLOps & Benchmark RAG — Séance 3
## Mesure Quantitative de la Qualité du Retrieval & de la Génération

---

### 1. Fiche d'Identité de l'Évaluation

- **Nom du Projet :** Telixia — copilote RAG gouverné pour l'équipe marketing / CRM d'Orange France
- **Membres de l'Équipe :** Rayen Sghairi (projet individuel)
- **Modèle d'Embeddings (Bi-Encoder) :** `BAAI/bge-m3` (dense 1024 dimensions + sparse appris), index Qdrant HNSW (m=16, ef_construct=100, Cosine)
- **Modèle de Reranking (Cross-Encoder) :** `cross-encoder/mmarco-mMiniLMv2-L12-H384-v1` en production (`BAAI/bge-reranker-v2-m3` en mode qualité hors ligne, MRR@10 = 1,00 mais ~15 s sur CPU)
- **LLM Générateur :** `nvidia:mistralai/mistral-large-4-1t-a52b` (raisonnement `low`, citations obligatoires, refus explicite)
- **LLM Évaluateur (Judge) :** `nvidia:nvidia/nemotron-3.5-super-vl-120b-a12b` — volontairement différent du générateur (un modèle qui note ses propres réponses a tendance à se surnoter)
- **Outil :** Ragas 0.4.4 (API collections), embeddings d'Answer Relevancy : BGE-M3 local
- **Date :** 30/11/2026

---

### 2. Tableau Comparatif : Impact du Reranker sur le Retrieval

**Question de Test :** « Le forfait 500 Go 5G+ est-il disponible sans engagement ? »

| Rang | Document / Chunk ID (Recherche Dense Seule) | Score Cosine | Document / Chunk ID (Après Reranker Cross-Encoder) | Score Cross-Encoder |
| :-: | :--- | :-: | :--- | :-: |
| **1** | (RC) Forfait 250 Go Voyage 5G+ / Durée, renouvellement, résiliation (`mobile_forfait_250_go_voyage_5g::c0011`) | 0.7184 | (RC) Forfait 500 Go 5G+ / Durée, renouvellement, résiliation (`mobile_forfait_500_go_5g::c0010`) (rang avant : 3) | 10.579 |
| **2** | (RC) Forfait 500 Go 5G+ / Services et équipements (`mobile_forfait_500_go_5g::c0001`) | 0.7103 | (RC) Forfait 500 Go 5G+ / Services et équipements (`mobile_forfait_500_go_5g::c0001`) (rang avant : 2) | 9.958 |
| **3** | (RC) Forfait 500 Go 5G+ / Durée, renouvellement, résiliation (`mobile_forfait_500_go_5g::c0010`) | 0.7019 | (RC) Forfait 180 Go Voyage 5G+ / Durée, renouvellement, résiliation (`mobile_forfait_180_go_voyage_5g::c0010`) (rang avant : 4) | 9.710 |
| **4** | (RC) Forfait 180 Go Voyage 5G+ / Durée, renouvellement, résiliation (`mobile_forfait_180_go_voyage_5g::c0010`) | 0.7010 | (RC) Forfait 250 Go Voyage 5G+ / Durée, renouvellement, résiliation (`mobile_forfait_250_go_voyage_5g::c0011`) (rang avant : 1) | 9.411 |
| **5** | (RC) Forfait 500 Go 5G+ / Prix (`mobile_forfait_500_go_5g::c0008`) | 0.6929 | (RC) Forfait 100 Go 5G / Durée, renouvellement, résiliation (`mobile_forfait_100_go_5g::c0008`) (rang avant : 6) | 7.464 |

**Analyse qualitative :**  
La recherche dense seule place en tête « (RC) Forfait 250 Go Voyage 5G+ / Durée, renouvellement, résiliation » (cosine 0.7184). Les fiches récapitulatives (RC) d'Orange suivent toutes le même gabarit : les sections « Durée, renouvellement, résiliation » de forfaits différents emploient quasiment les mêmes phrases, donc leurs vecteurs sont presque identiques (écarts de cosine de l'ordre de 0,01). Le cross-encoder lit la question et le passage **ensemble** (attention conjointe) : il remonte « (RC) Forfait 500 Go 5G+ / Durée, renouvellement, résiliation » au rang 1 (rang 3 en dense seule), car il repère l'entité exacte demandée (« 500 Go 5G+ ») au lieu d'une offre voisine. Sur le gold set complet, le reranking fait passer le MRR@10 de 0,83 (dense seule) à 0,89 avec mmarco (production) et à 1,00 avec bge-reranker-v2-m3 (mode qualité).

---

### 3. Métriques d'Évaluation Ragas (Golden Dataset Benchmark)

Golden dataset : `data/benchmark_golden.json`, 15 questions validées à la main (+ 3 question(s) hors périmètre pour tester le refus). Latence E2E = encodage + recherche + reranking + génération complète par le LLM (API gratuite).

| ID Question | Question Posée | Faithfulness (Fidélité) $\ge 0.85$ | Answer Relevance $\ge 0.80$ | Context Recall $\ge 0.80$ | Latence E2E (ms) |
| :-: | :--- | :---: | :---: | :---: | :---: |
| **Q1** | Quel est le prix mensuel de l'offre 4G Home 200 Go ? | 1.00 | 1.00 | 1.00 | 7759 |
| **Q2** | Combien coûte le forfait 500 Go 5G+ pour un client qui a une offre ... | **0.80** ⚠ | 0.88 | 1.00 | 88094 |
| **Q3** | Le prix de la location de la Livebox est-il inclus dans l'offre Liv... | 1.00 | 0.95 | 1.00 | 8371 |
| **Q4** | Le forfait 500 Go 5G+ est-il disponible sans engagement ? | 1.00 | 0.83 | 1.00 | 28989 |
| **Q5** | Y a-t-il des frais de résiliation pour la 4G Home ? | 1.00 | **0.76** ⚠ | 1.00 | 24905 |
| **Q6** | Quelle est la durée d'engagement de l'offre Série Spéciale Livebox ... | 1.00 | 0.91 | 1.00 | 18185 |
| **Q7** | Comment résilier l'option internet tranquillité 50 Mo ? | 1.00 | 0.95 | 1.00 | 93902 |
| **Q8** | What is the withdrawal period after the delivery of equipment bough... | 1.00 | 0.89 | 1.00 | 34755 |
| **Q9** | How many days do I have to withdraw after ordering a phone change r... | 1.00 | 0.98 | 1.00 | 21970 |
| **Q10** | What is the maximum 4G+ download speed on the 500 GB 5G+ plan? | 1.00 | 0.91 | 1.00 | 34017 |
| **Q11** | Le prix de la location Livebox est-il inclus dans l'offre Cheat_Cod... | 1.00 | 0.94 | 1.00 | 12588 |
| **Q12** | Quel est le montant des frais de construction pour un raccordement ... | 1.00 | 0.97 | 1.00 | 74536 |
| **Q13** | Quel est le prix de la Mobicarte Start 150Go ? | 1.00 | 1.00 | 1.00 | 21809 |
| **Q14** | Quel est le délai de rétractation de l'option FamilyWall Premium ? | 1.00 | 0.99 | 1.00 | 16283 |
| **Q15** | Quel est le prix mensuel de l'offre Mon Optimale Internet ? | 1.00 | 1.00 | 1.00 | 24822 |
| **MOYENNE** | **Score Global du Moteur (15 questions)** | **0.99 / 1.00** | **0.93 / 1.00** | **1.00 / 1.00** | **34066 ms** (médiane 24822) |

**Métriques complémentaires (sans juge LLM) :**

- Chunk de référence retrouvé dans le contexte : 15/15
- Réponses avec citations valides (contrôle automatique des [n]) : 15/15
- Questions hors périmètre correctement refusées : 3/3

---

### 4. Décomposition Budgétaire de la Latence

Médianes mesurées sur les 18 questions du golden dataset (laptop Ryzen 5 7535HS, modèles sur CPU, LLM via l'API gratuite NVIDIA).

| Étape Technique du Pipeline RAG | Latence Mesurée (ms) | Seuil de Tolérance SLA (ms) | Statut |
| :--- | :---: | :---: | :---: |
| 1. Encodage de la requête (Bi-Encoder BGE-M3) | 351 (p95 424) | $< 30$ ms | [ ] Validé [x] Hors SLA |
| 2. Recherche Dense Qdrant (HNSW Top-10) | 18 (p95 38) | $< 40$ ms | [x] Validé [ ] Hors SLA |
| 3. Recherche Sparse BM25 (Top-20) | 1 à 3 (benchmark hybride) | $< 15$ ms | [x] Validé [ ] Hors SLA |
| 4. Fusion par Rangs RRF | 0,1 (benchmark hybride) | $< 5$ ms | [x] Validé [ ] Hors SLA |
| 5. Reranking Cross-Encoder (Top-5) | 577 (p95 708) | $< 150$ ms | [ ] Validé [x] Hors SLA |
| 6. Time-to-First-Token (TTFT) LLM | 25278 (p95 86940) | $< 600$ ms | [ ] Validé [x] Hors SLA |
| **LATENCE TOTALE AVANT AFFICHAGE** | **26225** | **$< 1 000$ ms** | [ ] CONFORME (hors SLA) |

Les étapes de recherche (Qdrant, BM25, RRF) respectent largement leur budget. Les dépassements viennent des étapes « modèle » : BGE-M3 et le cross-encoder tournent sur CPU (le SLA suppose un GPU), et le TTFT est dominé par la file d'attente de l'API gratuite (médiane 25 s, alors qu'une requête courte répond en ~1,7 s), plus la lecture d'environ 5 000 tokens de contexte. BM25 et RRF sont mesurés sur le benchmark hybride : la production utilise la voie dense seule (voir décisions ci-dessous).

---

### 5. Analyse des Échecs & Décisions MLOps

1. **Cas d'hallucination détecté (si Faithfulness $< 0.85$) :**  
   1 question(s) sous le seuil de 0,85 (moyenne 0.99).  
   Score le plus bas : **Q2** (faithfulness 0.80). Telixia répond « Le forfait 500 Go 5G+ coûte **69,99 € par mois** pour un client détenteur d'une Offre Internet Orange, Open, 4G Home ou 5G+ Home [1]. ». La réponse ajoute la liste des offres éligibles (« Open, 4G Home ou 5G+ Home »), absente de la référence. Vérification manuelle : ces termes figurent bien dans le contexte cité (Open, 4G Home, 5G+ Home) ; le juge a donc compté une affirmation sur cinq comme non appuyée alors qu'elle l'est (faux négatif probable du juge, pas une invention). Garde-fous déjà en place dans le prompt système : n'utiliser que les sources, citer chaque phrase [n], phrase de refus fixe si l'information manque ; un contrôle automatique vérifie que chaque citation renvoie à une source existante.  
   Answer relevancy la plus basse : Q5 (0.76), réponse correcte mais plus précise que la question (offre exacte nommée, information « sans engagement » ajoutée) : les questions régénérées par le juge s'éloignent de la question d'origine, la métrique pénalise la précision supplémentaire.  
2. **Décision d'architecture prise :**  
   - **Premier étage dense seul + cross-encoder** : une fois le reranker ajouté, la fusion hybride (dense + BM25 + sparse, RRF k=60) n'apporte plus de gain sur le gold set (MRR 0,89 vs 0,87 avec mmarco) et perd une question en top-10 ; les voies BM25/sparse restent activables (`RETRIEVAL_LANES`) pour les requêtes à mots-clés exacts.
   - **Reranker mmarco-mMiniLMv2 (118M) en production plutôt que bge-reranker-v2-m3 (568M)** : 0,6 s contre ~15 s sur CPU, Recall@5 conservé à 100 % ; la quantification int8, testée, a été rejetée (perte d'une question du top 5).
   - **10 candidats → 5 chunks enfants → sections parentes envoyées au LLM**, dédoublonnées par section : chercher petit (précision), lire grand (contexte suffisant).
   - **Raisonnement du LLM réglé sur `low`** : par défaut, le raisonnement caché consommait tout le budget de tokens (réponse vide ou tronquée) ; `low` donne une réponse complète 5 fois plus vite.
   - **Pistes pour respecter le SLA** : exécuter BGE-M3 et le cross-encoder sur le GPU (RTX 2050, déjà disponible), réduire le contexte envoyé (chunks enfants au lieu des sections complètes), mettre en cache les questions fréquentes, et passer à une offre LLM payante ou auto-hébergée pour supprimer la file d'attente.
   - **Limites de l'évaluation** : 15 questions seulement (un context recall de 1,00 est un plafond, pas une preuve), un seul juge LLM, questions majoritairement factuelles à une seule source ; à étendre avec des questions multi-documents et plus de questions à mots-clés exacts.
