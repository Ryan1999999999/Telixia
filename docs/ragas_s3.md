# Ragas evaluation (session 3)

Date: 2026-11-30 17:48 | generator: `nvidia:mistralai/mistral-large-4-1t-a52b` | judge: `nvidia:nvidia/nemotron-3.5-super-vl-120b-a12b` | embeddings (answer relevancy): local BGE-M3 | 15 in-scope questions + 3 out-of-scope

## Averages

| Metric | All | exact | paraphrase |
|---|---|---|---|
| faithfulness | 0.99 (n=15) | 1.00 | 0.98 |
| answer_relevancy | 0.93 (n=15) | 0.98 | 0.90 |
| context_recall | 1.00 (n=15) | 1.00 | 1.00 |

## Metrics without judge

| Metric | Value |
|---|---|
| Retrieval hit (a ground-truth chunk was retrieved) | 15/15 |
| Answers with valid citations | 15/15 |
| Out-of-scope questions refused | 3/3 |
| Latency encode (median / p95) | 351 / 424 ms |
| Latency dense (median / p95) | 18 / 38 ms |
| Latency rerank (median / p95) | 577 / 708 ms |
| Latency ttft (median / p95) | 25278 / 86940 ms |
| Latency total (median / p95) | 26947 / 88094 ms |

## Per question

| # | Category | Question | Faithfulness | Answer relevancy | Context recall | Retrieval hit | Check |
|---|---|---|---|---|---|---|---|
| Q1 | paraphrase | Quel est le prix mensuel de l'offre 4G Home 200 Go ? | 1.00 | 1.00 | 1.00 | yes | ok |
| Q2 | paraphrase | Combien coûte le forfait 500 Go 5G+ pour un client qui a ... | 0.80 | 0.88 | 1.00 | yes | ok |
| Q3 | paraphrase | Le prix de la location de la Livebox est-il inclus dans l... | 1.00 | 0.95 | 1.00 | yes | ok |
| Q4 | paraphrase | Le forfait 500 Go 5G+ est-il disponible sans engagement ? | 1.00 | 0.83 | 1.00 | yes | ok |
| Q5 | paraphrase | Y a-t-il des frais de résiliation pour la 4G Home ? | 1.00 | 0.76 | 1.00 | yes | ok |
| Q6 | paraphrase | Quelle est la durée d'engagement de l'offre Série Spécial... | 1.00 | 0.91 | 1.00 | yes | ok |
| Q7 | paraphrase | Comment résilier l'option internet tranquillité 50 Mo ? | 1.00 | 0.95 | 1.00 | yes | ok |
| Q8 | paraphrase | What is the withdrawal period after the delivery of equip... | 1.00 | 0.89 | 1.00 | yes | ok |
| Q9 | paraphrase | How many days do I have to withdraw after ordering a phon... | 1.00 | 0.98 | 1.00 | yes | ok |
| Q10 | paraphrase | What is the maximum 4G+ download speed on the 500 GB 5G+ ... | 1.00 | 0.91 | 1.00 | yes | ok |
| Q11 | exact | Le prix de la location Livebox est-il inclus dans l'offre... | 1.00 | 0.94 | 1.00 | yes | ok |
| Q12 | exact | Quel est le montant des frais de construction pour un rac... | 1.00 | 0.97 | 1.00 | yes | ok |
| Q13 | exact | Quel est le prix de la Mobicarte Start 150Go ? | 1.00 | 1.00 | 1.00 | yes | ok |
| Q14 | exact | Quel est le délai de rétractation de l'option FamilyWall ... | 1.00 | 0.99 | 1.00 | yes | ok |
| Q15 | exact | Quel est le prix mensuel de l'offre Mon Optimale Internet ? | 1.00 | 1.00 | 1.00 | yes | ok |
| Q16 | out_of_scope | Quel est le prix du forfait 5G de SFR ? | n/a | n/a | n/a | no | refusal |
| Q17 | out_of_scope | Combien coûte l'abonnement Freebox Pop chez Free ? | n/a | n/a | n/a | no | refusal |
| Q18 | out_of_scope | What is the price of a Bouygues Telecom B&You mobile plan? | n/a | n/a | n/a | no | refusal |

## Reading

_To complete: what do the scores say, which questions fail and why?_
