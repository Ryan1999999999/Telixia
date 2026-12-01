-- remove the dummy conversation written by scripts/check_db.py
DELETE FROM chat.chat_sessions WHERE id = 'check-db-test';

-- 1. conversations saved
SELECT id AS session_id, left(title, 50) AS title, created_at FROM chat.chat_sessions ORDER BY created_at;

-- 2. questions and answers, with latency and number of sources
SELECT m.role, left(m.content, 60) AS content, m.check_status, round(m.latency_ms) AS latency_ms,
       (SELECT count(*) FROM chat.cited_chunks c WHERE c.message_id = m.id) AS sources
FROM chat.chat_messages m ORDER BY m.created_at;

-- 3. sources of the last answer (cited = referenced as [n] in the answer)
SELECT c.rank, c.cited, left(c.title, 35) AS title, left(c.section, 35) AS section, round(c.rerank_score::numeric, 2) AS score
FROM chat.cited_chunks c
WHERE c.message_id = (SELECT id FROM chat.chat_messages WHERE role = 'assistant' ORDER BY created_at DESC LIMIT 1)
ORDER BY c.rank;

-- 4. LLM audit: model and tokens used
SELECT provider, model, prompt_tokens, completion_tokens, estimated_cost_usd FROM audit.llm_calls ORDER BY created_at;
