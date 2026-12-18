-- Read-only. Supply the outing UUID as psql variable outing.
-- A missing final batch cannot be inferred from the rows alone. Check the phone's final ack.
WITH batches AS (
  SELECT id, created_at, (payload->>'batch')::int AS batch,
         payload->>'page' AS page, (payload->>'lost')::int AS lost,
         payload->'events' AS events, artifacts <> '{}'::jsonb AS attached
  FROM mobile_inference_diagnostics
  WHERE payload->>'schema' = 'trial-1' AND payload->>'session_id' = (:'outing')::uuid::text
), timeline AS (
  SELECT batch, id, created_at, page, lost, attached, e, (e->>'seq')::int AS seq
  FROM batches CROSS JOIN LATERAL jsonb_array_elements(events) e
)
SELECT batch, id, created_at, page, seq,
       seq - lag(seq,1,0) OVER (ORDER BY batch,seq) - 1 AS missing_events,
       batch - dense_rank() OVER (ORDER BY batch) AS cumulative_batch_gaps,
       lost, attached, e->>'utc' AS utc, e->>'name' AS event, e->>'step' AS step,
       e->>'attempt' AS attempt, e->'data'->>'id' AS action,
       e->'data'->>'outcome' AS outcome, e->'data'->>'score' AS score,
       e->'data'->>'noWater' AS no_water, e->'data'->>'fps' AS fps
FROM timeline ORDER BY batch,seq;
