-- Read-only Phase 5 review. Pass the session UUID shown below the phone's pads:
-- docker compose exec -T db psql -U swimmable -v ON_ERROR_STOP=1 \
--   -v session_id="$SESSION_ID" < docs/2026-12-18-mobile-inference-test/2026-12-22-phase-5-review.sql
\pset pager off
SELECT count(*) AS received_batches,
       min(created_at) AS first_receipt,
       max(created_at) AS last_receipt,
       max((payload->>'batch')::integer) AS latest_batch,
       max(coalesce((payload->>'lost')::integer, 0)) AS reported_delivery_gaps
FROM mobile_inference_diagnostics
WHERE payload->>'schema' = 'mobile-1'
  AND payload->>'session_id' = :'session_id';

SELECT d.created_at, d.id AS diagnostic_id,
       d.payload->>'batch' AS batch,
       event->>'name' AS summary,
       event->'data' AS data,
       d.artifacts
FROM mobile_inference_diagnostics AS d
CROSS JOIN LATERAL jsonb_array_elements(d.payload->'events') AS event
WHERE d.payload->>'schema' = 'mobile-1'
  AND d.payload->>'session_id' = :'session_id'
ORDER BY (d.payload->>'batch')::integer, d.created_at;
