-- name: ClaimJob :one
WITH job AS (
 SELECT id FROM jobs WHERE status='QUEUED' AND available_at<=now() ORDER BY created_at,id FOR UPDATE SKIP LOCKED LIMIT 1
)
UPDATE jobs AS j SET status='RUNNING',lease_epoch=j.lease_epoch+1,lease_until=clock_timestamp()+make_interval(secs=>sqlc.arg(seconds)::float8)
FROM job,model_versions v WHERE j.id=job.id AND v.id=j.model_version_id
RETURNING j.id::text AS id,j.project_id::text AS project_id,j.model_version_id::text AS model_id,j.lease_epoch,j.attempts,
 j.kind,j.source_prediction_id,v.model_key,v.version,v.property_id;
-- name: Heartbeat :execrows
UPDATE jobs SET lease_until=clock_timestamp()+make_interval(secs=>sqlc.arg(seconds)::float8)
WHERE id=sqlc.arg(job_id)::uuid AND status='RUNNING' AND lease_epoch=sqlc.arg(epoch)::bigint AND lease_until>clock_timestamp();
