-- name: LookupModel :one
SELECT id::text AS id,model_key,version,details,status FROM model_versions WHERE property_id=$1 AND status IN ('ACTIVE','AVAILABLE')
AND ((sqlc.arg(model_id)::text='' AND status='ACTIVE') OR (model_key=sqlc.arg(model_id) AND version=sqlc.arg(model_version)::text));
