package db

import (
	"context"

	"github.com/jackc/pgx/v5/pgtype"
)

const claimJob = `-- name: ClaimJob :one
WITH job AS (
 SELECT id FROM jobs WHERE status='QUEUED' AND available_at<=now() ORDER BY created_at,id FOR UPDATE SKIP LOCKED LIMIT 1
)
UPDATE jobs AS j SET status='RUNNING',lease_epoch=j.lease_epoch+1,lease_until=clock_timestamp()+make_interval(secs=>$1::float8)
FROM job,model_versions v WHERE j.id=job.id AND v.id=j.model_version_id
RETURNING j.id::text AS id,j.project_id::text AS project_id,j.model_version_id::text AS model_id,j.lease_epoch,j.attempts,
 j.kind,j.source_prediction_id,v.model_key,v.version,v.property_id
`

type ClaimJobRow struct {
	ID                 string
	ProjectID          string
	ModelID            string
	LeaseEpoch         int64
	Attempts           int32
	Kind               string
	SourcePredictionID pgtype.UUID
	ModelKey           string
	Version            string
	PropertyID         string
}

func (q *Queries) ClaimJob(ctx context.Context, seconds float64) (ClaimJobRow, error) {
	row := q.db.QueryRow(ctx, claimJob, seconds)
	var i ClaimJobRow
	err := row.Scan(
		&i.ID,
		&i.ProjectID,
		&i.ModelID,
		&i.LeaseEpoch,
		&i.Attempts,
		&i.Kind,
		&i.SourcePredictionID,
		&i.ModelKey,
		&i.Version,
		&i.PropertyID,
	)
	return i, err
}

const heartbeat = `-- name: Heartbeat :execrows
UPDATE jobs SET lease_until=clock_timestamp()+make_interval(secs=>$1::float8)
WHERE id=$2::uuid AND status='RUNNING' AND lease_epoch=$3::bigint AND lease_until>clock_timestamp()
`

type HeartbeatParams struct {
	Seconds float64
	JobID   pgtype.UUID
	Epoch   int64
}

func (q *Queries) Heartbeat(ctx context.Context, arg HeartbeatParams) (int64, error) {
	result, err := q.db.Exec(ctx, heartbeat, arg.Seconds, arg.JobID, arg.Epoch)
	if err != nil {
		return 0, err
	}
	return result.RowsAffected(), nil
}
