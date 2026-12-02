package db

import (
	"context"
)

const lookupModel = `-- name: LookupModel :one
SELECT id::text AS id,model_key,version,details,status FROM model_versions WHERE property_id=$1 AND status IN ('ACTIVE','AVAILABLE')
AND (($2::text='' AND status='ACTIVE') OR (model_key=$2 AND version=$3::text))
`

type LookupModelParams struct {
	PropertyID   string
	ModelID      string
	ModelVersion string
}

type LookupModelRow struct {
	ID       string
	ModelKey string
	Version  string
	Details  []byte
	Status   string
}

func (q *Queries) LookupModel(ctx context.Context, arg LookupModelParams) (LookupModelRow, error) {
	row := q.db.QueryRow(ctx, lookupModel, arg.PropertyID, arg.ModelID, arg.ModelVersion)
	var i LookupModelRow
	err := row.Scan(
		&i.ID,
		&i.ModelKey,
		&i.Version,
		&i.Details,
		&i.Status,
	)
	return i, err
}
