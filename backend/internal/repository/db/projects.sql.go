package db

import (
	"context"

	"github.com/jackc/pgx/v5/pgtype"
)

const createProject = `-- name: CreateProject :one
INSERT INTO projects(owner_id,name,description) VALUES ($1,$2,$3)
RETURNING id::text AS id,name,description,created_at,archived_at
`

type CreateProjectParams struct {
	OwnerID     pgtype.UUID
	Name        string
	Description string
}

type CreateProjectRow struct {
	ID          string
	Name        string
	Description string
	CreatedAt   pgtype.Timestamptz
	ArchivedAt  pgtype.Timestamptz
}

func (q *Queries) CreateProject(ctx context.Context, arg CreateProjectParams) (CreateProjectRow, error) {
	row := q.db.QueryRow(ctx, createProject, arg.OwnerID, arg.Name, arg.Description)
	var i CreateProjectRow
	err := row.Scan(
		&i.ID,
		&i.Name,
		&i.Description,
		&i.CreatedAt,
		&i.ArchivedAt,
	)
	return i, err
}

const getProject = `-- name: GetProject :one
SELECT id::text AS id, name, description, created_at, archived_at FROM projects WHERE id=$1 AND owner_id=$2
`

type GetProjectParams struct {
	ID      pgtype.UUID
	OwnerID pgtype.UUID
}

type GetProjectRow struct {
	ID          string
	Name        string
	Description string
	CreatedAt   pgtype.Timestamptz
	ArchivedAt  pgtype.Timestamptz
}

func (q *Queries) GetProject(ctx context.Context, arg GetProjectParams) (GetProjectRow, error) {
	row := q.db.QueryRow(ctx, getProject, arg.ID, arg.OwnerID)
	var i GetProjectRow
	err := row.Scan(
		&i.ID,
		&i.Name,
		&i.Description,
		&i.CreatedAt,
		&i.ArchivedAt,
	)
	return i, err
}
