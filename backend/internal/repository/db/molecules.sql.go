package db

import (
	"context"

	"github.com/jackc/pgx/v5/pgtype"
)

const saveMolecule = `-- name: SaveMolecule :one
INSERT INTO molecules(project_id,canonical_smiles,metadata) VALUES ($1,$2,$3)
ON CONFLICT(project_id,canonical_smiles) DO UPDATE SET metadata=molecules.metadata||EXCLUDED.metadata RETURNING id::text AS id
`

type SaveMoleculeParams struct {
	ProjectID       pgtype.UUID
	CanonicalSmiles string
	Metadata        []byte
}

func (q *Queries) SaveMolecule(ctx context.Context, arg SaveMoleculeParams) (string, error) {
	row := q.db.QueryRow(ctx, saveMolecule, arg.ProjectID, arg.CanonicalSmiles, arg.Metadata)
	var id string
	err := row.Scan(&id)
	return id, err
}
