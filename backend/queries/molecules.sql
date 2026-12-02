-- name: SaveMolecule :one
INSERT INTO molecules(project_id,canonical_smiles,metadata) VALUES ($1,$2,$3)
ON CONFLICT(project_id,canonical_smiles) DO UPDATE SET metadata=molecules.metadata||EXCLUDED.metadata RETURNING id::text AS id;
