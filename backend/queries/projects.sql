-- name: GetProject :one
SELECT id::text AS id, name, description, created_at, archived_at FROM projects WHERE id=$1 AND owner_id=$2;
-- name: CreateProject :one
INSERT INTO projects(owner_id,name,description) VALUES ($1,$2,$3)
RETURNING id::text AS id,name,description,created_at,archived_at;
