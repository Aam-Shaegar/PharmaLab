-- name: UserCredential :one
SELECT id::text AS id, email, password_hash, role FROM users WHERE email = $1 AND disabled_at IS NULL;
-- name: CreateUser :exec
INSERT INTO users (email, password_hash, role) VALUES ($1,$2,$3);
