package db

import (
	"context"
)

const createUser = `-- name: CreateUser :exec
INSERT INTO users (email, password_hash, role) VALUES ($1,$2,$3)
`

type CreateUserParams struct {
	Email        string
	PasswordHash string
	Role         string
}

func (q *Queries) CreateUser(ctx context.Context, arg CreateUserParams) error {
	_, err := q.db.Exec(ctx, createUser, arg.Email, arg.PasswordHash, arg.Role)
	return err
}

const userCredential = `-- name: UserCredential :one
SELECT id::text AS id, email, password_hash, role FROM users WHERE email = $1 AND disabled_at IS NULL
`

type UserCredentialRow struct {
	ID           string
	Email        string
	PasswordHash string
	Role         string
}

func (q *Queries) UserCredential(ctx context.Context, email string) (UserCredentialRow, error) {
	row := q.db.QueryRow(ctx, userCredential, email)
	var i UserCredentialRow
	err := row.Scan(
		&i.ID,
		&i.Email,
		&i.PasswordHash,
		&i.Role,
	)
	return i, err
}
