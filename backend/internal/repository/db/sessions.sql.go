package db

import (
	"context"

	"github.com/jackc/pgx/v5/pgtype"
)

const createSession = `-- name: CreateSession :execrows
INSERT INTO sessions(user_id,token_hash,csrf_token,expires_at)
SELECT id,$1::bytea,$2::text,$3::timestamptz FROM users WHERE id=$4::uuid AND disabled_at IS NULL AND password_hash=$5 FOR SHARE
`

type CreateSessionParams struct {
	TokenHash    []byte
	CsrfToken    string
	Expiry       pgtype.Timestamptz
	UserID       pgtype.UUID
	PasswordHash string
}

func (q *Queries) CreateSession(ctx context.Context, arg CreateSessionParams) (int64, error) {
	result, err := q.db.Exec(ctx, createSession,
		arg.TokenHash,
		arg.CsrfToken,
		arg.Expiry,
		arg.UserID,
		arg.PasswordHash,
	)
	if err != nil {
		return 0, err
	}
	return result.RowsAffected(), nil
}

const resolveSession = `-- name: ResolveSession :one
UPDATE sessions AS s SET last_seen_at=now() FROM users u WHERE s.user_id=u.id AND u.disabled_at IS NULL
AND s.token_hash=$1 AND s.expires_at>now() AND s.last_seen_at>now()-make_interval(secs=>$2::float8)
RETURNING u.id::text AS id,u.email,u.role,s.csrf_token
`

type ResolveSessionParams struct {
	TokenHash   []byte
	IdleSeconds float64
}

type ResolveSessionRow struct {
	ID        string
	Email     string
	Role      string
	CsrfToken string
}

func (q *Queries) ResolveSession(ctx context.Context, arg ResolveSessionParams) (ResolveSessionRow, error) {
	row := q.db.QueryRow(ctx, resolveSession, arg.TokenHash, arg.IdleSeconds)
	var i ResolveSessionRow
	err := row.Scan(
		&i.ID,
		&i.Email,
		&i.Role,
		&i.CsrfToken,
	)
	return i, err
}

const revokeSession = `-- name: RevokeSession :exec
DELETE FROM sessions WHERE token_hash=$1
`

func (q *Queries) RevokeSession(ctx context.Context, tokenHash []byte) error {
	_, err := q.db.Exec(ctx, revokeSession, tokenHash)
	return err
}
