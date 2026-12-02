-- name: CreateSession :execrows
INSERT INTO sessions(user_id,token_hash,csrf_token,expires_at)
SELECT id,sqlc.arg(token_hash)::bytea,sqlc.arg(csrf_token)::text,sqlc.arg(expiry)::timestamptz FROM users WHERE id=sqlc.arg(user_id)::uuid AND disabled_at IS NULL AND password_hash=sqlc.arg(password_hash) FOR SHARE;
-- name: RevokeSession :exec
DELETE FROM sessions WHERE token_hash=$1;
-- name: ResolveSession :one
UPDATE sessions AS s SET last_seen_at=now() FROM users u WHERE s.user_id=u.id AND u.disabled_at IS NULL
AND s.token_hash=$1 AND s.expires_at>now() AND s.last_seen_at>now()-make_interval(secs=>sqlc.arg(idle_seconds)::float8)
RETURNING u.id::text AS id,u.email,u.role,s.csrf_token;
