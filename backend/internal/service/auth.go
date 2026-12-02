package service

import (
	"context"
	"crypto/rand"
	"crypto/sha256"
	"crypto/subtle"
	"encoding/base64"
	"errors"
	"fmt"
	"github.com/Aam-Shaegar/PharmaLab/backend/internal/domain"
	"github.com/Aam-Shaegar/PharmaLab/backend/internal/repository"
	"github.com/Aam-Shaegar/PharmaLab/backend/internal/repository/db"
	"github.com/jackc/pgx/v5"
	"golang.org/x/crypto/argon2"
	"net/mail"
	"strings"
	"time"
	"unicode/utf8"
)

var raw = base64.RawStdEncoding

const prefix = "$argon2id$v=19$m=65536,t=3,p=1$"

func Email(s string) (string, error) {
	s = strings.ToLower(strings.TrimSpace(s))
	a, e := mail.ParseAddress(s)
	if e != nil || a.Address != s || len(s) > 254 {
		return "", domain.ErrBadRequest
	}
	return s, nil
}
func Password(s string) (string, error) {
	n := utf8.RuneCountInString(s)
	if n < 12 || n > 128 || !utf8.ValidString(s) {
		return "", domain.ErrBadRequest
	}
	salt := make([]byte, 16)
	if _, e := rand.Read(salt); e != nil {
		return "", e
	}
	h := argon2.IDKey([]byte(s), salt, 3, 65536, 1, 32)
	return prefix + raw.EncodeToString(salt) + "$" + raw.EncodeToString(h), nil
}
func verify(phc, s string) bool {
	parts := strings.Split(strings.TrimPrefix(phc, prefix), "$")
	if !strings.HasPrefix(phc, prefix) || len(parts) != 2 {
		return false
	}
	salt, e := raw.DecodeString(parts[0])
	want, e2 := raw.DecodeString(parts[1])
	if e != nil || e2 != nil || len(salt) != 16 || len(want) != 32 {
		return false
	}
	return subtle.ConstantTimeCompare(want, argon2.IDKey([]byte(s), salt, 3, 65536, 1, 32)) == 1
}
func randomToken() (string, error) {
	b := make([]byte, 32)
	_, e := rand.Read(b)
	return base64.RawURLEncoding.EncodeToString(b), e
}
func tokenHash(s string) []byte { h := sha256.Sum256([]byte(s)); return h[:] }

type Auth struct {
	DB        *repository.Store
	TTL, Idle time.Duration
	Dummy     string
}

func (a Auth) Login(ctx context.Context, email, password string) (domain.Session, string, error) {
	var sess domain.Session
	email, e := Email(email)
	if e != nil || utf8.RuneCountInString(password) > 128 {
		return sess, "", domain.ErrCredentials
	}
	row, e := a.DB.Queries.UserCredential(ctx, email)
	phc := row.PasswordHash
	if e != nil {
		if !errors.Is(e, pgx.ErrNoRows) {
			return sess, "", e
		}
		phc = a.Dummy
	}
	ok := verify(phc, password)
	if !ok || e != nil {
		return sess, "", domain.ErrCredentials
	}
	token, e := randomToken()
	if e != nil {
		return sess, "", e
	}
	csrf, e := randomToken()
	if e != nil {
		return sess, "", e
	}
	sess = domain.Session{User: domain.User{ID: row.ID, Email: row.Email, Role: row.Role}, CSRF: csrf}
	n, e := a.DB.Queries.CreateSession(ctx, db.CreateSessionParams{PasswordHash: phc, UserID: repository.UUID(row.ID), TokenHash: tokenHash(token), CsrfToken: csrf, Expiry: repository.Stamp(time.Now().Add(a.TTL))})
	if e == nil && n != 1 {
		e = domain.ErrCredentials
	}
	return sess, token, e
}
func (a Auth) Current(ctx context.Context, token string) (domain.Session, error) {
	if len(token) != 43 {
		return domain.Session{}, domain.ErrCredentials
	}
	r, e := a.DB.Queries.ResolveSession(ctx, db.ResolveSessionParams{TokenHash: tokenHash(token), IdleSeconds: a.Idle.Seconds()})
	if e != nil {
		if !errors.Is(e, pgx.ErrNoRows) {
			return domain.Session{}, e
		}
		return domain.Session{}, domain.ErrCredentials
	}
	return domain.Session{User: domain.User{ID: r.ID, Email: r.Email, Role: r.Role}, CSRF: r.CsrfToken}, nil
}
func (a Auth) Logout(ctx context.Context, token string) error {
	return a.DB.Queries.RevokeSession(ctx, tokenHash(token))
}
func Account(ctx context.Context, s *repository.Store, action, email, password, role string) error {
	email, e := Email(email)
	if e != nil {
		return e
	}
	if role != "admin" && role != "researcher" {
		return domain.ErrBadRequest
	}
	var phc string
	if action == "create" || action == "password" {
		phc, e = Password(password)
		if e != nil {
			return e
		}
	}
	tx, e := s.Pool.Begin(ctx)
	if e != nil {
		return e
	}
	defer tx.Rollback(ctx)
	var id string
	switch action {
	case "create":
		e = tx.QueryRow(ctx, "INSERT INTO users(email,password_hash,role) VALUES($1,$2,$3) RETURNING id", email, phc, role).Scan(&id)
	case "password":
		e = tx.QueryRow(ctx, "UPDATE users SET password_hash=$2 WHERE email=$1 RETURNING id", email, phc).Scan(&id)
	case "disable":
		e = tx.QueryRow(ctx, "UPDATE users SET disabled_at=now() WHERE email=$1 RETURNING id", email).Scan(&id)
	default:
		return fmt.Errorf("unknown account action")
	}
	if e != nil {
		return e
	}
	if _, e = tx.Exec(ctx, "DELETE FROM sessions WHERE user_id=$1", id); e != nil {
		return e
	}
	if _, e = tx.Exec(ctx, "INSERT INTO audit_events(action,resource_id) VALUES($1,$2)", "account_"+action, id); e != nil {
		return e
	}
	return tx.Commit(ctx)
}
