package repository

import (
	"context"
	"encoding/json"
	"errors"
	"github.com/Aam-Shaegar/PharmaLab/backend/internal/domain"
	"github.com/Aam-Shaegar/PharmaLab/backend/internal/repository/db"
	"github.com/google/uuid"
	"github.com/jackc/pgx/v5"
	"github.com/jackc/pgx/v5/pgconn"
	"github.com/jackc/pgx/v5/pgtype"
	"github.com/jackc/pgx/v5/pgxpool"
	"time"
)

type Store struct {
	Pool    *pgxpool.Pool
	Queries *db.Queries
}

func Open(ctx context.Context, url string) (*Store, error) {
	cfg, e := pgxpool.ParseConfig(url)
	if e != nil {
		return nil, errors.New("invalid database configuration")
	}
	cfg.MaxConns = 10
	p, e := pgxpool.NewWithConfig(ctx, cfg)
	if e != nil {
		return nil, e
	}
	if e = p.Ping(ctx); e != nil {
		p.Close()
		return nil, errors.New("database unreachable")
	}
	return &Store{p, db.New(p)}, nil
}
func UUID(s string) pgtype.UUID            { u, e := uuid.Parse(s); return pgtype.UUID{Bytes: u, Valid: e == nil} }
func Stamp(t time.Time) pgtype.Timestamptz { return pgtype.Timestamptz{Time: t, Valid: true} }
func optional(t pgtype.Timestamptz) *time.Time {
	if t.Valid {
		return &t.Time
	}
	return nil
}
func translate(e error) error {
	var p *pgconn.PgError
	if errors.Is(e, pgx.ErrNoRows) {
		return domain.ErrMissing
	}
	if errors.As(e, &p) {
		switch p.Code {
		case "23505":
			return domain.ErrConflict
		case "23514", "22P02":
			return domain.ErrBadRequest
		}
	}
	return e
}
func (s *Store) Transaction(ctx context.Context, fn func(pgx.Tx) error) error {
	return translate(pgx.BeginFunc(ctx, s.Pool, fn))
}
func (s *Store) Project(ctx context.Context, owner, id string) (domain.Project, error) {
	p, e := s.Queries.GetProject(ctx, db.GetProjectParams{OwnerID: UUID(owner), ID: UUID(id)})
	return domain.Project{ID: p.ID, Name: p.Name, Description: p.Description, CreatedAt: p.CreatedAt.Time, ArchivedAt: optional(p.ArchivedAt)}, translate(e)
}
func (s *Store) CreateProject(ctx context.Context, owner, name, description string) (domain.Project, error) {
	p, e := s.Queries.CreateProject(ctx, db.CreateProjectParams{OwnerID: UUID(owner), Name: name, Description: description})
	return domain.Project{ID: p.ID, Name: p.Name, Description: p.Description, CreatedAt: p.CreatedAt.Time, ArchivedAt: optional(p.ArchivedAt)}, translate(e)
}
func (s *Store) SyncModels(ctx context.Context, models []domain.Model) error {
	return s.Transaction(ctx, func(tx pgx.Tx) error {
		if _, e := tx.Exec(ctx, "SELECT pg_advisory_xact_lock(14001)"); e != nil {
			return e
		}
		for _, m := range models {
			if m.State != "ACTIVE" && m.State != "AVAILABLE" {
				continue
			}
			raw, e := json.Marshal(m)
			if e != nil {
				return e
			}
			metrics, e := json.Marshal(m.Evaluation)
			if e != nil {
				return e
			}
			tag, e := tx.Exec(ctx, `INSERT INTO model_versions(property_id,model_key,version,manifest_hash,status,metrics,details)
 VALUES ($1,$2,$3,$4,CASE WHEN $5::text='ACTIVE' AND NOT EXISTS(SELECT 1 FROM model_versions WHERE property_id=$1 AND status='ACTIVE') THEN 'ACTIVE' ELSE 'AVAILABLE' END,$6,$7)
 ON CONFLICT(model_key,version) DO UPDATE SET metrics=EXCLUDED.metrics,details=EXCLUDED.details WHERE model_versions.manifest_hash=EXCLUDED.manifest_hash AND model_versions.property_id=EXCLUDED.property_id`, m.Property, m.Ref.ID, m.Ref.Version, m.Hash, m.State, metrics, raw)
			if e != nil {
				return e
			}
			if tag.RowsAffected() != 1 {
				return domain.ErrConflict
			}
		}
		return nil
	})
}
func (s *Store) Resolve(ctx context.Context, property string, ref *domain.ModelRef) (domain.ModelRecord, error) {
	p := db.LookupModelParams{PropertyID: property}
	if ref != nil {
		if ref.ID == "" || ref.Version == "" {
			return domain.ModelRecord{}, domain.ErrBadRequest
		}
		p.ModelID = ref.ID
		p.ModelVersion = ref.Version
	}
	r, e := s.Queries.LookupModel(ctx, p)
	if e != nil {
		return domain.ModelRecord{}, translate(e)
	}
	var out domain.ModelRecord
	e = json.Unmarshal(r.Details, &out.Model)
	out.ID = r.ID
	out.State = r.Status
	return out, e
}
