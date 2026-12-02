package repository

import (
	"context"
	"errors"
	"github.com/Aam-Shaegar/PharmaLab/backend/internal/domain"
	"github.com/jackc/pgx/v5"
	"time"
)

const jobSelect = `SELECT j.id,j.project_id,j.kind,j.status,j.total,j.created_at,v.model_key,v.version,
 counts.succeeded,counts.failed,counts.cancelled FROM jobs j JOIN projects p ON p.id=j.project_id JOIN model_versions v ON v.id=j.model_version_id
 CROSS JOIN LATERAL(SELECT count(*) FILTER(WHERE i.status='SUCCEEDED') AS succeeded,count(*) FILTER(WHERE i.status='FAILED') AS failed,count(*) FILTER(WHERE i.status='CANCELLED') AS cancelled FROM job_items i WHERE i.job_id=j.id) counts`

func readJob(row scanner) (domain.Job, error) {
	var j domain.Job
	e := row.Scan(&j.ID, &j.ProjectID, &j.Kind, &j.Status, &j.Total, &j.CreatedAt, &j.Model.ID, &j.Model.Version, &j.Succeeded, &j.Failed, &j.Cancelled)
	if j.Total > 0 {
		j.Progress = 100 * float64(j.Succeeded+j.Failed+j.Cancelled) / float64(j.Total)
	}
	return j, translate(e)
}
func (s *Store) Job(ctx context.Context, owner, id string) (domain.Job, error) {
	return readJob(s.Pool.QueryRow(ctx, jobSelect+" WHERE j.id=$1 AND p.owner_id=$2", id, owner))
}
func (s *Store) ExistingJob(ctx context.Context, owner, project, kind, key, hash string) (*domain.Job, error) {
	var id, stored string
	e := s.Pool.QueryRow(ctx, "SELECT j.id,j.request_hash FROM jobs j JOIN projects p ON p.id=j.project_id WHERE p.owner_id=$1 AND j.project_id=$2 AND j.kind=$3 AND j.idempotency_key=$4", owner, project, kind, key).Scan(&id, &stored)
	if errors.Is(e, pgx.ErrNoRows) {
		return nil, nil
	}
	if e != nil {
		return nil, e
	}
	if stored != hash {
		return nil, domain.ErrConflict
	}
	j, e := s.Job(ctx, owner, id)
	return &j, e
}
func (s *Store) CreateJob(ctx context.Context, owner, project, model, kind, key, hash string, prediction *string, items []domain.ItemInput) (domain.Job, error) {
	var id string
	e := s.Transaction(ctx, func(tx pgx.Tx) error {
		if _, e := tx.Exec(ctx, "SELECT pg_advisory_xact_lock_shared(14001)"); e != nil {
			return e
		}
		var locked string
		var archived bool
		if e := tx.QueryRow(ctx, "SELECT u.id,p.archived_at IS NOT NULL FROM users u JOIN projects p ON p.owner_id=u.id WHERE u.id=$1 AND p.id=$2 FOR UPDATE OF u FOR SHARE OF p", owner, project).Scan(&locked, &archived); e != nil {
			return e
		}
		var old string
		e := tx.QueryRow(ctx, "SELECT id,request_hash FROM jobs WHERE project_id=$1 AND kind=$2 AND idempotency_key=$3", project, kind, key).Scan(&id, &old)
		if e == nil {
			if old != hash {
				return domain.ErrConflict
			}
			return nil
		}
		if !errors.Is(e, pgx.ErrNoRows) {
			return e
		}
		if archived {
			return domain.ErrConflict
		}
		var available bool
		if e := tx.QueryRow(ctx, "SELECT EXISTS (SELECT 1 FROM model_versions WHERE id=$1 AND status IN ('AVAILABLE','ACTIVE'))", model).Scan(&available); e != nil {
			return e
		}
		if !available {
			return domain.ErrMissing
		}
		var active int
		if e = tx.QueryRow(ctx, "SELECT count(*) FROM jobs j JOIN projects p ON p.id=j.project_id WHERE p.owner_id=$1 AND j.status IN ('QUEUED','RUNNING')", owner).Scan(&active); e != nil {
			return e
		}
		if active >= 3 {
			return domain.ErrQuota
		}
		e = tx.QueryRow(ctx, "INSERT INTO jobs(project_id,model_version_id,kind,idempotency_key,request_hash,total,source_prediction_id) VALUES($1,$2,$3,$4,$5,$6,$7) RETURNING id", project, model, kind, key, hash, len(items), prediction).Scan(&id)
		if e != nil {
			return e
		}
		_, e = tx.CopyFrom(ctx, pgx.Identifier{"job_items"}, []string{"job_id", "project_id", "ordinal", "input_id", "input_smiles"}, pgx.CopyFromSlice(len(items), func(i int) ([]any, error) {
			return []any{UUID(id), UUID(project), i, items[i].ID, items[i].Smiles}, nil
		}))
		return e
	})
	if e != nil {
		return domain.Job{}, e
	}
	return s.Job(ctx, owner, id)
}
func (s *Store) CancelJob(ctx context.Context, owner, id string) (domain.Job, error) {
	e := s.Transaction(ctx, func(tx pgx.Tx) error {
		var status string
		e := tx.QueryRow(ctx, "SELECT j.status FROM jobs j JOIN projects p ON p.id=j.project_id WHERE j.id=$1 AND p.owner_id=$2 FOR UPDATE OF j", id, owner).Scan(&status)
		if e != nil {
			return e
		}
		if status == "CANCELLED" {
			return nil
		}
		if status != "RUNNING" && status != "QUEUED" {
			return domain.ErrConflict
		}
		if _, e = tx.Exec(ctx, "UPDATE jobs SET status='CANCELLED',lease_epoch=lease_epoch+1,lease_until=NULL WHERE id=$1", id); e != nil {
			return e
		}
		_, e = tx.Exec(ctx, "UPDATE job_items SET status='CANCELLED',error_code='CANCELLED' WHERE job_id=$1 AND status='PENDING'", id)
		return e
	})
	if e != nil {
		return domain.Job{}, e
	}
	return s.Job(ctx, owner, id)
}

const resultsSelect = `SELECT i.ordinal,i.input_id,i.input_smiles,COALESCE(m.canonical_smiles,''),i.status,v.property_id,r.value,(r.uncertainty->>'lower')::float8,(r.uncertainty->>'upper')::float8,(r.applicability->>'max_similarity')::float8,v.model_key,v.version,COALESCE(i.error_code,'') FROM job_items i JOIN jobs j ON i.job_id=j.id JOIN projects p ON j.project_id=p.id JOIN model_versions v ON v.id=j.model_version_id LEFT JOIN predictions r ON r.id=i.prediction_id LEFT JOIN molecules m ON m.id=r.molecule_id WHERE i.job_id=$1 AND p.owner_id=$2 AND i.ordinal>$3 ORDER BY i.ordinal LIMIT $4`

func (s *Store) Results(ctx context.Context, owner, id string, after, limit int) ([]domain.JobResult, error) {
	if _, e := s.Job(ctx, owner, id); e != nil {
		return nil, e
	}
	rows, e := s.Pool.Query(ctx, resultsSelect, id, owner, after, limit)
	if e != nil {
		return nil, e
	}
	defer rows.Close()
	out := make([]domain.JobResult, 0)
	for rows.Next() {
		var v domain.JobResult
		var ord int
		if e = rows.Scan(&ord, &v.InputID, &v.Input, &v.Canonical, &v.Status, &v.Property, &v.Value, &v.Lower, &v.Upper, &v.Similarity, &v.ModelID, &v.Version, &v.Error); e != nil {
			return nil, e
		}
		out = append(out, v)
	}
	return out, rows.Err()
}
func (s *Store) JobCounts(ctx context.Context) (queued, running, completed, failed int, e error) {
	e = s.Pool.QueryRow(ctx, "SELECT count(*) FILTER(WHERE status='QUEUED'),count(*) FILTER(WHERE status='RUNNING'),count(*) FILTER(WHERE status='COMPLETED'),count(*) FILTER(WHERE status='FAILED') FROM jobs").Scan(&queued, &running, &completed, &failed)
	return
}
func (s *Store) JobPage(ctx context.Context, owner, project string, t time.Time, id string, limit int) ([]domain.Job, error) {
	rows, e := s.Pool.Query(ctx, jobSelect+" WHERE p.owner_id=$1 AND j.project_id=$2 AND (j.created_at,j.id)<($3,$4) ORDER BY j.created_at DESC,j.id DESC LIMIT $5", owner, project, t, id, limit)
	if e != nil {
		return nil, e
	}
	defer rows.Close()
	out := []domain.Job{}
	for rows.Next() {
		v, e := readJob(rows)
		if e != nil {
			return nil, e
		}
		out = append(out, v)
	}
	return out, rows.Err()
}
