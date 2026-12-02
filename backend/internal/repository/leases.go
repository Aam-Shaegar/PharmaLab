package repository

import (
	"context"
	"errors"
	"github.com/Aam-Shaegar/PharmaLab/backend/internal/domain"
	"github.com/Aam-Shaegar/PharmaLab/backend/internal/repository/db"
	"github.com/google/uuid"
	"github.com/jackc/pgx/v5"
	"time"
)

var ErrLeaseLost = errors.New("lease no longer owned")

func (s *Store) Claim(ctx context.Context, ttl time.Duration) (*domain.Lease, error) {
	if !s.catalogReady.Load() {
		return nil, nil
	}
	v, e := s.Queries.ClaimJob(ctx, ttl.Seconds())
	if errors.Is(e, pgx.ErrNoRows) {
		return nil, nil
	}
	if e != nil {
		return nil, e
	}
	l := &domain.Lease{ID: v.ID, ProjectID: v.ProjectID, ModelID: v.ModelID, Ref: domain.ModelRef{ID: v.ModelKey, Version: v.Version}, Epoch: v.LeaseEpoch, Kind: v.Kind, Property: v.PropertyID, Attempts: int(v.Attempts)}
	if v.SourcePredictionID.Valid {
		id := uuid.UUID(v.SourcePredictionID.Bytes).String()
		l.SourcePrediction = &id
	}
	return l, nil
}
func (s *Store) Heartbeat(ctx context.Context, l domain.Lease, ttl time.Duration) error {
	n, e := s.Queries.Heartbeat(ctx, db.HeartbeatParams{Seconds: ttl.Seconds(), JobID: UUID(l.ID), Epoch: l.Epoch})
	if e == nil && n != 1 {
		return ErrLeaseLost
	}
	return e
}
func lockLease(ctx context.Context, tx pgx.Tx, l domain.Lease) error {
	var id string
	e := tx.QueryRow(ctx, "SELECT id FROM jobs WHERE id=$1 AND status='RUNNING' AND lease_epoch=$2 AND lease_until>clock_timestamp() FOR UPDATE", l.ID, l.Epoch).Scan(&id)
	if errors.Is(e, pgx.ErrNoRows) {
		return ErrLeaseLost
	}
	return e
}
func (s *Store) Pending(ctx context.Context, l domain.Lease, limit int) ([]domain.JobItem, error) {
	rows, e := s.Pool.Query(ctx, "SELECT i.id,i.ordinal,i.input_id,i.input_smiles FROM job_items i JOIN jobs j ON j.id=i.job_id WHERE j.id=$1 AND j.lease_epoch=$2 AND j.lease_until>clock_timestamp() AND j.status='RUNNING' AND i.status='PENDING' ORDER BY i.ordinal LIMIT $3", l.ID, l.Epoch, limit)
	if e != nil {
		return nil, e
	}
	defer rows.Close()
	out := []domain.JobItem{}
	for rows.Next() {
		var i domain.JobItem
		if e = rows.Scan(&i.ID, &i.Ordinal, &i.InputID, &i.Smiles); e != nil {
			return nil, e
		}
		out = append(out, i)
	}
	return out, rows.Err()
}
func (s *Store) FinishItems(ctx context.Context, l domain.Lease, items []domain.JobItem, outcomes []domain.Outcome, ex *domain.Explanation) (bool, error) {
	done := false
	e := s.Transaction(ctx, func(tx pgx.Tx) error {
		if e := lockLease(ctx, tx, l); e != nil {
			return e
		}
		inputs := make(map[string]string, len(items))
		for _, i := range items {
			inputs[i.ID] = i.Smiles
		}
		if len(items) != len(outcomes) {
			return domain.ErrUnavailable
		}
		for _, r := range outcomes {
			smiles, ok := inputs[r.ItemID]
			if !ok {
				return domain.ErrUnavailable
			}
			delete(inputs, r.ItemID)
			var pred *string
			status := "SUCCEEDED"
			if r.Error != "" {
				status = "FAILED"
			} else if ex != nil {
				if _, e := tx.Exec(ctx, "INSERT INTO explanations(prediction_id,job_id,method,result) VALUES($1,$2,$3,$4)", l.SourcePrediction, l.ID, ex.Method, ex); e != nil {
					return e
				}
			} else if r.Result != nil {
				id, e := insertPrediction(ctx, tx, l.ProjectID, l.ModelID, smiles, "", "", *r.Result)
				if e != nil {
					return e
				}
				pred = &id
				if _, e = tx.Exec(ctx, "UPDATE predictions SET job_item_id=$1 WHERE id=$2", r.ItemID, id); e != nil {
					return e
				}
			} else {
				return domain.ErrUnavailable
			}
			tag, e := tx.Exec(ctx, "UPDATE job_items SET status=$1,prediction_id=$2,error_code=NULLIF($3,'') WHERE id=$4 AND job_id=$5 AND status='PENDING'", status, pred, r.Error, r.ItemID, l.ID)
			if e != nil {
				return e
			}
			if tag.RowsAffected() != 1 {
				return ErrLeaseLost
			}
		}
		if e := tx.QueryRow(ctx, "SELECT NOT EXISTS(SELECT 1 FROM job_items WHERE job_id=$1 AND status='PENDING')", l.ID).Scan(&done); e != nil {
			return e
		}
		if done {
			_, e := tx.Exec(ctx, "UPDATE jobs SET status='COMPLETED',attempts=0,lease_until=NULL WHERE id=$1", l.ID)
			return e
		}
		_, e := tx.Exec(ctx, "UPDATE jobs SET attempts=0 WHERE id=$1", l.ID)
		return e
	})
	return done, e
}
func retry(ctx context.Context, tx pgx.Tx, id string, attempts, max int, delay time.Duration) error {
	if attempts+1 >= max {
		if _, e := tx.Exec(ctx, "UPDATE job_items SET status='FAILED',error_code='INFERENCE_UNAVAILABLE' WHERE job_id=$1 AND status='PENDING'", id); e != nil {
			return e
		}
		_, e := tx.Exec(ctx, "UPDATE jobs SET status='FAILED',attempts=attempts+1,lease_until=NULL,lease_epoch=lease_epoch+1 WHERE id=$1", id)
		return e
	}
	_, e := tx.Exec(ctx, "UPDATE jobs SET status='QUEUED',attempts=attempts+1,lease_until=NULL,lease_epoch=lease_epoch+1,available_at=clock_timestamp()+make_interval(secs=>$2::float8) WHERE id=$1", id, delay.Seconds())
	return e
}
func (s *Store) Retry(ctx context.Context, l domain.Lease, max int, delay time.Duration) error {
	return s.Transaction(ctx, func(tx pgx.Tx) error {
		if e := lockLease(ctx, tx, l); e != nil {
			return e
		}
		var n int
		if e := tx.QueryRow(ctx, "SELECT attempts FROM jobs WHERE id=$1", l.ID).Scan(&n); e != nil {
			return e
		}
		return retry(ctx, tx, l.ID, n, max, delay)
	})
}
func (s *Store) Recover(ctx context.Context, max int) (string, error) {
	var id string
	e := s.Transaction(ctx, func(tx pgx.Tx) error {
		var n int
		e := tx.QueryRow(ctx, "SELECT id,attempts FROM jobs WHERE status='RUNNING' AND lease_until<=clock_timestamp() ORDER BY lease_until FOR UPDATE SKIP LOCKED LIMIT 1").Scan(&id, &n)
		if errors.Is(e, pgx.ErrNoRows) {
			return nil
		}
		if e != nil {
			return e
		}
		return retry(ctx, tx, id, n, max, 0)
	})
	return id, e
}
