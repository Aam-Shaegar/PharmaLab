package worker

import (
	"context"
	"errors"
	"github.com/Aam-Shaegar/PharmaLab/backend/internal/config"
	"github.com/Aam-Shaegar/PharmaLab/backend/internal/domain"
	"github.com/Aam-Shaegar/PharmaLab/backend/internal/repository"
	"github.com/google/uuid"
	"log/slog"
	"math/rand/v2"
	"sync"
	"sync/atomic"
	"time"
)

type Engine interface {
	Batch(context.Context, domain.Lease, []domain.JobItem) ([]domain.Outcome, error)
	Explain(context.Context, string, domain.ModelRef) (domain.Explanation, error)
}
type Pool struct {
	Store               *repository.Store
	Engine              Engine
	Config              config.Config
	Retries, Recoveries atomic.Uint64
}

func (p *Pool) Run(ctx context.Context) {
	var group sync.WaitGroup
	for range p.Config.Workers {
		group.Add(1)
		go func() { defer group.Done(); p.loop(ctx) }()
	}
	group.Wait()
}
func (p *Pool) loop(ctx context.Context) {
	ticker := time.NewTicker(p.Config.Poll)
	defer ticker.Stop()
	for ctx.Err() == nil {
		id, e := p.Store.Recover(ctx, p.Config.Attempts)
		if e == nil && id != "" {
			p.Recoveries.Add(1)
			slog.Info("job_recovered", "job_id", id)
		}
		lease, e := p.Store.Claim(ctx, p.Config.Lease)
		if e == nil && lease != nil {
			p.process(ctx, *lease)
			continue
		}
		if e != nil && ctx.Err() == nil {
			slog.Error("queue_poll_failed")
		}
		select {
		case <-ctx.Done():
			return
		case <-ticker.C:
		}
	}
}
func (p *Pool) process(parent context.Context, l domain.Lease) {
	ctx, cancel := context.WithCancel(context.WithValue(parent, domain.RequestID{}, uuid.NewString()))
	defer cancel()
	slog.Info("job_claimed", "job_id", l.ID, "lease_epoch", l.Epoch, "request_id", domain.Trace(ctx))
	go func() {
		t := time.NewTicker(p.Config.Heartbeat)
		defer t.Stop()
		for {
			select {
			case <-ctx.Done():
				return
			case <-t.C:
				if e := p.Store.Heartbeat(ctx, l, p.Config.Lease); e != nil {
					cancel()
					return
				}
			}
		}
	}()
	for ctx.Err() == nil {
		items, e := p.Store.Pending(ctx, l, p.Config.BatchSize)
		var out []domain.Outcome
		var ex *domain.Explanation
		if e == nil && len(items) > 0 {
			if l.Kind == "EXPLANATION" {
				v, err := p.Engine.Explain(ctx, items[0].Smiles, l.Ref)
				e = err
				if e == nil {
					ex = &v
					out = []domain.Outcome{{ItemID: items[0].ID}}
				} else if errors.Is(e, domain.ErrUnsupported) {
					e = nil
					out = []domain.Outcome{{ItemID: items[0].ID, Error: "UNSUPPORTED"}}
				}
			} else {
				out, e = p.Engine.Batch(ctx, l, items)
			}
		}
		if ctx.Err() != nil {
			return
		}
		done := false
		if e == nil {
			done, e = p.Store.FinishItems(ctx, l, items, out, ex)
		}
		if e != nil {
			if !errors.Is(e, repository.ErrLeaseLost) {
				backoff := time.Second*time.Duration(1<<min(l.Attempts, 2)) + time.Duration(rand.IntN(251))*time.Millisecond
				if p.Store.Retry(ctx, l, p.Config.Attempts, backoff) == nil {
					p.Retries.Add(1)
					slog.Warn("job_retry", "job_id", l.ID)
				}
			}
			return
		}
		if done {
			slog.Info("job_completed", "job_id", l.ID)
			return
		}
		l.Attempts = 0
	}
}
