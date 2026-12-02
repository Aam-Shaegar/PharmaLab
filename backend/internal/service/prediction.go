package service

import (
	"context"
	"crypto/sha256"
	"encoding/hex"
	"encoding/json"
	"errors"
	"github.com/Aam-Shaegar/PharmaLab/backend/internal/domain"
	"log/slog"
	"strings"
	"time"
)

type PredictionStore interface {
	Project(context.Context, string, string) (domain.Project, error)
	Resolve(context.Context, string, *domain.ModelRef) (domain.ModelRecord, error)
	Replayed(context.Context, string, string, string, string) (*domain.Prediction, error)
	SavePrediction(context.Context, string, string, string, string, string, string, domain.Result) (domain.Prediction, error)
	SyncModels(context.Context, []domain.Model) error
}
type Predictor interface {
	Predict(context.Context, domain.PredictInput) (domain.Result, error)
	Models(context.Context) ([]domain.Model, error)
}
type Predictions struct {
	Store PredictionStore
	ML    Predictor
}

func Hash(v any) string {
	b, e := json.Marshal(v)
	if e != nil {
		panic(e)
	}
	h := sha256.Sum256(b)
	return hex.EncodeToString(h[:])
}
func (p Predictions) Resolve(ctx context.Context, property string, ref *domain.ModelRef) (domain.ModelRecord, error) {
	v, e := p.Store.Resolve(ctx, property, ref)
	if !errors.Is(e, domain.ErrMissing) {
		return v, e
	}
	catalog, e := p.ML.Models(ctx)
	if e != nil {
		return v, e
	}
	if e = p.Store.SyncModels(ctx, catalog); e != nil {
		return v, e
	}
	return p.Store.Resolve(ctx, property, ref)
}
func (p Predictions) Run(ctx context.Context, owner, project, key string, in domain.PredictInput) (out domain.Prediction, err error) {
	started := time.Now()
	defer func() {
		event := "prediction_completed"
		if err != nil {
			event = "prediction_failed"
		}
		slog.Info(event, "request_id", domain.Trace(ctx), "model_id", out.Model.ID, "model_version", out.Model.Version, "duration_ms", time.Since(started).Milliseconds())
	}()
	in.Smiles = strings.TrimSpace(in.Smiles)
	if in.Smiles == "" {
		return out, domain.ErrStructure
	}
	if len(in.Smiles) > 65536 || in.Property == "" || len(key) > 200 {
		return out, domain.ErrBadRequest
	}
	pr, e := p.Store.Project(ctx, owner, project)
	if e != nil {
		return out, e
	}
	hash := Hash(in)
	prior, e := p.Store.Replayed(ctx, owner, project, key, hash)
	if e != nil {
		return out, e
	}
	if prior != nil {
		return *prior, nil
	}
	if pr.ArchivedAt != nil {
		return out, domain.ErrConflict
	}
	m, e := p.Resolve(ctx, in.Property, in.Model)
	if e != nil {
		return out, e
	}
	in.Model = &m.Ref
	r, e := p.ML.Predict(ctx, in)
	if e != nil {
		return out, e
	}
	return p.Store.SavePrediction(ctx, owner, project, m.ID, in.Smiles, key, hash, r)
}
