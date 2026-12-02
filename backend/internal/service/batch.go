package service

import (
	"bytes"
	"context"
	"encoding/csv"
	"errors"
	"github.com/Aam-Shaegar/PharmaLab/backend/internal/domain"
	"github.com/Aam-Shaegar/PharmaLab/backend/internal/repository"
	"io"
	"strings"
	"unicode/utf8"
)

func ParseCSV(input io.Reader, maxBytes, maxRows int) ([]domain.ItemInput, error) {
	data, e := io.ReadAll(io.LimitReader(input, int64(maxBytes)+1))
	if e != nil {
		return nil, e
	}
	if len(data) > maxBytes {
		return nil, domain.ErrTooLarge
	}
	if !utf8.Valid(data) || bytes.IndexByte(data, 0) >= 0 {
		return nil, domain.ErrBadRequest
	}
	reader := csv.NewReader(bytes.NewReader(bytes.TrimPrefix(data, []byte{0xef, 0xbb, 0xbf})))
	header, e := reader.Read()
	if e != nil {
		return nil, domain.ErrBadRequest
	}
	if len(header) < 1 || len(header) > 2 {
		return nil, domain.ErrBadRequest
	}
	id, smiles := -1, -1
	for n, k := range header {
		switch k {
		case "id":
			if id != -1 {
				return nil, domain.ErrBadRequest
			}
			id = n
		case "smiles":
			if smiles != -1 {
				return nil, domain.ErrBadRequest
			}
			smiles = n
		default:
			return nil, domain.ErrBadRequest
		}
	}
	if smiles < 0 {
		return nil, domain.ErrBadRequest
	}
	rows := []domain.ItemInput{}
	for {
		r, e := reader.Read()
		if errors.Is(e, io.EOF) {
			break
		}
		if e != nil {
			return nil, domain.ErrBadRequest
		}
		if len(rows) >= maxRows {
			return nil, domain.ErrTooLarge
		}
		v := domain.ItemInput{Smiles: strings.TrimSpace(r[smiles])}
		if id >= 0 {
			v.ID = r[id]
		}
		rows = append(rows, v)
	}
	if len(rows) == 0 {
		return nil, domain.ErrBadRequest
	}
	return rows, nil
}
func SafeText(s string) string {
	t := strings.TrimLeft(s, " \t\r\n\ufeff")
	if strings.HasPrefix(s, "\t") || strings.HasPrefix(s, "\r") || strings.HasPrefix(s, "\n") || strings.HasPrefix(t, "=") || strings.HasPrefix(t, "+") || strings.HasPrefix(t, "-") || strings.HasPrefix(t, "@") {
		return "'" + s
	}
	return s
}

type Jobs struct {
	DB          *repository.Store
	Predictions Predictions
}

func (j Jobs) Create(ctx context.Context, owner, project, key string, ref *domain.ModelRef, items []domain.ItemInput) (domain.Job, error) {
	if key == "" || len(key) > 200 {
		return domain.Job{}, domain.ErrBadRequest
	}
	p, e := j.DB.Project(ctx, owner, project)
	if e != nil {
		return domain.Job{}, e
	}
	hash := Hash(struct {
		Model *domain.ModelRef
		Rows  []domain.ItemInput
	}{ref, items})
	prior, e := j.DB.ExistingJob(ctx, owner, project, "BATCH_PREDICTION", key, hash)
	if e != nil {
		return domain.Job{}, e
	}
	if prior != nil {
		return *prior, nil
	}
	if p.ArchivedAt != nil {
		return domain.Job{}, domain.ErrConflict
	}
	m, e := j.Predictions.Resolve(ctx, "aqueous_solubility", ref)
	if e != nil {
		return domain.Job{}, e
	}
	return j.DB.CreateJob(ctx, owner, project, m.ID, "BATCH_PREDICTION", key, hash, nil, items)
}
func (j Jobs) Explain(ctx context.Context, owner, id string) (domain.Job, error) {
	p, e := j.DB.Prediction(ctx, owner, id)
	if e != nil {
		return domain.Job{}, e
	}
	m, e := j.Predictions.Resolve(ctx, p.Property, &p.Model)
	if e != nil {
		return domain.Job{}, e
	}
	if !m.Capabilities["explainability"] {
		return domain.Job{}, domain.ErrUnsupported
	}
	return j.DB.CreateJob(ctx, owner, p.ProjectID, m.ID, "EXPLANATION", id, Hash(id), &id, []domain.ItemInput{{ID: id, Smiles: p.Input}})
}
