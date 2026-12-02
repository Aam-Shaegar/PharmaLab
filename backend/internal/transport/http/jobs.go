package transport

import (
	"encoding/csv"
	"fmt"
	"github.com/Aam-Shaegar/PharmaLab/backend/internal/domain"
	"github.com/Aam-Shaegar/PharmaLab/backend/internal/service"
	"log/slog"
	"mime"
	"net/http"
	"strconv"
	"time"
)

func (a *API) batch(w http.ResponseWriter, r *http.Request) error {
	media, _, e := mime.ParseMediaType(r.Header.Get("Content-Type"))
	if e != nil || media != "text/csv" {
		return domain.ErrBadRequest
	}
	if _, e = a.DB.Project(r.Context(), owner(r), object(r)); e != nil {
		return e
	}
	rows, e := service.ParseCSV(r.Body, a.C.MaxBytes, a.C.MaxRows)
	if e != nil {
		return e
	}
	var ref *domain.ModelRef
	q := r.URL.Query()
	if q.Has("model_id") || q.Has("version") {
		ref = &domain.ModelRef{ID: q.Get("model_id"), Version: q.Get("version")}
	}
	j, e := a.Jobs.Create(r.Context(), owner(r), object(r), r.Header.Get("Idempotency-Key"), ref, rows)
	if e != nil {
		return e
	}
	slog.Info("job_created", "job_id", j.ID, "request_id", domain.Trace(r.Context()))
	return respond(w, 202, j)
}
func (a *API) jobs(w http.ResponseWriter, r *http.Request) error {
	c, n, e := pagination(r)
	if e != nil {
		return e
	}
	if _, e = a.DB.Project(r.Context(), owner(r), object(r)); e != nil {
		return e
	}
	v, e := a.DB.JobPage(r.Context(), owner(r), object(r), c.Time, c.ID, n+1)
	if e != nil {
		return e
	}
	return respond(w, 200, page(v, n, func(j domain.Job) (time.Time, string) { return j.CreatedAt, j.ID }))
}
func (a *API) job(w http.ResponseWriter, r *http.Request) error {
	j, e := a.DB.Job(r.Context(), owner(r), object(r))
	if e != nil {
		return e
	}
	return respond(w, 200, j)
}
func (a *API) cancelJob(w http.ResponseWriter, r *http.Request) error {
	j, e := a.DB.CancelJob(r.Context(), owner(r), object(r))
	if e != nil {
		return e
	}
	slog.Info("job_cancelled", "job_id", j.ID, "request_id", domain.Trace(r.Context()))
	return respond(w, 200, j)
}
func (a *API) results(w http.ResponseWriter, r *http.Request) error {
	n, e := limit(r)
	if e != nil {
		return e
	}
	after := -1
	if raw := r.URL.Query().Get("cursor"); raw != "" {
		after, e = strconv.Atoi(raw)
		if e != nil || after < 0 || after > 10000 {
			return domain.ErrBadRequest
		}
	}
	v, e := a.DB.Results(r.Context(), owner(r), object(r), after, n+1)
	if e != nil {
		return e
	}
	out := domain.Page[domain.JobResult]{Items: v}
	if len(v) > n {
		next := strconv.Itoa(after + n)
		out.Next = &next
		out.Items = v[:n]
	}
	return respond(w, 200, out)
}
func format(v *float64) string {
	if v == nil {
		return ""
	}
	return strconv.FormatFloat(*v, 'g', -1, 64)
}
func (a *API) export(w http.ResponseWriter, r *http.Request) error {
	f := r.URL.Query().Get("format")
	if f != "csv" && f != "json" {
		return domain.ErrBadRequest
	}
	id := object(r)
	j, e := a.DB.Job(r.Context(), owner(r), id)
	if e != nil {
		return e
	}
	if j.Status == "QUEUED" || j.Status == "RUNNING" {
		return domain.ErrConflict
	}
	v, e := a.DB.Results(r.Context(), owner(r), id, -1, 10000)
	if e != nil {
		return e
	}
	w.Header().Set("Content-Disposition", fmt.Sprintf(`attachment; filename="pharmalab-%s.%s"`, j.ID, f))
	if f == "json" {
		return respond(w, 200, v)
	}
	w.Header().Set("Content-Type", "text/csv; charset=utf-8")
	enc := csv.NewWriter(w)
	if e = enc.Write([]string{"input_id", "input_smiles", "canonical_smiles", "status", "property_id", "predicted_logs", "lower_interval", "upper_interval", "max_similarity", "model_id", "model_version", "error_code"}); e != nil {
		return e
	}
	for _, r := range v {
		if e = enc.Write([]string{service.SafeText(r.InputID), service.SafeText(r.Input), service.SafeText(r.Canonical), r.Status, r.Property, format(r.Value), format(r.Lower), format(r.Upper), format(r.Similarity), r.ModelID, r.Version, r.Error}); e != nil {
			return e
		}
	}
	enc.Flush()
	return enc.Error()
}
