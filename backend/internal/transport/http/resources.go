package transport

import (
	"encoding/json"
	"fmt"
	"github.com/Aam-Shaegar/PharmaLab/backend/internal/domain"
	"github.com/Aam-Shaegar/PharmaLab/backend/internal/repository"
	"github.com/go-chi/chi/v5"
	"github.com/google/uuid"
	"log/slog"
	"net/http"
	"os"
	"path/filepath"
	"strconv"
	"strings"
	"time"
)

func (a *API) resources(r chi.Router) {
	r.Get("/overview", wrap(a.overview))
	r.Get("/projects", wrap(a.projects))
	r.Patch("/projects/{id}", wrap(a.edit))
	r.Post("/projects/{id}/archive", wrap(a.archive))
	r.Post("/molecules/inspect", wrap(a.inspect))
	r.Post("/molecules/similar", wrap(a.similar))
	r.Post("/projects/{id}/molecules", wrap(a.saveMolecule))
	r.Get("/projects/{id}/molecules", wrap(a.molecules))
	r.Get("/molecules/{id}", wrap(a.molecule))
	r.Get("/molecules/{id}/structure.png", wrap(a.structure))
	r.Get("/projects/{id}/predictions", wrap(a.history))
	r.Get("/predictions/{id}/explanations", wrap(a.explanations))
	r.Post("/predictions/{id}/explanations", wrap(a.explain))
	r.Get("/properties", wrap(a.properties))
	r.Get("/models", wrap(a.models))
	r.Get("/models/{id}/versions", wrap(a.models))
	r.Get("/models/{id}/versions/{version}", wrap(a.version))
	r.Post("/admin/models/{id}/versions/{version}/activate", wrap(a.activate))
	r.Get("/research/benchmarks", wrap(a.research))
	r.Get("/research/datasets", wrap(a.research))
	r.Post("/projects/{id}/batch-jobs", wrap(a.batch))
	r.Get("/projects/{id}/jobs", wrap(a.jobs))
	r.Get("/jobs/{id}", wrap(a.job))
	r.Post("/jobs/{id}/cancel", wrap(a.cancelJob))
	r.Get("/jobs/{id}/results", wrap(a.results))
	r.Get("/jobs/{id}/export", wrap(a.export))
}
func limit(r *http.Request) (int, error) {
	raw := r.URL.Query().Get("limit")
	if raw == "" {
		return 50, nil
	}
	n, e := strconv.Atoi(raw)
	if e != nil || n < 1 || n > 200 {
		return 0, domain.ErrBadRequest
	}
	return n, nil
}
func pagination(r *http.Request) (repository.Cursor, int, error) {
	n, e := limit(r)
	if e != nil {
		return repository.Cursor{}, 0, e
	}
	c, e := repository.DecodeCursor(r.URL.Query().Get("cursor"))
	return c, n, e
}
func page[T any](items []T, n int, cursor func(T) (time.Time, string)) domain.Page[T] {
	if items == nil {
		items = []T{}
	}
	out := domain.Page[T]{Items: items}
	if len(items) > n {
		t, id := cursor(items[n-1])
		v := (repository.Cursor{Time: t, ID: id}).Encode()
		out.Next = &v
		out.Items = items[:n]
	}
	return out
}
func (a *API) projects(w http.ResponseWriter, r *http.Request) error {
	c, n, e := pagination(r)
	if e != nil {
		return e
	}
	items, e := a.DB.Projects(r.Context(), owner(r), c, n+1)
	if e != nil {
		return e
	}
	return respond(w, 200, page(items, n, func(v domain.Project) (time.Time, string) { return v.CreatedAt, v.ID }))
}
func (a *API) edit(w http.ResponseWriter, r *http.Request) error {
	var in struct {
		Name        *string `json:"name"`
		Description *string `json:"description"`
	}
	if e := decode(w, r, &in); e != nil {
		return e
	}
	if in.Name == nil && in.Description == nil {
		return domain.ErrBadRequest
	}
	p, e := a.DB.ChangeProject(r.Context(), owner(r), object(r), in.Name, in.Description, false)
	if e != nil {
		return e
	}
	return respond(w, 200, p)
}
func (a *API) archive(w http.ResponseWriter, r *http.Request) error {
	p, e := a.DB.ChangeProject(r.Context(), owner(r), object(r), nil, nil, true)
	if e != nil {
		return e
	}
	return respond(w, 200, p)
}
func (a *API) history(w http.ResponseWriter, r *http.Request) error {
	c, n, e := pagination(r)
	if e != nil {
		return e
	}
	if _, e = a.DB.Project(r.Context(), owner(r), object(r)); e != nil {
		return e
	}
	mol := r.URL.Query().Get("molecule_id")
	if mol != "" && uuid.Validate(mol) != nil {
		return domain.ErrBadRequest
	}
	q := r.URL.Query()
	f := repository.HistoryFilter{Molecule: mol, Property: q.Get("property_id"), Model: q.Get("model_id"), Version: q.Get("version")}
	for key, target := range map[string]**time.Time{"from": &f.From, "to": &f.To} {
		if raw := q.Get(key); raw != "" {
			v, e := time.Parse(time.RFC3339, raw)
			if e != nil {
				return domain.ErrBadRequest
			}
			*target = &v
		}
	}
	if f.From != nil && f.To != nil && !f.From.Before(*f.To) {
		return domain.ErrBadRequest
	}
	items, e := a.DB.History(r.Context(), owner(r), object(r), f, c, n+1)
	if e != nil {
		return e
	}
	return respond(w, 200, page(items, n, func(v domain.Prediction) (time.Time, string) { return v.CreatedAt, v.ID }))
}
func (a *API) overview(w http.ResponseWriter, r *http.Request) error {
	var projects, molecules, predictions, jobs int
	e := a.DB.Pool.QueryRow(r.Context(), `SELECT count(*),coalesce(sum((SELECT count(*) FROM molecules m WHERE m.project_id=p.id)),0),coalesce(sum((SELECT count(*) FROM predictions r WHERE r.project_id=p.id)),0),coalesce(sum((SELECT count(*) FROM jobs j WHERE j.project_id=p.id AND j.status IN ('RUNNING','QUEUED'))),0) FROM projects p WHERE p.owner_id=$1`, owner(r)).Scan(&projects, &molecules, &predictions, &jobs)
	if e != nil {
		return e
	}
	var model *domain.ModelRef
	if m, e := a.Predictions.Resolve(r.Context(), "aqueous_solubility", nil); e == nil {
		model = &m.Ref
	}
	return respond(w, 200, map[string]any{"projects": projects, "molecules": molecules, "predictions": predictions, "active_jobs": jobs, "active_model": model})
}

type moleculeInput struct {
	Smiles string  `json:"smiles"`
	Name   *string `json:"name"`
}

func (a *API) inspect(w http.ResponseWriter, r *http.Request) error {
	var in struct {
		Smiles string `json:"smiles"`
	}
	if e := decode(w, r, &in); e != nil {
		return e
	}
	v, e := a.ML.Inspect(r.Context(), in.Smiles)
	if e != nil {
		return e
	}
	return respond(w, 200, v)
}
func (a *API) saveMolecule(w http.ResponseWriter, r *http.Request) error {
	var in moleculeInput
	if e := decode(w, r, &in); e != nil {
		return e
	}
	if in.Name != nil && len(*in.Name) > 512 {
		return domain.ErrBadRequest
	}
	p, e := a.DB.Project(r.Context(), owner(r), object(r))
	if e != nil {
		return e
	}
	if p.ArchivedAt != nil {
		return domain.ErrConflict
	}
	v, e := a.ML.Inspect(r.Context(), in.Smiles)
	if e != nil {
		return e
	}
	m, e := a.DB.SaveInspected(r.Context(), owner(r), p.ID, in.Name, v)
	if e != nil {
		return e
	}
	return respond(w, 201, m)
}
func (a *API) molecule(w http.ResponseWriter, r *http.Request) error {
	m, e := a.DB.Molecule(r.Context(), owner(r), object(r))
	if e != nil {
		return e
	}
	return respond(w, 200, m)
}
func (a *API) structure(w http.ResponseWriter, r *http.Request) error {
	m, e := a.DB.Molecule(r.Context(), owner(r), object(r))
	if e != nil {
		return e
	}
	v, e := a.ML.Inspect(r.Context(), m.Canonical)
	if e != nil {
		return e
	}
	w.Header().Set("Content-Type", "image/png")
	_, e = w.Write(v.PNG)
	return e
}
func (a *API) molecules(w http.ResponseWriter, r *http.Request) error {
	c, n, e := pagination(r)
	if e != nil {
		return e
	}
	if _, e = a.DB.Project(r.Context(), owner(r), object(r)); e != nil {
		return e
	}
	q := r.URL.Query()
	sortBy, order := q.Get("sort"), q.Get("order")
	if sortBy == "" {
		sortBy = "created_at"
	}
	if order == "" {
		order = "desc"
	}
	v, e := a.DB.Molecules(r.Context(), owner(r), object(r), q.Get("q"), sortBy, order, c, q.Get("cursor") == "", n)
	if e != nil {
		return e
	}
	return respond(w, 200, v)
}
func (a *API) similar(w http.ResponseWriter, r *http.Request) error {
	var in struct {
		Smiles string           `json:"smiles"`
		Model  *domain.ModelRef `json:"model"`
		Limit  int              `json:"limit"`
	}
	in.Limit = 5
	if e := decode(w, r, &in); e != nil {
		return e
	}
	if in.Limit < 1 || in.Limit > 20 {
		return domain.ErrBadRequest
	}
	m, e := a.Predictions.Resolve(r.Context(), "aqueous_solubility", in.Model)
	if e != nil {
		return e
	}
	v, e := a.ML.Similar(r.Context(), in.Smiles, m.Ref, in.Limit)
	if e != nil {
		return e
	}
	return respond(w, 200, v)
}
func (a *API) explanations(w http.ResponseWriter, r *http.Request) error {
	v, e := a.DB.Explanations(r.Context(), owner(r), object(r))
	if e != nil {
		return e
	}
	return respond(w, 200, domain.Page[domain.Explanation]{Items: v})
}
func (a *API) explain(w http.ResponseWriter, r *http.Request) error {
	j, e := a.Jobs.Explain(r.Context(), owner(r), object(r))
	if e != nil {
		return e
	}
	return respond(w, 202, j)
}
func (a *API) properties(w http.ResponseWriter, r *http.Request) error {
	rows, e := a.DB.Pool.Query(r.Context(), "SELECT id,name,prediction_type,target_unit FROM properties ORDER BY id")
	if e != nil {
		return e
	}
	defer rows.Close()
	items := []map[string]string{}
	for rows.Next() {
		var id, name, kind, unit string
		if e = rows.Scan(&id, &name, &kind, &unit); e != nil {
			return e
		}
		items = append(items, map[string]string{"id": id, "name": name, "prediction_type": kind, "target_unit": unit})
	}
	if e = rows.Err(); e != nil {
		return e
	}
	return respond(w, 200, domain.Page[map[string]string]{Items: items})
}
func (a *API) models(w http.ResponseWriter, r *http.Request) error {
	v, e := a.DB.Models(r.Context(), object(r))
	if e != nil {
		return e
	}
	if len(v) == 0 {
		if _, e = a.Predictions.Resolve(r.Context(), "aqueous_solubility", nil); e != nil {
			return e
		}
		v, e = a.DB.Models(r.Context(), object(r))
		if e != nil {
			return e
		}
	}
	if object(r) != "" && len(v) == 0 {
		return domain.ErrMissing
	}
	return respond(w, 200, domain.Page[domain.Model]{Items: v})
}
func (a *API) version(w http.ResponseWriter, r *http.Request) error {
	all, e := a.DB.Models(r.Context(), object(r))
	if e != nil {
		return e
	}
	for _, m := range all {
		if m.Ref.Version == chi.URLParam(r, "version") {
			return respond(w, 200, m)
		}
	}
	return domain.ErrMissing
}
func (a *API) activate(w http.ResponseWriter, r *http.Request) error {
	if session(r).User.Role != "admin" {
		return domain.ErrDenied
	}
	models, e := a.ML.Models(r.Context())
	if e != nil {
		return e
	}
	for _, m := range models {
		if m.Ref.ID == object(r) && m.Ref.Version == chi.URLParam(r, "version") {
			if m.State != "ACTIVE" && m.State != "AVAILABLE" {
				return domain.ErrConflict
			}
			if e = a.DB.SyncModels(r.Context(), models); e != nil {
				return e
			}
			if e = a.DB.Activate(r.Context(), owner(r), m); e != nil {
				return e
			}
			m.State = "ACTIVE"
			slog.Info("model_activated", "model_id", m.Ref.ID, "model_version", m.Ref.Version, "request_id", domain.Trace(r.Context()))
			return respond(w, 200, m)
		}
	}
	return domain.ErrMissing
}
func (a *API) research(w http.ResponseWriter, r *http.Request) error {
	name := "benchmarks"
	if strings.HasSuffix(r.URL.Path, "/datasets") {
		name = "datasets"
	}
	b, e := os.ReadFile(filepath.Join(a.C.Research, name+".json"))
	if e != nil || !json.Valid(b) {
		return fmt.Errorf("research publication unavailable")
	}
	w.Header().Set("Content-Type", "application/json")
	_, e = w.Write(b)
	return e
}
