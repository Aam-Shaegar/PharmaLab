package integration

import (
	"context"
	"encoding/json"
	"errors"
	"github.com/Aam-Shaegar/PharmaLab/backend/internal/config"
	"github.com/Aam-Shaegar/PharmaLab/backend/internal/domain"
	"github.com/Aam-Shaegar/PharmaLab/backend/internal/inference"
	"github.com/Aam-Shaegar/PharmaLab/backend/internal/repository"
	"github.com/Aam-Shaegar/PharmaLab/backend/internal/service"
	transport "github.com/Aam-Shaegar/PharmaLab/backend/internal/transport/http"
	"github.com/Aam-Shaegar/PharmaLab/backend/internal/worker"
	"github.com/google/uuid"
	"github.com/jackc/pgx/v5"
	"net/http"
	"net/http/httptest"
	"net/url"
	"os"
	"path/filepath"
	"strings"
	"sync"
	"testing"
	"time"
)

func require(t *testing.T, e error) {
	t.Helper()
	if e != nil {
		t.Fatal(e)
	}
}
func database(t *testing.T) *repository.Store {
	t.Helper()
	dsn := os.Getenv("TEST_DATABASE_URL")
	if dsn == "" {
		t.Skip("set TEST_DATABASE_URL to run PostgreSQL integration tests")
	}
	ctx := context.Background()
	conn, e := pgx.Connect(ctx, dsn)
	require(t, e)
	name := "test_" + strings.ReplaceAll(uuid.NewString(), "-", "")
	schema := pgx.Identifier{name}.Sanitize()
	_, e = conn.Exec(ctx, "CREATE SCHEMA "+schema)
	require(t, e)
	t.Cleanup(func() {
		_, e := conn.Exec(ctx, "DROP SCHEMA "+schema+" CASCADE")
		if e != nil {
			t.Error(e)
		}
		conn.Close(ctx)
	})
	u, e := url.Parse(dsn)
	require(t, e)
	q := u.Query()
	q.Set("search_path", name)
	u.RawQuery = q.Encode()
	s, e := repository.Open(ctx, u.String())
	require(t, e)
	t.Cleanup(s.Pool.Close)
	files, e := filepath.Glob("../../migrations/*.up.sql")
	require(t, e)
	if len(files) == 0 {
		t.Fatal("migrations missing")
	}
	for _, f := range files {
		b, e := os.ReadFile(f)
		require(t, e)
		_, e = s.Pool.Exec(ctx, string(b))
		require(t, e)
	}
	return s
}
func fixture(t *testing.T, s *repository.Store) (context.Context, string, string, domain.ModelRecord) {
	t.Helper()
	ctx := context.Background()
	var owner string
	e := s.Pool.QueryRow(ctx, "INSERT INTO users(email,password_hash,role) VALUES('research@example.invalid','unusable','researcher') RETURNING id").Scan(&owner)
	require(t, e)
	p, e := s.CreateProject(ctx, owner, "Test", "")
	require(t, e)
	m := domain.Model{Ref: domain.ModelRef{ID: "model", Version: "1"}, Property: "aqueous_solubility", State: "ACTIVE", Hash: strings.Repeat("a", 64), Evaluation: map[string]float64{}}
	require(t, s.SyncModels(ctx, []domain.Model{m}))
	v, e := s.Resolve(ctx, m.Property, nil)
	require(t, e)
	return ctx, owner, p.ID, v
}
func TestExclusiveLeaseRecoveryFencingAndCancel(t *testing.T) {
	s := database(t)
	ctx, u, p, m := fixture(t, s)
	items := []domain.ItemInput{{ID: "a", Smiles: "CCO"}, {ID: "b", Smiles: "C"}}
	j, e := s.CreateJob(ctx, u, p, m.ID, "BATCH_PREDICTION", "first", "hash", nil, items)
	require(t, e)
	var wg sync.WaitGroup
	winners := make(chan domain.Lease, 2)
	for range 2 {
		wg.Add(1)
		go func() {
			defer wg.Done()
			l, e := s.Claim(ctx, time.Minute)
			if e != nil {
				t.Error(e)
			} else if l != nil {
				winners <- *l
			}
		}()
	}
	wg.Wait()
	close(winners)
	if len(winners) != 1 {
		t.Fatal("concurrent double claim")
	}
	first := <-winners
	require(t, s.Heartbeat(ctx, first, time.Minute))
	pending, e := s.Pending(ctx, first, 1)
	require(t, e)
	if len(pending) != 1 {
		t.Fatal(pending)
	}
	outcomes := []domain.Outcome{{ItemID: pending[0].ID, Error: "INVALID_SMILES"}}
	_, e = s.Pool.Exec(ctx, "UPDATE jobs SET lease_until=now()-interval '1 second' WHERE id=$1", j.ID)
	require(t, e)
	id, e := s.Recover(ctx, 3)
	require(t, e)
	if id != j.ID {
		t.Fatal("missing recovery")
	}
	second, e := s.Claim(ctx, time.Minute)
	require(t, e)
	if second == nil || second.Epoch <= first.Epoch {
		t.Fatal("invalid epoch")
	}
	_, e = s.FinishItems(ctx, first, pending, outcomes, nil)
	if !errors.Is(e, repository.ErrLeaseLost) {
		t.Fatalf("obsolete lease wrote result: %v", e)
	}
	if e = s.Heartbeat(ctx, first, time.Minute); !errors.Is(e, repository.ErrLeaseLost) {
		t.Fatal(e)
	}
	done, e := s.FinishItems(ctx, *second, pending, outcomes, nil)
	require(t, e)
	if done {
		t.Fatal("unfinished job marked complete")
	}
	j, e = s.CancelJob(ctx, u, j.ID)
	require(t, e)
	if j.Status != "CANCELLED" || j.Failed != 1 || j.Cancelled != 1 || j.Progress != 100 {
		t.Fatal(j)
	}
	if e = s.Retry(ctx, *second, 3, 0); !errors.Is(e, repository.ErrLeaseLost) {
		t.Fatal("resurrection after cancel")
	}
	id, e = s.Recover(ctx, 3)
	require(t, e)
	if id != "" {
		t.Fatal("recovered cancelled job")
	}
}
func TestRetryBudgetIdempotencyAndQuota(t *testing.T) {
	s := database(t)
	ctx, u, p, m := fixture(t, s)
	create := func(key, hash string) (domain.Job, error) {
		return s.CreateJob(ctx, u, p, m.ID, "BATCH_PREDICTION", key, hash, nil, []domain.ItemInput{{Smiles: "C"}})
	}
	j, e := create("first", "a")
	require(t, e)
	same, e := create("first", "a")
	require(t, e)
	if same.ID != j.ID {
		t.Fatal("duplicate job")
	}
	if _, e = create("first", "b"); !errors.Is(e, domain.ErrConflict) {
		t.Fatal(e)
	}
	for range 3 {
		l, e := s.Claim(ctx, time.Minute)
		require(t, e)
		if l == nil {
			t.Fatal("expected job")
		}
		require(t, s.Retry(ctx, *l, 3, 0))
	}
	j, e = s.Job(ctx, u, j.ID)
	require(t, e)
	if j.Status != "FAILED" || j.Failed != 1 || j.Progress != 100 {
		t.Fatal(j)
	}
	for _, key := range []string{"a", "b", "c"} {
		_, e = create(key, key)
		require(t, e)
	}
	if _, e = create("d", "d"); !errors.Is(e, domain.ErrQuota) {
		t.Fatal(e)
	}
}

type browser struct {
	handler http.Handler
	cookie  *http.Cookie
	csrf    string
}

func (b *browser) send(t *testing.T, method, path, body, media, key string, code int) []byte {
	t.Helper()
	r := httptest.NewRequest(method, "/api/v1"+path, strings.NewReader(body))
	if b.cookie != nil {
		r.AddCookie(b.cookie)
	}
	r.Header.Set("X-CSRF-Token", b.csrf)
	r.Header.Set("Content-Type", media)
	r.Header.Set("Idempotency-Key", key)
	w := httptest.NewRecorder()
	b.handler.ServeHTTP(w, r)
	if w.Code != code {
		t.Fatalf("%s %s: wanted %d got %d: %s", method, path, code, w.Code, w.Body.String())
	}
	if path == "/auth/login" && code == 200 {
		b.cookie = w.Result().Cookies()[0]
		var s domain.Session
		require(t, json.Unmarshal(w.Body.Bytes(), &s))
		b.csrf = s.CSRF
	}
	return w.Body.Bytes()
}
func TestRealInferencePersistenceAndBatchHTTP(t *testing.T) {
	address := os.Getenv("TEST_ML_GRPC_ADDR")
	if address == "" {
		t.Skip("set TEST_ML_GRPC_ADDR to run the real ML service contract")
	}
	s := database(t)
	ctx, cancel := context.WithCancel(context.Background())
	t.Cleanup(cancel)
	c := config.Config{ML: address, PredictTimeout: 20 * time.Second, BatchTimeout: 45 * time.Second, ExplainTimeout: 60 * time.Second, SessionTTL: time.Hour, Idle: time.Hour, Workers: 1, Lease: 15 * time.Second, Heartbeat: time.Second, Poll: 20 * time.Millisecond, Attempts: 3, BatchSize: 32, MaxBytes: 10485760, MaxRows: 10000}
	ml, e := inference.New(c)
	require(t, e)
	t.Cleanup(func() { ml.Close() })
	dummy, e := service.Password("invalid-example-only")
	require(t, e)
	api := &transport.API{C: c, DB: s, ML: ml, Auth: service.Auth{DB: s, Dummy: dummy, TTL: c.SessionTTL, Idle: c.Idle}, Predictions: service.Predictions{Store: s, ML: ml}}
	api.Jobs = service.Jobs{DB: s, Predictions: api.Predictions}
	pool := &worker.Pool{Config: c, Store: s, Engine: ml}
	api.Workers = pool
	h := api.Handler()
	a, b := browser{handler: h}, browser{handler: h}
	for _, u := range []struct {
		b     *browser
		email string
	}{{&a, "alice@example.invalid"}, {&b, "bob@example.invalid"}} {
		pw := uuid.NewString()
		require(t, service.Account(ctx, s, "create", u.email, pw, "researcher"))
		v, e := json.Marshal(map[string]string{"email": u.email, "password": pw})
		require(t, e)
		u.b.send(t, "POST", "/auth/login", string(v), "application/json", "", 200)
	}
	var p domain.Project
	require(t, json.Unmarshal(a.send(t, "POST", "/projects", `{"name":"Study"}`, "application/json", "", 201), &p))
	path := "/projects/" + p.ID
	b.send(t, "GET", path, "", "", "", 404)
	a.send(t, "POST", path+"/predictions", `{"smiles":"C","property_id":"aqueous_solubility","model":{"model_id":"absent","version":"0"}}`, "application/json", "", 404)
	pred := `{"smiles":"CCO","property_id":"aqueous_solubility"}`
	var v domain.Prediction
	require(t, json.Unmarshal(a.send(t, "POST", path+"/predictions", pred, "application/json", "one", 201), &v))
	again := a.send(t, "POST", path+"/predictions", pred, "application/json", "one", 201)
	var replay domain.Prediction
	require(t, json.Unmarshal(again, &replay))
	if replay.ID != v.ID || replay.Model != v.Model || v.Canonical != "CCO" || v.Target == "" {
		t.Fatal("prediction identity")
	}
	a.send(t, "POST", path+"/predictions", strings.Replace(pred, "CCO", "CCC", 1), "application/json", "one", 409)
	b.send(t, "GET", "/predictions/"+v.ID, "", "", "", 404)
	var saved domain.Prediction
	require(t, json.Unmarshal(a.send(t, "GET", "/predictions/"+v.ID, "", "", "", 200), &saved))
	if saved.Value != v.Value {
		t.Fatal("persisted value changed")
	}
	csv := "id,smiles\ncompound1,CCO\n=example,C1CC\ncompound1,CCO\ntoo-long," + strings.Repeat("C", 300<<10) + "\n"
	var job domain.Job
	require(t, json.Unmarshal(a.send(t, "POST", path+"/batch-jobs", csv, "text/csv", "job", 202), &job))
	jpath := "/jobs/" + job.ID
	var duplicate domain.Job
	require(t, json.Unmarshal(a.send(t, "POST", path+"/batch-jobs", csv, "text/csv", "job", 202), &duplicate))
	if job.ID != duplicate.ID {
		t.Fatal("duplicate batch")
	}
	a.send(t, "POST", path+"/batch-jobs", csv+"d,C\n", "text/csv", "job", 409)
	b.send(t, "GET", jpath+"/export?format=csv", "", "", "", 404)
	workCtx, stop := context.WithCancel(ctx)
	done := make(chan struct{})
	go func() { defer close(done); pool.Run(workCtx) }()
	defer func() { stop(); <-done }()
	until := time.Now().Add(time.Minute)
	for time.Now().Before(until) {
		raw := a.send(t, "GET", jpath, "", "", "", 200)
		require(t, json.Unmarshal(raw, &job))
		if job.Status == "COMPLETED" || job.Status == "FAILED" {
			break
		}
		time.Sleep(150 * time.Millisecond)
	}
	if job.Status != "COMPLETED" || job.Succeeded != 2 || job.Failed != 2 || job.Progress != 100 {
		t.Fatal(job)
	}
	export := a.send(t, "GET", jpath+"/export?format=csv", "", "", "", 200)
	if !strings.Contains(string(export), "'=example,") {
		t.Fatal("unsafe or missing input")
	}
	var results []domain.JobResult
	require(t, json.Unmarshal(a.send(t, "GET", jpath+"/export?format=json", "", "", "", 200), &results))
	if len(results) != 4 || results[3].Error != "INVALID_SMILES" || results[0].Value == nil || results[1].Value != nil || results[1].Error == "" || results[2].ModelID != v.Model.ID {
		t.Fatal(results)
	}
	n := 0
	require(t, s.Pool.QueryRow(ctx, "SELECT count(*) FROM predictions").Scan(&n))
	if n != 3 {
		t.Fatal("unexpected saved result count", n)
	}
	a.send(t, "POST", "/admin/models/"+v.Model.ID+"/versions/"+v.Model.Version+"/activate", "", "", "", 403)
}

func TestSessionRevocationAndExpiry(t *testing.T) {
	s := database(t)
	ctx := context.Background()
	pw := uuid.NewString()
	email := "admin@example.invalid"
	require(t, service.Account(ctx, s, "create", email, pw, "admin"))
	dummy, e := service.Password(uuid.NewString())
	require(t, e)
	a := service.Auth{DB: s, Dummy: dummy, TTL: time.Hour, Idle: time.Minute}
	sess, token, e := a.Login(ctx, email, pw)
	require(t, e)
	if sess.User.Role != "admin" || sess.CSRF == "" {
		t.Fatal("session claims")
	}
	if _, e = a.Current(ctx, token); e != nil {
		t.Fatal(e)
	}
	_, e = s.Pool.Exec(ctx, "UPDATE sessions SET last_seen_at=now()-interval '61 seconds'")
	require(t, e)
	if _, e = a.Current(ctx, token); !errors.Is(e, domain.ErrCredentials) {
		t.Fatal("idle token accepted")
	}
	_, token, e = a.Login(ctx, email, pw)
	require(t, e)
	_, e = s.Pool.Exec(ctx, "UPDATE sessions SET expires_at=now()-interval '1 second'")
	require(t, e)
	if _, e = a.Current(ctx, token); !errors.Is(e, domain.ErrCredentials) {
		t.Fatal("expired token accepted")
	}
	_, token, e = a.Login(ctx, email, pw)
	require(t, e)
	replacement := uuid.NewString()
	require(t, service.Account(ctx, s, "password", email, replacement, "researcher"))
	if _, e = a.Current(ctx, token); !errors.Is(e, domain.ErrCredentials) {
		t.Fatal("password change kept session")
	}
	if _, _, e = a.Login(ctx, email, pw); !errors.Is(e, domain.ErrCredentials) {
		t.Fatal("old password accepted")
	}
	_, token, e = a.Login(ctx, email, replacement)
	require(t, e)
	require(t, a.Logout(ctx, token))
	if _, e = a.Current(ctx, token); !errors.Is(e, domain.ErrCredentials) {
		t.Fatal("revoked session accepted")
	}
	_, token, e = a.Login(ctx, email, replacement)
	require(t, e)
	require(t, service.Account(ctx, s, "disable", email, "", "researcher"))
	if _, e = a.Current(ctx, token); !errors.Is(e, domain.ErrCredentials) {
		t.Fatal("disabled account session accepted")
	}
	if _, _, e = a.Login(ctx, email, replacement); !errors.Is(e, domain.ErrCredentials) {
		t.Fatal("disabled account authenticated")
	}
}
func TestConcurrentPredictionIdempotencyAndModelDigest(t *testing.T) {
	s := database(t)
	ctx, owner, project, m := fixture(t, s)
	r := domain.Result{Canonical: "C", Value: 1, Model: m.Ref, Property: m.Property, Target: "LogS", Schema: "1", Warnings: []string{}}
	var wg sync.WaitGroup
	ids := make(chan string, 8)
	for range 8 {
		wg.Add(1)
		go func() {
			defer wg.Done()
			saved, e := s.SavePrediction(ctx, owner, project, m.ID, "C", "shared", "same", r)
			if e != nil {
				t.Error(e)
				return
			}
			ids <- saved.ID
		}()
	}
	wg.Wait()
	close(ids)
	unique := map[string]bool{}
	for id := range ids {
		unique[id] = true
	}
	if len(unique) != 1 {
		t.Fatal("inconsistent prediction ids")
	}
	n := 0
	require(t, s.Pool.QueryRow(ctx, "SELECT count(*) FROM predictions").Scan(&n))
	if n != 1 {
		t.Fatal(n)
	}
	m.Hash = strings.Repeat("b", 64)
	if e := s.SyncModels(ctx, []domain.Model{m.Model}); !errors.Is(e, domain.ErrConflict) {
		t.Fatal("changed artifact digest accepted")
	}
	if e := s.Activate(ctx, owner, m.Model); !errors.Is(e, domain.ErrDenied) {
		t.Fatal("researcher activated model")
	}
	_, e := s.Pool.Exec(ctx, "UPDATE users SET role='admin' WHERE id=$1", owner)
	require(t, e)
	if e = s.Activate(ctx, owner, m.Model); !errors.Is(e, domain.ErrMissing) {
		t.Fatal("unverified release activated")
	}
}

func TestCatalogChangePreservesPinnedVersionAndHistory(t *testing.T) {
	store := database(t)
	ctx, user, project, original := fixture(t, store)
	job, err := store.CreateJob(ctx, user, project, original.ID, "BATCH_PREDICTION", "first", "hash", nil, []domain.ItemInput{{Smiles: "C"}})
	require(t, err)
	replacement := original.Model
	replacement.Ref.Version = "2"
	replacement.Hash = strings.Repeat("b", 64)
	if err := store.SyncModels(ctx, []domain.Model{replacement}); !errors.Is(err, domain.ErrConflict) {
		t.Fatal("dropped queued model", err)
	}
	_, err = store.CancelJob(ctx, user, job.ID)
	require(t, err)
	require(t, store.SyncModels(ctx, []domain.Model{replacement}))
	active, err := store.Resolve(ctx, replacement.Property, nil)
	require(t, err)
	if active.Ref != replacement.Ref {
		t.Fatal(active.Ref)
	}
	if _, err := store.Resolve(ctx, original.Property, &original.Ref); !errors.Is(err, domain.ErrMissing) {
		t.Fatal(err)
	}
	models, err := store.Models(ctx, original.Ref.ID)
	require(t, err)
	if len(models) != 2 || models[0].State != "RETIRED" || models[1].State != "ACTIVE" {
		t.Fatal(models)
	}
	historical, err := store.Job(ctx, user, job.ID)
	require(t, err)
	if historical.Model != original.Ref {
		t.Fatal(historical.Model)
	}
	original.State = "AVAILABLE"
	require(t, store.SyncModels(ctx, []domain.Model{original.Model, replacement}))
	revived, err := store.Resolve(ctx, original.Property, &original.Ref)
	require(t, err)
	if revived.State != "AVAILABLE" {
		t.Fatal(revived.State)
	}
}
