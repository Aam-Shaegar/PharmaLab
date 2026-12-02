package transport

import (
	"context"
	"crypto/subtle"
	"encoding/json"
	"errors"
	"fmt"
	"github.com/Aam-Shaegar/PharmaLab/backend/internal/config"
	"github.com/Aam-Shaegar/PharmaLab/backend/internal/domain"
	"github.com/Aam-Shaegar/PharmaLab/backend/internal/inference"
	"github.com/Aam-Shaegar/PharmaLab/backend/internal/observability"
	"github.com/Aam-Shaegar/PharmaLab/backend/internal/repository"
	"github.com/Aam-Shaegar/PharmaLab/backend/internal/service"
	"github.com/Aam-Shaegar/PharmaLab/backend/internal/worker"
	"github.com/go-chi/chi/v5"
	"github.com/google/uuid"
	"io"
	"log/slog"
	"mime"
	"net"
	"net/http"
	"strings"
	"sync"
	"time"
)

type API struct {
	Jobs        service.Jobs
	Workers     *worker.Pool
	C           config.Config
	DB          *repository.Store
	ML          *inference.Client
	Auth        service.Auth
	Predictions service.Predictions
	limits      limiter
}
type sessionKey struct{}
type handler func(http.ResponseWriter, *http.Request) error

func wrap(h handler) http.HandlerFunc {
	return func(w http.ResponseWriter, r *http.Request) {
		if e := h(w, r); e != nil {
			failure(w, r, e)
		}
	}
}
func session(r *http.Request) domain.Session { return r.Context().Value(sessionKey{}).(domain.Session) }
func owner(r *http.Request) string           { return session(r).User.ID }
func object(r *http.Request) string          { return chi.URLParam(r, "id") }
func respond(w http.ResponseWriter, status int, v any) error {
	w.Header().Set("Content-Type", "application/json")
	w.WriteHeader(status)
	return json.NewEncoder(w).Encode(v)
}
func failure(w http.ResponseWriter, r *http.Request, e error) {
	code, statusCode, msg := "INTERNAL_ERROR", 500, "Internal server error"
	for _, v := range []struct {
		err       error
		status    int
		code, msg string
	}{{domain.ErrBadRequest, 400, "INVALID_REQUEST", "Invalid request"}, {domain.ErrCredentials, 401, "UNAUTHENTICATED", "Authentication required"}, {domain.ErrDenied, 403, "FORBIDDEN", "Access denied"}, {domain.ErrMissing, 404, "NOT_FOUND", "Resource not found"}, {domain.ErrConflict, 409, "CONFLICT", "Conflicting state or idempotency key"}, {domain.ErrTooLarge, 413, "TOO_LARGE", "Request exceeds the configured limit"}, {domain.ErrStructure, 422, "INVALID_SMILES", "Invalid molecular structure"}, {domain.ErrUnsupported, 409, "UNSUPPORTED", "Capability unavailable for this model"}, {domain.ErrQuota, 429, "RATE_LIMITED", "Request limit reached"}, {domain.ErrUnavailable, 503, "ML_UNAVAILABLE", "Inference temporarily unavailable"}, {domain.ErrTimeout, 504, "DEADLINE_EXCEEDED", "Inference deadline exceeded"}, {context.DeadlineExceeded, 504, "DEADLINE_EXCEEDED", "Request deadline exceeded"}} {
		if errors.Is(e, v.err) {
			code, statusCode, msg = v.code, v.status, v.msg
			break
		}
	}
	if statusCode == 500 {
		slog.Error("request_failed", "request_id", domain.Trace(r.Context()), "error_type", code)
	}
	respond(w, statusCode, map[string]any{"error": map[string]string{"code": code, "message": msg, "request_id": domain.Trace(r.Context())}})
}
func decode(w http.ResponseWriter, r *http.Request, v any) error {
	media, _, e := mime.ParseMediaType(r.Header.Get("Content-Type"))
	if e != nil || media != "application/json" {
		return domain.ErrBadRequest
	}
	dec := json.NewDecoder(http.MaxBytesReader(w, r.Body, 1<<20))
	dec.DisallowUnknownFields()
	if e := dec.Decode(v); e != nil {
		var large *http.MaxBytesError
		if errors.As(e, &large) {
			return domain.ErrTooLarge
		}
		return domain.ErrBadRequest
	}
	if e := dec.Decode(new(any)); e != io.EOF {
		return domain.ErrBadRequest
	}
	return nil
}

type bucket struct {
	count   int
	expires time.Time
}
type limiter struct {
	mu   sync.Mutex
	b    map[string]bucket
	next time.Time
}

func (l *limiter) allow(key string, max int, ttl time.Duration) bool {
	l.mu.Lock()
	defer l.mu.Unlock()
	now := time.Now()
	if l.b == nil {
		l.b = make(map[string]bucket)
	}
	if now.After(l.next) {
		for k, v := range l.b {
			if !v.expires.After(now) {
				delete(l.b, k)
			}
		}
		l.next = now.Add(time.Minute)
	}
	v := l.b[key]
	if !v.expires.After(now) {
		if len(l.b) >= 32000 {
			return false
		}
		v = bucket{expires: now.Add(ttl)}
	}
	if v.count >= max {
		return false
	}
	v.count++
	l.b[key] = v
	return true
}
func (l *limiter) refund(keys ...string) {
	l.mu.Lock()
	defer l.mu.Unlock()
	for _, key := range keys {
		v := l.b[key]
		if v.count <= 1 {
			delete(l.b, key)
		} else {
			v.count--
			l.b[key] = v
		}
	}
}
func (a *API) Handler() http.Handler {
	r := chi.NewRouter()
	r.Use(func(next http.Handler) http.Handler {
		return http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
			defer observability.HTTP.Observe(time.Now())
			id := uuid.NewString()
			ctx := context.WithValue(r.Context(), domain.RequestID{}, id)
			budget := 15 * time.Second
			if strings.HasSuffix(r.URL.Path, "/batch-jobs") || strings.HasSuffix(r.URL.Path, "/export") {
				budget = 2 * time.Minute
			}
			ctx, cancel := context.WithTimeout(ctx, budget)
			defer cancel()
			w.Header().Set("X-Request-ID", id)
			w.Header().Set("X-Content-Type-Options", "nosniff")
			w.Header().Set("Cache-Control", "no-store")
			next.ServeHTTP(w, r.WithContext(ctx))
		})
	})
	r.Get("/healthz", func(w http.ResponseWriter, r *http.Request) { respond(w, 200, map[string]string{"status": "ok"}) })
	r.Get("/readyz", func(w http.ResponseWriter, r *http.Request) {
		if a.DB.Pool.Ping(r.Context()) != nil {
			w.WriteHeader(503)
			return
		}
		respond(w, 200, map[string]string{"status": "ready"})
	})
	r.Get("/metrics", func(w http.ResponseWriter, r *http.Request) {
		w.Header().Set("Content-Type", "text/plain; version=0.0.4")
		observability.Write(w)
		q, running, c, f, e := a.DB.JobCounts(r.Context())
		if e == nil {
			fmt.Fprintf(w, "jobs_queued %d\njobs_running %d\njobs_completed_total %d\njobs_failed_total %d\njob_retries_total %d\njob_recovery_total %d\n", q, running, c, f, a.Workers.Retries.Load(), a.Workers.Recoveries.Load())
		}
	})
	r.Route("/api/v1", func(r chi.Router) {
		r.Post("/auth/login", wrap(limitPasswordWork(a.login)))
		r.Group(func(r chi.Router) {
			r.Use(a.authenticated)
			a.resources(r)
			r.Get("/auth/me", wrap(func(w http.ResponseWriter, r *http.Request) error { return respond(w, 200, session(r)) }))
			r.Post("/auth/logout", wrap(a.logout))
			r.Post("/projects", wrap(a.createProject))
			r.Get("/projects/{id}", wrap(a.project))
			r.Post("/projects/{id}/predictions", wrap(a.predict))
			r.Get("/predictions/{id}", wrap(a.prediction))
		})
	})
	return r
}
func (a *API) cookie(w http.ResponseWriter, value string, age int) {
	http.SetCookie(w, &http.Cookie{Name: "pharmalab_session", Value: value, Path: "/", HttpOnly: true, Secure: a.C.Env == "production", SameSite: http.SameSiteLaxMode, MaxAge: age})
}
func limitPasswordWork(next handler) handler {
	admitted := make(chan struct{}, 20)
	hashing := make(chan struct{}, 2)
	return func(w http.ResponseWriter, r *http.Request) error {
		select {
		case admitted <- struct{}{}:
			defer func() { <-admitted }()
		default:
			return domain.ErrQuota
		}
		select {
		case hashing <- struct{}{}:
			defer func() { <-hashing }()
			return next(w, r)
		case <-r.Context().Done():
			return r.Context().Err()
		}
	}
}

func clientIP(r *http.Request, trustedProxy bool) string {
	if trustedProxy {
		hops := strings.Split(r.Header.Get("X-Forwarded-For"), ",")
		if ip := net.ParseIP(strings.TrimSpace(hops[len(hops)-1])); ip != nil {
			return ip.String()
		}
	}
	host, _, _ := net.SplitHostPort(r.RemoteAddr)
	return host
}

func (a *API) login(w http.ResponseWriter, r *http.Request) error {
	if o := r.Header.Get("Origin"); o != "" && o != a.C.Origin {
		return domain.ErrDenied
	}
	var in struct {
		Email    string `json:"email"`
		Password string `json:"password"`
	}
	if e := decode(w, r, &in); e != nil {
		return e
	}
	ipKey := "login-ip:" + clientIP(r, a.C.TrustProxyHeaders)
	userKey := "login-account:" + service.Hash(strings.ToLower(strings.TrimSpace(in.Email)))
	if !a.limits.allow(ipKey, 5, 15*time.Minute) {
		return domain.ErrQuota
	}
	if !a.limits.allow(userKey, 5, 15*time.Minute) {
		a.limits.refund(ipKey)
		return domain.ErrQuota
	}
	sess, token, e := a.Auth.Login(r.Context(), in.Email, in.Password)
	if e != nil {
		if !errors.Is(e, domain.ErrCredentials) {
			a.limits.refund(ipKey, userKey)
		}
		slog.Info("authentication_failed", "request_id", domain.Trace(r.Context()))
		return e
	}
	a.limits.refund(ipKey, userKey)
	a.cookie(w, token, int(a.C.SessionTTL.Seconds()))
	return respond(w, 200, sess)
}
func (a *API) authenticated(next http.Handler) http.Handler {
	return http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		c, e := r.Cookie("pharmalab_session")
		if e != nil {
			failure(w, r, domain.ErrCredentials)
			return
		}
		s, e := a.Auth.Current(r.Context(), c.Value)
		if e != nil {
			failure(w, r, e)
			return
		}
		if !a.limits.allow("user:"+s.User.ID, 120, time.Minute) {
			failure(w, r, domain.ErrQuota)
			return
		}
		if r.Method != "GET" && (subtle.ConstantTimeCompare([]byte(s.CSRF), []byte(r.Header.Get("X-CSRF-Token"))) != 1 || (r.Header.Get("Origin") != "" && r.Header.Get("Origin") != a.C.Origin)) {
			failure(w, r, domain.ErrDenied)
			return
		}
		next.ServeHTTP(w, r.WithContext(context.WithValue(r.Context(), sessionKey{}, s)))
	})
}
func (a *API) logout(w http.ResponseWriter, r *http.Request) error {
	c, _ := r.Cookie("pharmalab_session")
	if e := a.Auth.Logout(r.Context(), c.Value); e != nil {
		return e
	}
	a.cookie(w, "", -1)
	w.WriteHeader(204)
	return nil
}
func (a *API) createProject(w http.ResponseWriter, r *http.Request) error {
	var in struct {
		Name        string `json:"name"`
		Description string `json:"description"`
	}
	if e := decode(w, r, &in); e != nil {
		return e
	}
	p, e := a.DB.CreateProject(r.Context(), owner(r), strings.TrimSpace(in.Name), in.Description)
	if e != nil {
		return e
	}
	return respond(w, 201, p)
}
func (a *API) project(w http.ResponseWriter, r *http.Request) error {
	p, e := a.DB.Project(r.Context(), owner(r), object(r))
	if e != nil {
		return e
	}
	return respond(w, 200, p)
}
func (a *API) predict(w http.ResponseWriter, r *http.Request) error {
	in := domain.PredictInput{Uncertainty: true, Similarity: true}
	if e := decode(w, r, &in); e != nil {
		return e
	}
	p, e := a.Predictions.Run(r.Context(), owner(r), object(r), r.Header.Get("Idempotency-Key"), in)
	if e != nil {
		return e
	}
	return respond(w, 201, p)
}
func (a *API) prediction(w http.ResponseWriter, r *http.Request) error {
	p, e := a.DB.Prediction(r.Context(), owner(r), object(r))
	if e != nil {
		return e
	}
	return respond(w, 200, p)
}
