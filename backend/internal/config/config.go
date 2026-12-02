package config

import (
	"fmt"
	"net/url"
	"os"
	"strconv"
	"strings"
	"time"
)

type Config struct {
	TrustProxyHeaders                                                                      bool
	Addr, Origin, DB, ML, Env, Research, LogLevel                                          string
	PredictTimeout, BatchTimeout, ExplainTimeout, SessionTTL, Idle, Poll, Lease, Heartbeat time.Duration
	Workers, Attempts, MaxRows, MaxBytes, BatchSize                                        int
}

func val(name, fallback string) string {
	if s, ok := os.LookupEnv(name); ok {
		return s
	}
	return fallback
}
func Load() (Config, error) {
	c := Config{Env: val("APP_ENV", "production"), Addr: val("HTTP_ADDR", ":8080"), Origin: val("PUBLIC_ORIGIN", "http://localhost:8080"), DB: os.Getenv("DATABASE_URL"), ML: val("ML_GRPC_ADDR", "ml-engine:50051"), Research: val("RESEARCH_DIR", "../public/research"), LogLevel: val("LOG_LEVEL", "info")}
	if c.DB == "" || c.ML == "" || c.Addr == "" {
		return c, fmt.Errorf("DATABASE_URL, ML_GRPC_ADDR and HTTP_ADDR are required")
	}
	if c.Env != "production" && c.Env != "development" && c.Env != "test" {
		return c, fmt.Errorf("invalid APP_ENV")
	}
	u, err := url.Parse(c.Origin)
	if err != nil || u.Host == "" || (u.Scheme != "http" && u.Scheme != "https") || u.Path != "" || u.RawQuery != "" || u.Fragment != "" || u.User != nil || (c.Env == "production" && u.Scheme != "https") {
		return c, fmt.Errorf("invalid PUBLIC_ORIGIN")
	}
	c.TrustProxyHeaders, err = strconv.ParseBool(val("TRUST_PROXY_HEADERS", "false"))
	if err != nil {
		return c, fmt.Errorf("invalid TRUST_PROXY_HEADERS")
	}
	if !strings.HasPrefix(c.DB, "postgresql://") && !strings.HasPrefix(c.DB, "postgres://") {
		return c, fmt.Errorf("invalid DATABASE_URL")
	}
	for _, d := range []struct {
		name, fallback string
		ptr            *time.Duration
	}{{"ML_PREDICT_TIMEOUT", "10s", &c.PredictTimeout}, {"ML_BATCH_TIMEOUT", "45s", &c.BatchTimeout}, {"ML_EXPLAIN_TIMEOUT", "60s", &c.ExplainTimeout}, {"SESSION_TTL", "24h", &c.SessionTTL}, {"SESSION_IDLE_TIMEOUT", "2h", &c.Idle}, {"JOB_POLL_INTERVAL", "1s", &c.Poll}, {"JOB_LEASE_DURATION", "90s", &c.Lease}, {"JOB_HEARTBEAT_INTERVAL", "10s", &c.Heartbeat}} {
		*d.ptr, err = time.ParseDuration(val(d.name, d.fallback))
		if err != nil || *d.ptr <= 0 {
			return c, fmt.Errorf("invalid %s", d.name)
		}
	}
	for _, n := range []struct {
		name, fallback string
		max            int
		ptr            *int
	}{{"JOB_WORKERS", "1", 64, &c.Workers}, {"JOB_MAX_ATTEMPTS", "3", 16, &c.Attempts}, {"BATCH_MAX_ROWS", "10000", 10000, &c.MaxRows}, {"BATCH_MAX_FILE_BYTES", "10485760", 10485760, &c.MaxBytes}, {"ML_BATCH_SIZE", "32", 32, &c.BatchSize}} {
		*n.ptr, err = strconv.Atoi(val(n.name, n.fallback))
		if err != nil || *n.ptr < 1 || *n.ptr > n.max {
			return c, fmt.Errorf("invalid %s", n.name)
		}
	}
	if c.Heartbeat >= c.Lease || c.Idle > c.SessionTTL {
		return c, fmt.Errorf("invalid lease or session durations")
	}
	switch c.LogLevel {
	case "debug", "info", "warn", "error":
	default:
		return c, fmt.Errorf("invalid LOG_LEVEL")
	}
	return c, nil
}
