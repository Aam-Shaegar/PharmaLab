package app

import (
	"context"
	"errors"
	"github.com/Aam-Shaegar/PharmaLab/backend/internal/config"
	"github.com/Aam-Shaegar/PharmaLab/backend/internal/inference"
	"github.com/Aam-Shaegar/PharmaLab/backend/internal/repository"
	"github.com/Aam-Shaegar/PharmaLab/backend/internal/service"
	transport "github.com/Aam-Shaegar/PharmaLab/backend/internal/transport/http"
	"github.com/Aam-Shaegar/PharmaLab/backend/internal/worker"
	"log/slog"
	"net/http"
	"os"
	"time"
)

func Run(ctx context.Context, c config.Config) error {
	var level slog.Level
	if e := level.UnmarshalText([]byte(c.LogLevel)); e != nil {
		return e
	}
	slog.SetDefault(slog.New(slog.NewJSONHandler(os.Stdout, &slog.HandlerOptions{Level: level})).With("service", "backend"))
	store, e := repository.Open(ctx, c.DB)
	if e != nil {
		return e
	}
	defer store.Pool.Close()
	ml, e := inference.New(c)
	if e != nil {
		return e
	}
	defer ml.Close()
	dummy, e := service.Password("pharmalab-invalid-account")
	if e != nil {
		return e
	}
	api := &transport.API{C: c, DB: store, ML: ml, Auth: service.Auth{DB: store, TTL: c.SessionTTL, Idle: c.Idle, Dummy: dummy}, Predictions: service.Predictions{Store: store, ML: ml}}
	api.Jobs = service.Jobs{DB: store, Predictions: api.Predictions}
	api.Workers = &worker.Pool{Store: store, Engine: ml, Config: c}
	workerCtx, stopWorkers := context.WithCancel(ctx)
	workersDone := make(chan struct{})
	go func() { defer close(workersDone); api.Workers.Run(workerCtx) }()
	defer func() { stopWorkers(); <-workersDone }()
	go func() {
		delay := time.NewTicker(5 * time.Second)
		defer delay.Stop()
		for {
			models, err := ml.Models(workerCtx)
			if err == nil {
				err = store.SyncModels(workerCtx, models)
			}
			if err == nil {
				return
			}
			slog.Warn("catalog_refresh_failed")
			select {
			case <-workerCtx.Done():
				return
			case <-delay.C:
			}
		}
	}()
	srv := &http.Server{Addr: c.Addr, Handler: api.Handler(), ReadHeaderTimeout: 5 * time.Second, ReadTimeout: 2 * time.Minute, WriteTimeout: 130 * time.Second, IdleTimeout: 60 * time.Second, MaxHeaderBytes: 32768}
	errs := make(chan error, 1)
	go func() { errs <- srv.ListenAndServe() }()
	slog.Info("service_started", "address", c.Addr)
	select {
	case <-ctx.Done():
		stop, cancel := context.WithTimeout(context.Background(), 15*time.Second)
		defer cancel()
		return srv.Shutdown(stop)
	case e := <-errs:
		if errors.Is(e, http.ErrServerClosed) {
			return nil
		}
		return e
	}
}
