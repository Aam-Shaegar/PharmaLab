package main

import (
	"context"
	"github.com/Aam-Shaegar/PharmaLab/backend/internal/app"
	"github.com/Aam-Shaegar/PharmaLab/backend/internal/config"
	"log"
	"os"
	"os/signal"
	"syscall"
)

func main() {
	ctx, cancel := signal.NotifyContext(context.Background(), os.Interrupt, syscall.SIGTERM)
	defer cancel()
	c, e := config.Load()
	if e != nil {
		log.Fatal(e)
	}
	if e = app.Run(ctx, c); e != nil {
		log.Fatal(e)
	}
}
