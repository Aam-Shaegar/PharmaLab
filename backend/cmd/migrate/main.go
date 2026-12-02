package main

import (
	"context"
	"crypto/sha256"
	"encoding/hex"
	"errors"
	"flag"
	"fmt"
	"github.com/jackc/pgx/v5"
	"log"
	"os"
	"path/filepath"
	"strings"
	"time"
)

func run(ctx context.Context, dir string) error {
	c, e := pgx.Connect(ctx, os.Getenv("DATABASE_URL"))
	if e != nil {
		return errors.New("database unavailable")
	}
	defer c.Close(ctx)
	if _, e = c.Exec(ctx, "SELECT pg_advisory_lock(14000)"); e != nil {
		return e
	}
	if _, e = c.Exec(ctx, "CREATE TABLE IF NOT EXISTS schema_migrations(version text PRIMARY KEY, checksum text NOT NULL, applied_at timestamptz NOT NULL DEFAULT now())"); e != nil {
		return e
	}
	files, e := filepath.Glob(filepath.Join(dir, "*.up.sql"))
	if e != nil || len(files) == 0 {
		return fmt.Errorf("no migrations in %s", dir)
	}
	for _, file := range files {
		version := strings.TrimSuffix(filepath.Base(file), ".up.sql")
		data, e := os.ReadFile(file)
		if e != nil {
			return e
		}
		sum := sha256.Sum256(data)
		hash := hex.EncodeToString(sum[:])
		var old string
		e = c.QueryRow(ctx, "SELECT checksum FROM schema_migrations WHERE version=$1", version).Scan(&old)
		if e == nil {
			if old != hash {
				return fmt.Errorf("checksum mismatch: %s", version)
			}
			continue
		}
		if !errors.Is(e, pgx.ErrNoRows) {
			return e
		}
		e = pgx.BeginFunc(ctx, c, func(tx pgx.Tx) error {
			if _, e := tx.Exec(ctx, string(data)); e != nil {
				return e
			}
			_, e := tx.Exec(ctx, "INSERT INTO schema_migrations(version,checksum) VALUES($1,$2)", version, hash)
			return e
		})
		if e != nil {
			return fmt.Errorf("migration %s: %w", version, e)
		}
		fmt.Println(version)
	}
	return nil
}
func main() {
	dir := flag.String("dir", "migrations", "migration directory")
	flag.Parse()
	ctx, cancel := context.WithTimeout(context.Background(), 2*time.Minute)
	defer cancel()
	if e := run(ctx, *dir); e != nil {
		log.Fatal(e)
	}
}
