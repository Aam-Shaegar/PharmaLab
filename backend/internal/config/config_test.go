package config

import "testing"

func TestProductionOriginRequiresHTTPS(t *testing.T) {
	t.Setenv("APP_ENV", "production")
	t.Setenv("DATABASE_URL", "postgresql://localhost/pharmalab")
	t.Setenv("PUBLIC_ORIGIN", "http://localhost")
	if _, err := Load(); err == nil {
		t.Fatal("accepted cleartext production origin")
	}
	t.Setenv("PUBLIC_ORIGIN", "https://research.example")
	if _, err := Load(); err != nil {
		t.Fatal(err)
	}
}
