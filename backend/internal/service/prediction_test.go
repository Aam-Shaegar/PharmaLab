package service

import (
	"context"
	"errors"
	"github.com/Aam-Shaegar/PharmaLab/backend/internal/domain"
	"strings"
	"testing"
	"time"
)

type storeStub struct {
	project domain.Project
	denied  bool
	prior   *domain.Prediction
	model   domain.ModelRecord
	saves   int
}

func (s *storeStub) Project(context.Context, string, string) (domain.Project, error) {
	if s.denied {
		return s.project, domain.ErrMissing
	}
	return s.project, nil
}
func (s *storeStub) Resolve(context.Context, string, *domain.ModelRef) (domain.ModelRecord, error) {
	return s.model, nil
}
func (s *storeStub) Replayed(context.Context, string, string, string, string) (*domain.Prediction, error) {
	return s.prior, nil
}
func (s *storeStub) SyncModels(context.Context, []domain.Model) error { return nil }
func (s *storeStub) SavePrediction(_ context.Context, _, _, _, _, _, _ string, r domain.Result) (domain.Prediction, error) {
	s.saves++
	return domain.Prediction{Result: r}, nil
}

type engineStub struct {
	ref *domain.ModelRef
	e   error
}

func (s *engineStub) Predict(_ context.Context, in domain.PredictInput) (domain.Result, error) {
	s.ref = in.Model
	return domain.Result{Model: *in.Model}, s.e
}
func (s *engineStub) Models(context.Context) ([]domain.Model, error) { return nil, nil }
func TestPredictionAuthorizationAndReplay(t *testing.T) {
	now := time.Now()
	for _, tc := range []struct {
		name  string
		store storeStub
		err   error
	}{{"foreign", storeStub{denied: true}, domain.ErrMissing}, {"archived", storeStub{project: domain.Project{ArchivedAt: &now}}, domain.ErrConflict}, {"replay", storeStub{prior: &domain.Prediction{ID: "existing"}}, nil}} {
		t.Run(tc.name, func(t *testing.T) {
			ml := engineStub{}
			svc := Predictions{&tc.store, &ml}
			p, e := svc.Run(context.Background(), "u", "p", "k", domain.PredictInput{Smiles: "CCO", Property: "aqueous_solubility"})
			if !errors.Is(e, tc.err) || ml.ref != nil || tc.store.saves != 0 {
				t.Fatal(e)
			}
			if tc.name == "replay" && p.ID != "existing" {
				t.Fatal(p)
			}
		})
	}
}
func TestPredictionPinsModelAndPropagatesOutage(t *testing.T) {
	ref := domain.ModelRef{ID: "release", Version: "1"}
	store := storeStub{model: domain.ModelRecord{Model: domain.Model{Ref: ref}}}
	ml := engineStub{e: domain.ErrUnavailable}
	svc := Predictions{&store, &ml}
	_, e := svc.Run(context.Background(), "u", "p", "", domain.PredictInput{Smiles: "CCO", Property: "aqueous_solubility"})
	if !errors.Is(e, domain.ErrUnavailable) || ml.ref == nil || *ml.ref != ref || store.saves != 0 {
		t.Fatal("unpinned or persisted failure")
	}
	ml.e = nil
	_, e = svc.Run(context.Background(), "u", "p", "", domain.PredictInput{Smiles: "CCO", Property: "aqueous_solubility"})
	if e != nil || store.saves != 1 {
		t.Fatal(e)
	}
}
func TestCSVValidationAndLimits(t *testing.T) {
	for _, s := range []string{"id\na", "smiles,smiles\nC,C", "smiles\nC,C", "smiles\n\xff", "id,smiles\n\"unterminated", "smiles\n"} {
		if _, e := ParseCSV(strings.NewReader(s), 256, 3); !errors.Is(e, domain.ErrBadRequest) {
			t.Fatal(s, e)
		}
	}
	for _, s := range []string{"id,smiles\na,CCO\nb,CC", "smiles\nCCCCCCCCCCCCCCCCCCCCCCC"} {
		if _, e := ParseCSV(strings.NewReader(s), 20, 1); !errors.Is(e, domain.ErrTooLarge) {
			t.Fatal(e)
		}
	}
	in, e := ParseCSV(strings.NewReader("smiles,id\r\nCCO,\"a,b\"\r\nCCO,id\r\n"), 128, 2)
	if e != nil || len(in) != 2 || in[0].ID != "a,b" || in[1].Smiles != "CCO" {
		t.Fatal(in, e)
	}
}
func TestPasswordHashAndEmail(t *testing.T) {
	s := "a password for a fixture"
	h, e := Password(s)
	if e != nil || !verify(h, s) || verify(h, "wrong") {
		t.Fatal("password verification")
	}
	if _, e = Password("short"); e == nil {
		t.Fatal("weak password accepted")
	}
	email, e := Email("  Jane@Example.COM ")
	if e != nil || email != "jane@example.com" {
		t.Fatal(email, e)
	}
}
func TestSpreadsheetSafeStrings(t *testing.T) {
	for _, s := range []string{"=2+2", " \t@value", "\tX", "+id", "-id"} {
		if SafeText(s) != "'"+s {
			t.Fatal(s)
		}
	}
	if SafeText("CC(=O)O") != "CC(=O)O" {
		t.Fatal("altered SMILES")
	}
}
