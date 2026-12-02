package repository

import (
	"context"
	"encoding/json"
	"errors"
	"github.com/Aam-Shaegar/PharmaLab/backend/internal/domain"
	"github.com/Aam-Shaegar/PharmaLab/backend/internal/repository/db"
	"github.com/jackc/pgx/v5"
)

const predictionSelect = `SELECT r.id,r.project_id,r.molecule_id,r.input_smiles,r.created_at,m.canonical_smiles,r.value,
 v.property_id,v.model_key,v.version,r.uncertainty,r.applicability,r.solubility_mol_l,r.warnings,r.target,r.schema_version
 FROM predictions r JOIN molecules m ON m.id=r.molecule_id JOIN model_versions v ON v.id=r.model_version_id JOIN projects p ON p.id=r.project_id`

type scanner interface{ Scan(...any) error }

func readPrediction(row scanner) (domain.Prediction, error) {
	var r domain.Prediction
	e := row.Scan(&r.ID, &r.ProjectID, &r.MoleculeID, &r.Input, &r.CreatedAt, &r.Canonical, &r.Value, &r.Property, &r.Model.ID, &r.Model.Version, &r.Interval, &r.Applicability, &r.MolL, &r.Warnings, &r.Target, &r.Schema)
	return r, translate(e)
}
func (s *Store) Prediction(ctx context.Context, owner, id string) (domain.Prediction, error) {
	return readPrediction(s.Pool.QueryRow(ctx, predictionSelect+" WHERE r.id=$1 AND p.owner_id=$2", id, owner))
}
func (s *Store) Replayed(ctx context.Context, owner, project, key, hash string) (*domain.Prediction, error) {
	if key == "" {
		return nil, nil
	}
	var id, stored string
	e := s.Pool.QueryRow(ctx, "SELECT r.id,r.request_hash FROM predictions r JOIN projects p ON p.id=r.project_id WHERE r.project_id=$1 AND p.owner_id=$2 AND r.idempotency_key=$3", project, owner, key).Scan(&id, &stored)
	if errors.Is(e, pgx.ErrNoRows) {
		return nil, nil
	}
	if e != nil {
		return nil, e
	}
	if stored != hash {
		return nil, domain.ErrConflict
	}
	r, e := s.Prediction(ctx, owner, id)
	return &r, e
}
func insertPrediction(ctx context.Context, tx pgx.Tx, project, modelID, smiles, key, hash string, result domain.Result) (string, error) {
	metadata := []byte("{}")
	if len(result.Descriptors) > 0 {
		var err error
		metadata, err = json.Marshal(map[string]any{"descriptors": result.Descriptors})
		if err != nil {
			return "", err
		}
	}
	mol, e := db.New(tx).SaveMolecule(ctx, db.SaveMoleculeParams{ProjectID: UUID(project), CanonicalSmiles: result.Canonical, Metadata: metadata})
	if e != nil {
		return "", e
	}
	var id string
	e = tx.QueryRow(ctx, `INSERT INTO predictions(project_id,molecule_id,model_version_id,input_smiles,value,uncertainty,applicability,target,schema_version,solubility_mol_l,warnings,idempotency_key,request_hash)
 VALUES($1,$2,$3,$4,$5,$6,$7,$8,$9,$10,$11,NULLIF($12,''),NULLIF($13,'')) RETURNING id`, project, mol, modelID, smiles, result.Value, result.Interval, result.Applicability, result.Target, result.Schema, result.MolL, result.Warnings, key, hash).Scan(&id)
	return id, e
}
func (s *Store) SavePrediction(ctx context.Context, owner, project, modelID, smiles, key, hash string, r domain.Result) (domain.Prediction, error) {
	var id string
	e := s.Transaction(ctx, func(tx pgx.Tx) error {
		var archived bool
		e := tx.QueryRow(ctx, "SELECT archived_at IS NOT NULL FROM projects WHERE id=$1 AND owner_id=$2 FOR SHARE", project, owner).Scan(&archived)
		if e != nil {
			return e
		}
		if archived {
			return domain.ErrConflict
		}
		id, e = insertPrediction(ctx, tx, project, modelID, smiles, key, hash, r)
		return e
	})
	if errors.Is(e, domain.ErrConflict) && key != "" {
		p, re := s.Replayed(ctx, owner, project, key, hash)
		if re != nil {
			return domain.Prediction{}, re
		}
		if p != nil {
			return *p, nil
		}
	}
	if e != nil {
		return domain.Prediction{}, e
	}
	return s.Prediction(ctx, owner, id)
}
