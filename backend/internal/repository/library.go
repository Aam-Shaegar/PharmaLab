package repository

import (
	"context"
	"encoding/base64"
	"encoding/json"
	"fmt"
	"github.com/Aam-Shaegar/PharmaLab/backend/internal/domain"
	"github.com/google/uuid"
	"github.com/jackc/pgx/v5"
	"time"
)

type Cursor struct {
	Time time.Time
	ID   string
	Key  string
}

func (c Cursor) Encode() string {
	b, _ := json.Marshal(c)
	return base64.RawURLEncoding.EncodeToString(b)
}
func DecodeCursor(raw string) (Cursor, error) {
	if raw == "" {
		return Cursor{Time: time.Date(9999, 1, 1, 0, 0, 0, 0, time.UTC), ID: "ffffffff-ffff-ffff-ffff-ffffffffffff"}, nil
	}
	var v Cursor
	b, e := base64.RawURLEncoding.DecodeString(raw)
	if e != nil || len(b) > 1024 || json.Unmarshal(b, &v) != nil || uuid.Validate(v.ID) != nil || v.Time.IsZero() {
		return v, domain.ErrBadRequest
	}
	return v, nil
}
func (s *Store) Projects(ctx context.Context, owner string, c Cursor, limit int) ([]domain.Project, error) {
	rows, e := s.Pool.Query(ctx, "SELECT id,name,description,created_at,archived_at FROM projects WHERE owner_id=$1 AND (created_at,id)<($2,$3) ORDER BY created_at DESC,id DESC LIMIT $4", owner, c.Time, c.ID, limit)
	if e != nil {
		return nil, e
	}
	defer rows.Close()
	return pgx.CollectRows(rows, func(row pgx.CollectableRow) (domain.Project, error) {
		var p domain.Project
		e := row.Scan(&p.ID, &p.Name, &p.Description, &p.CreatedAt, &p.ArchivedAt)
		return p, e
	})
}
func (s *Store) ChangeProject(ctx context.Context, owner, id string, name, description *string, archive bool) (domain.Project, error) {
	tag, e := s.Pool.Exec(ctx, "UPDATE projects SET name=coalesce($3,name),description=coalesce($4,description),archived_at=CASE WHEN $5 THEN coalesce(archived_at,now()) ELSE archived_at END WHERE id=$1 AND owner_id=$2", id, owner, name, description, archive)
	if e != nil {
		return domain.Project{}, translate(e)
	}
	if tag.RowsAffected() != 1 {
		return domain.Project{}, domain.ErrMissing
	}
	return s.Project(ctx, owner, id)
}

type HistoryFilter struct {
	Molecule, Property, Model, Version string
	From, To                           *time.Time
}

func (s *Store) History(ctx context.Context, owner, project string, f HistoryFilter, c Cursor, limit int) ([]domain.Prediction, error) {
	rows, e := s.Pool.Query(ctx, predictionSelect+" WHERE p.owner_id=$1 AND r.project_id=$2 AND (r.created_at,r.id)<($3,$4) AND ($6::uuid IS NULL OR r.molecule_id=$6) AND ($7='' OR v.property_id=$7) AND ($8='' OR v.model_key=$8) AND ($9='' OR v.version=$9) AND ($10::timestamptz IS NULL OR r.created_at>=$10) AND ($11::timestamptz IS NULL OR r.created_at<$11) ORDER BY r.created_at DESC,r.id DESC LIMIT $5", owner, project, c.Time, c.ID, limit, UUID(f.Molecule), f.Property, f.Model, f.Version, f.From, f.To)
	if e != nil {
		return nil, e
	}
	defer rows.Close()
	out := []domain.Prediction{}
	for rows.Next() {
		v, e := readPrediction(rows)
		if e != nil {
			return nil, e
		}
		out = append(out, v)
	}
	return out, rows.Err()
}
func (s *Store) SaveInspected(ctx context.Context, owner, project string, name *string, info domain.Inspection) (domain.Molecule, error) {
	var id string
	e := s.Transaction(ctx, func(tx pgx.Tx) error {
		var archived bool
		e := tx.QueryRow(ctx, "SELECT archived_at IS NOT NULL FROM projects WHERE owner_id=$1 AND id=$2 FOR SHARE", owner, project).Scan(&archived)
		if e != nil {
			return e
		}
		if archived {
			return domain.ErrConflict
		}
		metadata := map[string]any{"descriptors": info.Descriptors}
		if name != nil {
			metadata["name"] = *name
		}
		return tx.QueryRow(ctx, "INSERT INTO molecules(project_id,canonical_smiles,metadata) VALUES($1,$2,$3) ON CONFLICT(project_id,canonical_smiles) DO UPDATE SET metadata=molecules.metadata||EXCLUDED.metadata RETURNING id", project, info.Canonical, metadata).Scan(&id)
	})
	if e != nil {
		return domain.Molecule{}, e
	}
	return s.Molecule(ctx, owner, id)
}

const moleculeFrom = ` FROM molecules m JOIN projects p ON m.project_id=p.id
 LEFT JOIN LATERAL(SELECT r.value,jsonb_build_object('id',r.id,'project_id',r.project_id,'molecule_id',r.molecule_id,'input_smiles',r.input_smiles,'created_at',r.created_at,'canonical_smiles',m.canonical_smiles,'prediction',r.value,'property_id',v.property_id,'model',jsonb_build_object('model_id',v.model_key,'version',v.version),'interval',r.uncertainty,'applicability',r.applicability,'solubility_mol_l',r.solubility_mol_l,'warnings',r.warnings,'target',r.target,'feature_schema_version',r.schema_version) AS result FROM predictions r JOIN model_versions v ON v.id=r.model_version_id WHERE r.molecule_id=m.id ORDER BY r.created_at DESC,r.id DESC LIMIT 1) last ON true`
const moleculeFields = `m.id,m.project_id,m.canonical_smiles,m.created_at,m.metadata,coalesce(m.metadata->>'name',''),coalesce(m.metadata->'descriptors','{}'),last.result`

func scanMolecule(row scanner) (domain.Molecule, string, error) {
	var m domain.Molecule
	var key string
	e := row.Scan(&m.ID, &m.ProjectID, &m.Canonical, &m.CreatedAt, &m.Metadata, &m.Name, &m.Descriptors, &m.Latest, &key)
	return m, key, translate(e)
}
func (s *Store) Molecule(ctx context.Context, owner, id string) (domain.Molecule, error) {
	v, _, e := scanMolecule(s.Pool.QueryRow(ctx, "SELECT "+moleculeFields+",''"+moleculeFrom+" WHERE m.id=$1 AND p.owner_id=$2", id, owner))
	return v, e
}
func (s *Store) Molecules(ctx context.Context, owner, project, search, sortBy, order string, c Cursor, first bool, limit int) (domain.Page[domain.Molecule], error) {
	out := domain.Page[domain.Molecule]{Items: []domain.Molecule{}}
	type choice struct{ expr, cast string }
	choices := map[string]choice{"created_at": {"m.created_at", "timestamptz"}, "name": {"lower(coalesce(m.metadata->>'name',''))", "text"}, "prediction": {"coalesce(last.value,'-Infinity'::float8)", "float8"}}
	k, ok := choices[sortBy]
	if !ok {
		return out, domain.ErrBadRequest
	}
	dir, op := "DESC", "<"
	if order == "asc" {
		dir, op = "ASC", ">"
	} else if order != "desc" {
		return out, domain.ErrBadRequest
	}
	query := "SELECT " + moleculeFields + "," + k.expr + "::text" + moleculeFrom + " WHERE p.owner_id=$1 AND m.project_id=$2 AND ($3='' OR strpos(lower(coalesce(m.metadata->>'name','')),lower($3))>0 OR strpos(m.canonical_smiles,$3)>0)"
	args := []any{owner, project, search, limit + 1}
	if !first {
		query += fmt.Sprintf(" AND (%s,m.id) %s ($5::%s,$6::uuid)", k.expr, op, k.cast)
		args = append(args, c.Key, c.ID)
	}
	query += " ORDER BY " + k.expr + " " + dir + ",m.id " + dir + " LIMIT $4"
	rows, e := s.Pool.Query(ctx, query, args...)
	if e != nil {
		return out, translate(e)
	}
	defer rows.Close()
	var prev Cursor
	for rows.Next() {
		m, key, e := scanMolecule(rows)
		if e != nil {
			return out, e
		}
		if len(out.Items) == limit {
			next := prev.Encode()
			out.Next = &next
			break
		}
		out.Items = append(out.Items, m)
		prev = Cursor{m.CreatedAt, m.ID, key}
	}
	return out, rows.Err()
}
func (s *Store) Models(ctx context.Context, key string) ([]domain.Model, error) {
	rows, e := s.Pool.Query(ctx, "SELECT details,status FROM model_versions WHERE ($1='' OR model_key=$1) ORDER BY property_id,model_key,version", key)
	if e != nil {
		return nil, e
	}
	defer rows.Close()
	out := []domain.Model{}
	for rows.Next() {
		var m domain.Model
		var state string
		if e = rows.Scan(&m, &state); e != nil {
			return nil, e
		}
		m.State = state
		out = append(out, m)
	}
	return out, rows.Err()
}
func (s *Store) Activate(ctx context.Context, actor string, m domain.Model) error {
	return s.Transaction(ctx, func(tx pgx.Tx) error {
		if _, e := tx.Exec(ctx, "SELECT pg_advisory_xact_lock(14001)"); e != nil {
			return e
		}
		var role string
		if e := tx.QueryRow(ctx, "SELECT role FROM users WHERE id=$1 AND disabled_at IS NULL FOR SHARE", actor).Scan(&role); e != nil {
			return e
		}
		if role != "admin" {
			return domain.ErrDenied
		}
		var id string
		if e := tx.QueryRow(ctx, "SELECT id FROM model_versions WHERE model_key=$1 AND version=$2 AND manifest_hash=$3 AND property_id=$4 AND status IN ('ACTIVE','AVAILABLE')", m.Ref.ID, m.Ref.Version, m.Hash, m.Property).Scan(&id); e != nil {
			return e
		}
		if _, e := tx.Exec(ctx, "UPDATE model_versions SET status='AVAILABLE' WHERE property_id=$1 AND status='ACTIVE'", m.Property); e != nil {
			return e
		}
		if _, e := tx.Exec(ctx, "UPDATE model_versions SET status='ACTIVE' WHERE id=$1", id); e != nil {
			return e
		}
		_, e := tx.Exec(ctx, "INSERT INTO audit_events(actor_id,action,resource_id) VALUES($1,'model_activated',$2)", actor, id)
		return e
	})
}
func (s *Store) Explanations(ctx context.Context, owner, id string) ([]domain.Explanation, error) {
	if _, e := s.Prediction(ctx, owner, id); e != nil {
		return nil, e
	}
	rows, e := s.Pool.Query(ctx, "SELECT e.result FROM explanations e JOIN predictions r ON r.id=e.prediction_id JOIN projects p ON p.id=r.project_id WHERE p.owner_id=$1 AND r.id=$2 ORDER BY e.created_at,e.id", owner, id)
	if e != nil {
		return nil, e
	}
	defer rows.Close()
	return pgx.CollectRows(rows, pgx.RowTo[domain.Explanation])
}
