package domain

import (
	"context"
	"errors"
	"time"
)

var (
	ErrMissing     = errors.New("resource not found")
	ErrConflict    = errors.New("conflict")
	ErrBadRequest  = errors.New("invalid request")
	ErrCredentials = errors.New("invalid credentials")
	ErrDenied      = errors.New("access denied")
	ErrQuota       = errors.New("quota exceeded")
	ErrUnavailable = errors.New("inference unavailable")
	ErrStructure   = errors.New("invalid molecular structure")
	ErrTimeout     = errors.New("deadline exceeded")
	ErrUnsupported = errors.New("operation unavailable for this release")
	ErrTooLarge    = errors.New("input exceeds limit")
)

type RequestID struct{}

func Trace(ctx context.Context) string { id, _ := ctx.Value(RequestID{}).(string); return id }

type User struct {
	ID    string `json:"id"`
	Email string `json:"email"`
	Role  string `json:"role"`
}
type Session struct {
	User User   `json:"user"`
	CSRF string `json:"csrf_token"`
}
type Project struct {
	ID          string     `json:"id"`
	Name        string     `json:"name"`
	Description string     `json:"description"`
	CreatedAt   time.Time  `json:"created_at"`
	ArchivedAt  *time.Time `json:"archived_at"`
}
type ModelRef struct {
	ID      string `json:"model_id"`
	Version string `json:"version"`
}
type Model struct {
	Algorithm      string             `json:"algorithm"`
	Representation string             `json:"representation"`
	ArtifactSize   uint64             `json:"artifact_size_bytes"`
	TrainedAt      *string            `json:"trained_at"`
	Ref            ModelRef           `json:"model"`
	Property       string             `json:"property_id"`
	State          string             `json:"state"`
	Capabilities   map[string]bool    `json:"capabilities"`
	Evaluation     map[string]float64 `json:"evaluation"`
	Schema         string             `json:"feature_schema_version"`
	Runtime        string             `json:"runtime"`
	Card           string             `json:"model_card"`
	Hash           string             `json:"manifest_hash"`
}
type Interval struct {
	Lower      float64 `json:"lower"`
	Upper      float64 `json:"upper"`
	Coverage   float64 `json:"nominal_coverage"`
	Method     string  `json:"method"`
	Guaranteed bool    `json:"guaranteed_coverage"`
}
type Applicability struct {
	Max      float64 `json:"max_similarity"`
	Mean     float64 `json:"mean_top5_similarity"`
	Category string  `json:"category"`
}
type PredictInput struct {
	Smiles      string    `json:"smiles"`
	Property    string    `json:"property_id"`
	Model       *ModelRef `json:"model"`
	Uncertainty bool      `json:"include_uncertainty"`
	Similarity  bool      `json:"include_similarity"`
}
type Result struct {
	Descriptors   map[string]float64 `json:"-"`
	Canonical     string             `json:"canonical_smiles"`
	Value         float64            `json:"prediction"`
	Model         ModelRef           `json:"model"`
	Property      string             `json:"property_id"`
	Target        string             `json:"target"`
	Schema        string             `json:"feature_schema_version"`
	Interval      *Interval          `json:"interval"`
	Applicability *Applicability     `json:"applicability"`
	MolL          *float64           `json:"solubility_mol_l"`
	Warnings      []string           `json:"warnings"`
}
type Prediction struct {
	Result
	ID         string    `json:"id"`
	ProjectID  string    `json:"project_id"`
	MoleculeID string    `json:"molecule_id"`
	Input      string    `json:"input_smiles"`
	CreatedAt  time.Time `json:"created_at"`
}
type ModelRecord struct {
	ID string
	Model
}
type Page[T any] struct {
	Items []T     `json:"items"`
	Next  *string `json:"next_cursor"`
}

type ItemInput struct {
	ID     string
	Smiles string
}
type JobItem struct {
	ID      string
	Ordinal int
	InputID string
	Smiles  string
}
type Outcome struct {
	ItemID string
	Result *Result
	Error  string
}
type Job struct {
	ID        string    `json:"id"`
	ProjectID string    `json:"project_id"`
	Status    string    `json:"status"`
	Kind      string    `json:"kind"`
	Model     ModelRef  `json:"model"`
	Total     int       `json:"total"`
	Succeeded int       `json:"succeeded"`
	Failed    int       `json:"failed"`
	Cancelled int       `json:"cancelled"`
	Progress  float64   `json:"progress"`
	CreatedAt time.Time `json:"created_at"`
}
type Lease struct {
	ID, ProjectID, ModelID, Property, Kind string
	Ref                                    ModelRef
	Epoch                                  int64
	Attempts                               int
	SourcePrediction                       *string
}
type JobResult struct {
	InputID    string   `json:"input_id"`
	Input      string   `json:"input_smiles"`
	Canonical  string   `json:"canonical_smiles"`
	Status     string   `json:"status"`
	Property   string   `json:"property_id"`
	Value      *float64 `json:"predicted_logs"`
	Lower      *float64 `json:"lower_interval"`
	Upper      *float64 `json:"upper_interval"`
	Similarity *float64 `json:"max_similarity"`
	ModelID    string   `json:"model_id"`
	Version    string   `json:"model_version"`
	Error      string   `json:"error_code"`
}
type Inspection struct {
	Canonical     string             `json:"canonical_smiles"`
	Formula       string             `json:"formula"`
	AtomCount     uint32             `json:"atom_count"`
	FragmentCount uint32             `json:"fragment_count"`
	Charge        int32              `json:"formal_charge"`
	Descriptors   map[string]float64 `json:"descriptors"`
	SVG           string             `json:"structure_svg"`
	PNG           []byte             `json:"structure_png"`
}
type Neighbor struct {
	RowID      int64   `json:"row_id"`
	Smiles     string  `json:"smiles"`
	Similarity float64 `json:"similarity"`
	Measured   float64 `json:"measured_logs"`
}
type Similarity struct {
	Neighbors     []Neighbor    `json:"neighbors"`
	Applicability Applicability `json:"applicability"`
}
type Contribution struct {
	Feature string  `json:"feature"`
	Value   float64 `json:"value"`
}
type Explanation struct {
	Method         string         `json:"method"`
	Contributions  []Contribution `json:"contributions"`
	Interpretation string         `json:"interpretation"`
}
type Molecule struct {
	ID          string             `json:"id"`
	ProjectID   string             `json:"project_id"`
	Canonical   string             `json:"canonical_smiles"`
	CreatedAt   time.Time          `json:"created_at"`
	Metadata    map[string]any     `json:"metadata"`
	Name        string             `json:"name"`
	Descriptors map[string]float64 `json:"descriptors"`
	Latest      *Prediction        `json:"latest_prediction"`
}
