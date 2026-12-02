package inference

import (
	"context"
	pb "github.com/Aam-Shaegar/PharmaLab/backend/gen/pharmalab/v1"
	"github.com/Aam-Shaegar/PharmaLab/backend/internal/config"
	"github.com/Aam-Shaegar/PharmaLab/backend/internal/domain"
	"github.com/Aam-Shaegar/PharmaLab/backend/internal/observability"
	"google.golang.org/grpc"
	"google.golang.org/grpc/codes"
	"google.golang.org/grpc/credentials/insecure"
	"google.golang.org/grpc/status"
	"math"
	"strings"
	"time"
)

type Client struct {
	conn   *grpc.ClientConn
	rpc    pb.MolecularInferenceClient
	Config config.Config
}

func New(c config.Config) (*Client, error) {
	conn, e := grpc.NewClient(c.ML, grpc.WithTransportCredentials(insecure.NewCredentials()), grpc.WithUnaryInterceptor(func(ctx context.Context, method string, req, reply any, cc *grpc.ClientConn, invoke grpc.UnaryInvoker, opts ...grpc.CallOption) error {
		defer observability.GRPC.Observe(time.Now())
		return invoke(ctx, method, req, reply, cc, opts...)
	}))
	if e != nil {
		return nil, e
	}
	return &Client{conn, pb.NewMolecularInferenceClient(conn), c}, nil
}
func (c *Client) Close() error { return c.conn.Close() }
func remote(e error) error {
	switch status.Code(e) {
	case codes.OK:
		return nil
	case codes.InvalidArgument:
		return domain.ErrStructure
	case codes.Unimplemented, codes.FailedPrecondition:
		return domain.ErrUnsupported
	case codes.NotFound:
		return domain.ErrMissing
	case codes.DeadlineExceeded:
		return domain.ErrTimeout
	case codes.ResourceExhausted:
		return domain.ErrQuota
	case codes.Canceled:
		return context.Canceled
	default:
		return domain.ErrUnavailable
	}
}
func model(m *domain.ModelRef) *pb.ModelRef {
	if m == nil {
		return nil
	}
	return &pb.ModelRef{ModelId: m.ID, Version: m.Version}
}
func ref(m *pb.ModelRef) domain.ModelRef {
	return domain.ModelRef{ID: m.GetModelId(), Version: m.GetVersion()}
}
func result(x *pb.PredictResponse, in domain.PredictInput) (domain.Result, error) {
	r := domain.Result{Descriptors: x.Descriptors, Canonical: x.GetCanonicalSmiles(), Value: x.GetPrediction(), Property: x.GetPropertyId(), Model: ref(x.GetModel()), Schema: x.GetFeatureSchemaVersion(), Target: x.GetTarget(), MolL: x.SolubilityMolL, Warnings: append([]string{}, x.GetWarnings()...)}
	if r.Canonical == "" || r.Schema == "" || r.Target == "" || r.Property != in.Property || in.Model == nil || r.Model != *in.Model || !finite(r.Value) {
		return domain.Result{}, domain.ErrUnavailable
	}
	if i := x.GetInterval(); i != nil {
		if !finite(i.Lower) || !finite(i.Upper) || i.Upper < i.Lower || !(i.NominalCoverage > 0 && i.NominalCoverage < 1) {
			return r, domain.ErrUnavailable
		}
		r.Interval = &domain.Interval{Lower: i.Lower, Upper: i.Upper, Coverage: i.NominalCoverage, Method: i.Method, Guaranteed: i.GuaranteedCoverage}
	}
	if a := x.GetApplicability(); a != nil {
		if !(a.MaxSimilarity >= 0 && a.MaxSimilarity <= 1 && a.MeanTop5Similarity >= 0 && a.MeanTop5Similarity <= a.MaxSimilarity+1e-8) {
			return r, domain.ErrUnavailable
		}
		r.Applicability = &domain.Applicability{Max: a.MaxSimilarity, Mean: a.MeanTop5Similarity, Category: a.Category}
	}
	if r.MolL != nil && (!finite(*r.MolL) || *r.MolL < 0) {
		return r, domain.ErrUnavailable
	}
	return r, nil
}
func finite(n float64) bool { return !math.IsNaN(n) && !math.IsInf(n, 0) }
func (c *Client) Predict(ctx context.Context, in domain.PredictInput) (domain.Result, error) {
	ctx, cancel := context.WithTimeout(ctx, c.Config.PredictTimeout)
	defer cancel()
	x, e := c.rpc.Predict(ctx, &pb.PredictRequest{RequestId: domain.Trace(ctx), Smiles: in.Smiles, PropertyId: in.Property, Model: model(in.Model), IncludeUncertainty: in.Uncertainty, IncludeSimilarity: in.Similarity})
	if e != nil {
		return domain.Result{}, remote(e)
	}
	if x.RequestId != domain.Trace(ctx) {
		return domain.Result{}, domain.ErrUnavailable
	}
	return result(x, in)
}
func (c *Client) Models(ctx context.Context) ([]domain.Model, error) {
	ctx, cancel := context.WithTimeout(ctx, 5*time.Second)
	defer cancel()
	x, e := c.rpc.ListModels(ctx, &pb.ListModelsRequest{})
	if e != nil {
		return nil, remote(e)
	}
	out := make([]domain.Model, 0, len(x.Models))
	for _, m := range x.Models {
		if m.Model.GetModelId() == "" || m.Model.GetVersion() == "" || len(m.ManifestHash) != 64 {
			return nil, domain.ErrUnavailable
		}
		out = append(out, domain.Model{Algorithm: m.Algorithm, Representation: m.Representation, ArtifactSize: m.ArtifactSizeBytes, TrainedAt: m.TrainedAt, Ref: ref(m.Model), Property: m.PropertyId, State: strings.ToUpper(m.State), Schema: m.FeatureSchemaVersion, Runtime: m.Runtime, Card: m.ModelCard, Hash: m.ManifestHash, Capabilities: m.Capabilities, Evaluation: m.Evaluation})
	}
	return out, nil
}
