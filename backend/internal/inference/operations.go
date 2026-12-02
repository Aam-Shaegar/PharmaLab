package inference

import (
	"context"
	pb "github.com/Aam-Shaegar/PharmaLab/backend/gen/pharmalab/v1"
	"github.com/Aam-Shaegar/PharmaLab/backend/internal/domain"
	"time"
)

func (c *Client) Inspect(ctx context.Context, smiles string) (domain.Inspection, error) {
	ctx, cancel := context.WithTimeout(ctx, 5*time.Second)
	defer cancel()
	x, e := c.rpc.InspectMolecule(ctx, &pb.InspectRequest{RequestId: domain.Trace(ctx), Smiles: smiles})
	if e != nil {
		return domain.Inspection{}, remote(e)
	}
	return domain.Inspection{Canonical: x.CanonicalSmiles, Formula: x.Formula, AtomCount: x.AtomCount, FragmentCount: x.FragmentCount, Charge: x.FormalCharge, Descriptors: x.Descriptors, SVG: x.StructureSvg, PNG: x.StructurePng}, nil
}
func (c *Client) Similar(ctx context.Context, smiles string, m domain.ModelRef, limit int) (domain.Similarity, error) {
	var r domain.Similarity
	ctx, cancel := context.WithTimeout(ctx, c.Config.PredictTimeout)
	defer cancel()
	x, e := c.rpc.FindSimilar(ctx, &pb.SimilarityRequest{RequestId: domain.Trace(ctx), Smiles: smiles, Model: model(&m), Limit: uint32(limit)})
	if e != nil {
		return r, remote(e)
	}
	r.Neighbors = make([]domain.Neighbor, 0, len(x.Neighbors))
	for _, n := range x.Neighbors {
		r.Neighbors = append(r.Neighbors, domain.Neighbor{RowID: n.RowId, Smiles: n.Smiles, Similarity: n.Similarity, Measured: n.MeasuredLogs})
	}
	if a := x.Applicability; a != nil {
		r.Applicability = domain.Applicability{Max: a.MaxSimilarity, Mean: a.MeanTop5Similarity, Category: a.Category}
	}
	return r, nil
}
func (c *Client) Explain(ctx context.Context, smiles string, m domain.ModelRef) (domain.Explanation, error) {
	var r domain.Explanation
	ctx, cancel := context.WithTimeout(ctx, c.Config.ExplainTimeout)
	defer cancel()
	x, e := c.rpc.Explain(ctx, &pb.ExplainRequest{RequestId: domain.Trace(ctx), Smiles: smiles, Model: model(&m)})
	if e != nil {
		return r, remote(e)
	}
	r.Method = x.Method
	r.Interpretation = x.Interpretation
	r.Contributions = make([]domain.Contribution, 0, len(x.Contributions))
	for _, v := range x.Contributions {
		r.Contributions = append(r.Contributions, domain.Contribution{Feature: v.Feature, Value: v.Value})
	}
	return r, nil
}
func (c *Client) Batch(ctx context.Context, lease domain.Lease, items []domain.JobItem) ([]domain.Outcome, error) {
	ctx, cancel := context.WithTimeout(ctx, c.Config.BatchTimeout)
	defer cancel()
	request := pb.BatchRequest{RequestId: domain.Trace(ctx), PropertyId: lease.Property, Model: model(&lease.Ref), IncludeUncertainty: true, IncludeSimilarity: true}
	out := make([]domain.Outcome, 0, len(items))
	expected := make(map[string]bool, len(items))
	for _, i := range items {
		if len(i.Smiles) > 4096 {
			out = append(out, domain.Outcome{ItemID: i.ID, Error: "INVALID_SMILES"})
			continue
		}
		request.Items = append(request.Items, &pb.BatchItem{ItemId: i.ID, Smiles: i.Smiles})
		expected[i.ID] = true
	}
	if len(request.Items) == 0 {
		return out, nil
	}
	x, e := c.rpc.PredictBatch(ctx, &request)
	if e != nil {
		return nil, remote(e)
	}
	if len(x.Results) != len(request.Items) {
		return nil, domain.ErrUnavailable
	}
	for _, row := range x.Results {
		if !expected[row.ItemId] {
			return nil, domain.ErrUnavailable
		}
		delete(expected, row.ItemId)
		r := domain.Outcome{ItemID: row.ItemId}
		if p := row.GetPrediction(); p != nil {
			v, e := result(p, domain.PredictInput{Property: lease.Property, Model: &lease.Ref})
			if e != nil {
				return nil, e
			}
			r.Result = &v
		} else if f := row.GetError(); f != nil && f.Code != "" {
			r.Error = f.Code
		} else {
			return nil, domain.ErrUnavailable
		}
		out = append(out, r)
	}
	return out, nil
}
