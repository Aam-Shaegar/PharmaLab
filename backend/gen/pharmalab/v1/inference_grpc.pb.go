package pharmalabv1

import (
	context "context"
	grpc "google.golang.org/grpc"
	codes "google.golang.org/grpc/codes"
	status "google.golang.org/grpc/status"
)

const _ = grpc.SupportPackageIsVersion9

const (
	MolecularInference_InspectMolecule_FullMethodName = "/pharmalab.v1.MolecularInference/InspectMolecule"
	MolecularInference_Predict_FullMethodName         = "/pharmalab.v1.MolecularInference/Predict"
	MolecularInference_PredictBatch_FullMethodName    = "/pharmalab.v1.MolecularInference/PredictBatch"
	MolecularInference_FindSimilar_FullMethodName     = "/pharmalab.v1.MolecularInference/FindSimilar"
	MolecularInference_Explain_FullMethodName         = "/pharmalab.v1.MolecularInference/Explain"
	MolecularInference_ListModels_FullMethodName      = "/pharmalab.v1.MolecularInference/ListModels"
)

type MolecularInferenceClient interface {
	InspectMolecule(ctx context.Context, in *InspectRequest, opts ...grpc.CallOption) (*InspectResponse, error)
	Predict(ctx context.Context, in *PredictRequest, opts ...grpc.CallOption) (*PredictResponse, error)
	PredictBatch(ctx context.Context, in *BatchRequest, opts ...grpc.CallOption) (*BatchResponse, error)
	FindSimilar(ctx context.Context, in *SimilarityRequest, opts ...grpc.CallOption) (*SimilarityResponse, error)
	Explain(ctx context.Context, in *ExplainRequest, opts ...grpc.CallOption) (*ExplainResponse, error)
	ListModels(ctx context.Context, in *ListModelsRequest, opts ...grpc.CallOption) (*ListModelsResponse, error)
}

type molecularInferenceClient struct {
	cc grpc.ClientConnInterface
}

func NewMolecularInferenceClient(cc grpc.ClientConnInterface) MolecularInferenceClient {
	return &molecularInferenceClient{cc}
}

func (c *molecularInferenceClient) InspectMolecule(ctx context.Context, in *InspectRequest, opts ...grpc.CallOption) (*InspectResponse, error) {
	cOpts := append([]grpc.CallOption{grpc.StaticMethod()}, opts...)
	out := new(InspectResponse)
	err := c.cc.Invoke(ctx, MolecularInference_InspectMolecule_FullMethodName, in, out, cOpts...)
	if err != nil {
		return nil, err
	}
	return out, nil
}

func (c *molecularInferenceClient) Predict(ctx context.Context, in *PredictRequest, opts ...grpc.CallOption) (*PredictResponse, error) {
	cOpts := append([]grpc.CallOption{grpc.StaticMethod()}, opts...)
	out := new(PredictResponse)
	err := c.cc.Invoke(ctx, MolecularInference_Predict_FullMethodName, in, out, cOpts...)
	if err != nil {
		return nil, err
	}
	return out, nil
}

func (c *molecularInferenceClient) PredictBatch(ctx context.Context, in *BatchRequest, opts ...grpc.CallOption) (*BatchResponse, error) {
	cOpts := append([]grpc.CallOption{grpc.StaticMethod()}, opts...)
	out := new(BatchResponse)
	err := c.cc.Invoke(ctx, MolecularInference_PredictBatch_FullMethodName, in, out, cOpts...)
	if err != nil {
		return nil, err
	}
	return out, nil
}

func (c *molecularInferenceClient) FindSimilar(ctx context.Context, in *SimilarityRequest, opts ...grpc.CallOption) (*SimilarityResponse, error) {
	cOpts := append([]grpc.CallOption{grpc.StaticMethod()}, opts...)
	out := new(SimilarityResponse)
	err := c.cc.Invoke(ctx, MolecularInference_FindSimilar_FullMethodName, in, out, cOpts...)
	if err != nil {
		return nil, err
	}
	return out, nil
}

func (c *molecularInferenceClient) Explain(ctx context.Context, in *ExplainRequest, opts ...grpc.CallOption) (*ExplainResponse, error) {
	cOpts := append([]grpc.CallOption{grpc.StaticMethod()}, opts...)
	out := new(ExplainResponse)
	err := c.cc.Invoke(ctx, MolecularInference_Explain_FullMethodName, in, out, cOpts...)
	if err != nil {
		return nil, err
	}
	return out, nil
}

func (c *molecularInferenceClient) ListModels(ctx context.Context, in *ListModelsRequest, opts ...grpc.CallOption) (*ListModelsResponse, error) {
	cOpts := append([]grpc.CallOption{grpc.StaticMethod()}, opts...)
	out := new(ListModelsResponse)
	err := c.cc.Invoke(ctx, MolecularInference_ListModels_FullMethodName, in, out, cOpts...)
	if err != nil {
		return nil, err
	}
	return out, nil
}

type MolecularInferenceServer interface {
	InspectMolecule(context.Context, *InspectRequest) (*InspectResponse, error)
	Predict(context.Context, *PredictRequest) (*PredictResponse, error)
	PredictBatch(context.Context, *BatchRequest) (*BatchResponse, error)
	FindSimilar(context.Context, *SimilarityRequest) (*SimilarityResponse, error)
	Explain(context.Context, *ExplainRequest) (*ExplainResponse, error)
	ListModels(context.Context, *ListModelsRequest) (*ListModelsResponse, error)
	mustEmbedUnimplementedMolecularInferenceServer()
}

type UnimplementedMolecularInferenceServer struct{}

func (UnimplementedMolecularInferenceServer) InspectMolecule(context.Context, *InspectRequest) (*InspectResponse, error) {
	return nil, status.Errorf(codes.Unimplemented, "method InspectMolecule not implemented")
}
func (UnimplementedMolecularInferenceServer) Predict(context.Context, *PredictRequest) (*PredictResponse, error) {
	return nil, status.Errorf(codes.Unimplemented, "method Predict not implemented")
}
func (UnimplementedMolecularInferenceServer) PredictBatch(context.Context, *BatchRequest) (*BatchResponse, error) {
	return nil, status.Errorf(codes.Unimplemented, "method PredictBatch not implemented")
}
func (UnimplementedMolecularInferenceServer) FindSimilar(context.Context, *SimilarityRequest) (*SimilarityResponse, error) {
	return nil, status.Errorf(codes.Unimplemented, "method FindSimilar not implemented")
}
func (UnimplementedMolecularInferenceServer) Explain(context.Context, *ExplainRequest) (*ExplainResponse, error) {
	return nil, status.Errorf(codes.Unimplemented, "method Explain not implemented")
}
func (UnimplementedMolecularInferenceServer) ListModels(context.Context, *ListModelsRequest) (*ListModelsResponse, error) {
	return nil, status.Errorf(codes.Unimplemented, "method ListModels not implemented")
}
func (UnimplementedMolecularInferenceServer) mustEmbedUnimplementedMolecularInferenceServer() {}
func (UnimplementedMolecularInferenceServer) testEmbeddedByValue()                            {}

type UnsafeMolecularInferenceServer interface {
	mustEmbedUnimplementedMolecularInferenceServer()
}

func RegisterMolecularInferenceServer(s grpc.ServiceRegistrar, srv MolecularInferenceServer) {

	if t, ok := srv.(interface{ testEmbeddedByValue() }); ok {
		t.testEmbeddedByValue()
	}
	s.RegisterService(&MolecularInference_ServiceDesc, srv)
}

func _MolecularInference_InspectMolecule_Handler(srv interface{}, ctx context.Context, dec func(interface{}) error, interceptor grpc.UnaryServerInterceptor) (interface{}, error) {
	in := new(InspectRequest)
	if err := dec(in); err != nil {
		return nil, err
	}
	if interceptor == nil {
		return srv.(MolecularInferenceServer).InspectMolecule(ctx, in)
	}
	info := &grpc.UnaryServerInfo{
		Server:     srv,
		FullMethod: MolecularInference_InspectMolecule_FullMethodName,
	}
	handler := func(ctx context.Context, req interface{}) (interface{}, error) {
		return srv.(MolecularInferenceServer).InspectMolecule(ctx, req.(*InspectRequest))
	}
	return interceptor(ctx, in, info, handler)
}

func _MolecularInference_Predict_Handler(srv interface{}, ctx context.Context, dec func(interface{}) error, interceptor grpc.UnaryServerInterceptor) (interface{}, error) {
	in := new(PredictRequest)
	if err := dec(in); err != nil {
		return nil, err
	}
	if interceptor == nil {
		return srv.(MolecularInferenceServer).Predict(ctx, in)
	}
	info := &grpc.UnaryServerInfo{
		Server:     srv,
		FullMethod: MolecularInference_Predict_FullMethodName,
	}
	handler := func(ctx context.Context, req interface{}) (interface{}, error) {
		return srv.(MolecularInferenceServer).Predict(ctx, req.(*PredictRequest))
	}
	return interceptor(ctx, in, info, handler)
}

func _MolecularInference_PredictBatch_Handler(srv interface{}, ctx context.Context, dec func(interface{}) error, interceptor grpc.UnaryServerInterceptor) (interface{}, error) {
	in := new(BatchRequest)
	if err := dec(in); err != nil {
		return nil, err
	}
	if interceptor == nil {
		return srv.(MolecularInferenceServer).PredictBatch(ctx, in)
	}
	info := &grpc.UnaryServerInfo{
		Server:     srv,
		FullMethod: MolecularInference_PredictBatch_FullMethodName,
	}
	handler := func(ctx context.Context, req interface{}) (interface{}, error) {
		return srv.(MolecularInferenceServer).PredictBatch(ctx, req.(*BatchRequest))
	}
	return interceptor(ctx, in, info, handler)
}

func _MolecularInference_FindSimilar_Handler(srv interface{}, ctx context.Context, dec func(interface{}) error, interceptor grpc.UnaryServerInterceptor) (interface{}, error) {
	in := new(SimilarityRequest)
	if err := dec(in); err != nil {
		return nil, err
	}
	if interceptor == nil {
		return srv.(MolecularInferenceServer).FindSimilar(ctx, in)
	}
	info := &grpc.UnaryServerInfo{
		Server:     srv,
		FullMethod: MolecularInference_FindSimilar_FullMethodName,
	}
	handler := func(ctx context.Context, req interface{}) (interface{}, error) {
		return srv.(MolecularInferenceServer).FindSimilar(ctx, req.(*SimilarityRequest))
	}
	return interceptor(ctx, in, info, handler)
}

func _MolecularInference_Explain_Handler(srv interface{}, ctx context.Context, dec func(interface{}) error, interceptor grpc.UnaryServerInterceptor) (interface{}, error) {
	in := new(ExplainRequest)
	if err := dec(in); err != nil {
		return nil, err
	}
	if interceptor == nil {
		return srv.(MolecularInferenceServer).Explain(ctx, in)
	}
	info := &grpc.UnaryServerInfo{
		Server:     srv,
		FullMethod: MolecularInference_Explain_FullMethodName,
	}
	handler := func(ctx context.Context, req interface{}) (interface{}, error) {
		return srv.(MolecularInferenceServer).Explain(ctx, req.(*ExplainRequest))
	}
	return interceptor(ctx, in, info, handler)
}

func _MolecularInference_ListModels_Handler(srv interface{}, ctx context.Context, dec func(interface{}) error, interceptor grpc.UnaryServerInterceptor) (interface{}, error) {
	in := new(ListModelsRequest)
	if err := dec(in); err != nil {
		return nil, err
	}
	if interceptor == nil {
		return srv.(MolecularInferenceServer).ListModels(ctx, in)
	}
	info := &grpc.UnaryServerInfo{
		Server:     srv,
		FullMethod: MolecularInference_ListModels_FullMethodName,
	}
	handler := func(ctx context.Context, req interface{}) (interface{}, error) {
		return srv.(MolecularInferenceServer).ListModels(ctx, req.(*ListModelsRequest))
	}
	return interceptor(ctx, in, info, handler)
}

var MolecularInference_ServiceDesc = grpc.ServiceDesc{
	ServiceName: "pharmalab.v1.MolecularInference",
	HandlerType: (*MolecularInferenceServer)(nil),
	Methods: []grpc.MethodDesc{
		{
			MethodName: "InspectMolecule",
			Handler:    _MolecularInference_InspectMolecule_Handler,
		},
		{
			MethodName: "Predict",
			Handler:    _MolecularInference_Predict_Handler,
		},
		{
			MethodName: "PredictBatch",
			Handler:    _MolecularInference_PredictBatch_Handler,
		},
		{
			MethodName: "FindSimilar",
			Handler:    _MolecularInference_FindSimilar_Handler,
		},
		{
			MethodName: "Explain",
			Handler:    _MolecularInference_Explain_Handler,
		},
		{
			MethodName: "ListModels",
			Handler:    _MolecularInference_ListModels_Handler,
		},
	},
	Streams:  []grpc.StreamDesc{},
	Metadata: "pharmalab/v1/inference.proto",
}
