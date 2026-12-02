package pharmalabv1

import (
	protoreflect "google.golang.org/protobuf/reflect/protoreflect"
	protoimpl "google.golang.org/protobuf/runtime/protoimpl"
	reflect "reflect"
	sync "sync"
	unsafe "unsafe"
)

const (
	_ = protoimpl.EnforceVersion(20 - protoimpl.MinVersion)

	_ = protoimpl.EnforceVersion(protoimpl.MaxVersion - 20)
)

type ModelRef struct {
	state         protoimpl.MessageState `protogen:"open.v1"`
	ModelId       string                 `protobuf:"bytes,1,opt,name=model_id,json=modelId,proto3" json:"model_id,omitempty"`
	Version       string                 `protobuf:"bytes,2,opt,name=version,proto3" json:"version,omitempty"`
	unknownFields protoimpl.UnknownFields
	sizeCache     protoimpl.SizeCache
}

func (x *ModelRef) Reset() {
	*x = ModelRef{}
	mi := &file_pharmalab_v1_inference_proto_msgTypes[0]
	ms := protoimpl.X.MessageStateOf(protoimpl.Pointer(x))
	ms.StoreMessageInfo(mi)
}

func (x *ModelRef) String() string {
	return protoimpl.X.MessageStringOf(x)
}

func (*ModelRef) ProtoMessage() {}

func (x *ModelRef) ProtoReflect() protoreflect.Message {
	mi := &file_pharmalab_v1_inference_proto_msgTypes[0]
	if x != nil {
		ms := protoimpl.X.MessageStateOf(protoimpl.Pointer(x))
		if ms.LoadMessageInfo() == nil {
			ms.StoreMessageInfo(mi)
		}
		return ms
	}
	return mi.MessageOf(x)
}

func (*ModelRef) Descriptor() ([]byte, []int) {
	return file_pharmalab_v1_inference_proto_rawDescGZIP(), []int{0}
}

func (x *ModelRef) GetModelId() string {
	if x != nil {
		return x.ModelId
	}
	return ""
}

func (x *ModelRef) GetVersion() string {
	if x != nil {
		return x.Version
	}
	return ""
}

type InspectRequest struct {
	state         protoimpl.MessageState `protogen:"open.v1"`
	RequestId     string                 `protobuf:"bytes,1,opt,name=request_id,json=requestId,proto3" json:"request_id,omitempty"`
	Smiles        string                 `protobuf:"bytes,2,opt,name=smiles,proto3" json:"smiles,omitempty"`
	unknownFields protoimpl.UnknownFields
	sizeCache     protoimpl.SizeCache
}

func (x *InspectRequest) Reset() {
	*x = InspectRequest{}
	mi := &file_pharmalab_v1_inference_proto_msgTypes[1]
	ms := protoimpl.X.MessageStateOf(protoimpl.Pointer(x))
	ms.StoreMessageInfo(mi)
}

func (x *InspectRequest) String() string {
	return protoimpl.X.MessageStringOf(x)
}

func (*InspectRequest) ProtoMessage() {}

func (x *InspectRequest) ProtoReflect() protoreflect.Message {
	mi := &file_pharmalab_v1_inference_proto_msgTypes[1]
	if x != nil {
		ms := protoimpl.X.MessageStateOf(protoimpl.Pointer(x))
		if ms.LoadMessageInfo() == nil {
			ms.StoreMessageInfo(mi)
		}
		return ms
	}
	return mi.MessageOf(x)
}

func (*InspectRequest) Descriptor() ([]byte, []int) {
	return file_pharmalab_v1_inference_proto_rawDescGZIP(), []int{1}
}

func (x *InspectRequest) GetRequestId() string {
	if x != nil {
		return x.RequestId
	}
	return ""
}

func (x *InspectRequest) GetSmiles() string {
	if x != nil {
		return x.Smiles
	}
	return ""
}

type InspectResponse struct {
	state           protoimpl.MessageState `protogen:"open.v1"`
	CanonicalSmiles string                 `protobuf:"bytes,1,opt,name=canonical_smiles,json=canonicalSmiles,proto3" json:"canonical_smiles,omitempty"`
	Formula         string                 `protobuf:"bytes,2,opt,name=formula,proto3" json:"formula,omitempty"`
	AtomCount       uint32                 `protobuf:"varint,3,opt,name=atom_count,json=atomCount,proto3" json:"atom_count,omitempty"`
	FragmentCount   uint32                 `protobuf:"varint,4,opt,name=fragment_count,json=fragmentCount,proto3" json:"fragment_count,omitempty"`
	FormalCharge    int32                  `protobuf:"varint,5,opt,name=formal_charge,json=formalCharge,proto3" json:"formal_charge,omitempty"`
	Descriptors     map[string]float64     `protobuf:"bytes,6,rep,name=descriptors,proto3" json:"descriptors,omitempty" protobuf_key:"bytes,1,opt,name=key" protobuf_val:"fixed64,2,opt,name=value"`
	StructureSvg    string                 `protobuf:"bytes,7,opt,name=structure_svg,json=structureSvg,proto3" json:"structure_svg,omitempty"`
	StructurePng    []byte                 `protobuf:"bytes,8,opt,name=structure_png,json=structurePng,proto3" json:"structure_png,omitempty"`
	unknownFields   protoimpl.UnknownFields
	sizeCache       protoimpl.SizeCache
}

func (x *InspectResponse) Reset() {
	*x = InspectResponse{}
	mi := &file_pharmalab_v1_inference_proto_msgTypes[2]
	ms := protoimpl.X.MessageStateOf(protoimpl.Pointer(x))
	ms.StoreMessageInfo(mi)
}

func (x *InspectResponse) String() string {
	return protoimpl.X.MessageStringOf(x)
}

func (*InspectResponse) ProtoMessage() {}

func (x *InspectResponse) ProtoReflect() protoreflect.Message {
	mi := &file_pharmalab_v1_inference_proto_msgTypes[2]
	if x != nil {
		ms := protoimpl.X.MessageStateOf(protoimpl.Pointer(x))
		if ms.LoadMessageInfo() == nil {
			ms.StoreMessageInfo(mi)
		}
		return ms
	}
	return mi.MessageOf(x)
}

func (*InspectResponse) Descriptor() ([]byte, []int) {
	return file_pharmalab_v1_inference_proto_rawDescGZIP(), []int{2}
}

func (x *InspectResponse) GetCanonicalSmiles() string {
	if x != nil {
		return x.CanonicalSmiles
	}
	return ""
}

func (x *InspectResponse) GetFormula() string {
	if x != nil {
		return x.Formula
	}
	return ""
}

func (x *InspectResponse) GetAtomCount() uint32 {
	if x != nil {
		return x.AtomCount
	}
	return 0
}

func (x *InspectResponse) GetFragmentCount() uint32 {
	if x != nil {
		return x.FragmentCount
	}
	return 0
}

func (x *InspectResponse) GetFormalCharge() int32 {
	if x != nil {
		return x.FormalCharge
	}
	return 0
}

func (x *InspectResponse) GetDescriptors() map[string]float64 {
	if x != nil {
		return x.Descriptors
	}
	return nil
}

func (x *InspectResponse) GetStructureSvg() string {
	if x != nil {
		return x.StructureSvg
	}
	return ""
}

func (x *InspectResponse) GetStructurePng() []byte {
	if x != nil {
		return x.StructurePng
	}
	return nil
}

type PredictRequest struct {
	state              protoimpl.MessageState `protogen:"open.v1"`
	RequestId          string                 `protobuf:"bytes,1,opt,name=request_id,json=requestId,proto3" json:"request_id,omitempty"`
	Smiles             string                 `protobuf:"bytes,2,opt,name=smiles,proto3" json:"smiles,omitempty"`
	PropertyId         string                 `protobuf:"bytes,3,opt,name=property_id,json=propertyId,proto3" json:"property_id,omitempty"`
	Model              *ModelRef              `protobuf:"bytes,4,opt,name=model,proto3" json:"model,omitempty"`
	IncludeUncertainty bool                   `protobuf:"varint,5,opt,name=include_uncertainty,json=includeUncertainty,proto3" json:"include_uncertainty,omitempty"`
	IncludeSimilarity  bool                   `protobuf:"varint,6,opt,name=include_similarity,json=includeSimilarity,proto3" json:"include_similarity,omitempty"`
	unknownFields      protoimpl.UnknownFields
	sizeCache          protoimpl.SizeCache
}

func (x *PredictRequest) Reset() {
	*x = PredictRequest{}
	mi := &file_pharmalab_v1_inference_proto_msgTypes[3]
	ms := protoimpl.X.MessageStateOf(protoimpl.Pointer(x))
	ms.StoreMessageInfo(mi)
}

func (x *PredictRequest) String() string {
	return protoimpl.X.MessageStringOf(x)
}

func (*PredictRequest) ProtoMessage() {}

func (x *PredictRequest) ProtoReflect() protoreflect.Message {
	mi := &file_pharmalab_v1_inference_proto_msgTypes[3]
	if x != nil {
		ms := protoimpl.X.MessageStateOf(protoimpl.Pointer(x))
		if ms.LoadMessageInfo() == nil {
			ms.StoreMessageInfo(mi)
		}
		return ms
	}
	return mi.MessageOf(x)
}

func (*PredictRequest) Descriptor() ([]byte, []int) {
	return file_pharmalab_v1_inference_proto_rawDescGZIP(), []int{3}
}

func (x *PredictRequest) GetRequestId() string {
	if x != nil {
		return x.RequestId
	}
	return ""
}

func (x *PredictRequest) GetSmiles() string {
	if x != nil {
		return x.Smiles
	}
	return ""
}

func (x *PredictRequest) GetPropertyId() string {
	if x != nil {
		return x.PropertyId
	}
	return ""
}

func (x *PredictRequest) GetModel() *ModelRef {
	if x != nil {
		return x.Model
	}
	return nil
}

func (x *PredictRequest) GetIncludeUncertainty() bool {
	if x != nil {
		return x.IncludeUncertainty
	}
	return false
}

func (x *PredictRequest) GetIncludeSimilarity() bool {
	if x != nil {
		return x.IncludeSimilarity
	}
	return false
}

type PredictionInterval struct {
	state              protoimpl.MessageState `protogen:"open.v1"`
	Lower              float64                `protobuf:"fixed64,1,opt,name=lower,proto3" json:"lower,omitempty"`
	Upper              float64                `protobuf:"fixed64,2,opt,name=upper,proto3" json:"upper,omitempty"`
	NominalCoverage    float64                `protobuf:"fixed64,3,opt,name=nominal_coverage,json=nominalCoverage,proto3" json:"nominal_coverage,omitempty"`
	Method             string                 `protobuf:"bytes,4,opt,name=method,proto3" json:"method,omitempty"`
	GuaranteedCoverage bool                   `protobuf:"varint,5,opt,name=guaranteed_coverage,json=guaranteedCoverage,proto3" json:"guaranteed_coverage,omitempty"`
	unknownFields      protoimpl.UnknownFields
	sizeCache          protoimpl.SizeCache
}

func (x *PredictionInterval) Reset() {
	*x = PredictionInterval{}
	mi := &file_pharmalab_v1_inference_proto_msgTypes[4]
	ms := protoimpl.X.MessageStateOf(protoimpl.Pointer(x))
	ms.StoreMessageInfo(mi)
}

func (x *PredictionInterval) String() string {
	return protoimpl.X.MessageStringOf(x)
}

func (*PredictionInterval) ProtoMessage() {}

func (x *PredictionInterval) ProtoReflect() protoreflect.Message {
	mi := &file_pharmalab_v1_inference_proto_msgTypes[4]
	if x != nil {
		ms := protoimpl.X.MessageStateOf(protoimpl.Pointer(x))
		if ms.LoadMessageInfo() == nil {
			ms.StoreMessageInfo(mi)
		}
		return ms
	}
	return mi.MessageOf(x)
}

func (*PredictionInterval) Descriptor() ([]byte, []int) {
	return file_pharmalab_v1_inference_proto_rawDescGZIP(), []int{4}
}

func (x *PredictionInterval) GetLower() float64 {
	if x != nil {
		return x.Lower
	}
	return 0
}

func (x *PredictionInterval) GetUpper() float64 {
	if x != nil {
		return x.Upper
	}
	return 0
}

func (x *PredictionInterval) GetNominalCoverage() float64 {
	if x != nil {
		return x.NominalCoverage
	}
	return 0
}

func (x *PredictionInterval) GetMethod() string {
	if x != nil {
		return x.Method
	}
	return ""
}

func (x *PredictionInterval) GetGuaranteedCoverage() bool {
	if x != nil {
		return x.GuaranteedCoverage
	}
	return false
}

type Applicability struct {
	state              protoimpl.MessageState `protogen:"open.v1"`
	MaxSimilarity      float64                `protobuf:"fixed64,1,opt,name=max_similarity,json=maxSimilarity,proto3" json:"max_similarity,omitempty"`
	MeanTop5Similarity float64                `protobuf:"fixed64,2,opt,name=mean_top5_similarity,json=meanTop5Similarity,proto3" json:"mean_top5_similarity,omitempty"`
	Category           string                 `protobuf:"bytes,3,opt,name=category,proto3" json:"category,omitempty"`
	unknownFields      protoimpl.UnknownFields
	sizeCache          protoimpl.SizeCache
}

func (x *Applicability) Reset() {
	*x = Applicability{}
	mi := &file_pharmalab_v1_inference_proto_msgTypes[5]
	ms := protoimpl.X.MessageStateOf(protoimpl.Pointer(x))
	ms.StoreMessageInfo(mi)
}

func (x *Applicability) String() string {
	return protoimpl.X.MessageStringOf(x)
}

func (*Applicability) ProtoMessage() {}

func (x *Applicability) ProtoReflect() protoreflect.Message {
	mi := &file_pharmalab_v1_inference_proto_msgTypes[5]
	if x != nil {
		ms := protoimpl.X.MessageStateOf(protoimpl.Pointer(x))
		if ms.LoadMessageInfo() == nil {
			ms.StoreMessageInfo(mi)
		}
		return ms
	}
	return mi.MessageOf(x)
}

func (*Applicability) Descriptor() ([]byte, []int) {
	return file_pharmalab_v1_inference_proto_rawDescGZIP(), []int{5}
}

func (x *Applicability) GetMaxSimilarity() float64 {
	if x != nil {
		return x.MaxSimilarity
	}
	return 0
}

func (x *Applicability) GetMeanTop5Similarity() float64 {
	if x != nil {
		return x.MeanTop5Similarity
	}
	return 0
}

func (x *Applicability) GetCategory() string {
	if x != nil {
		return x.Category
	}
	return ""
}

type PredictResponse struct {
	state                protoimpl.MessageState `protogen:"open.v1"`
	RequestId            string                 `protobuf:"bytes,1,opt,name=request_id,json=requestId,proto3" json:"request_id,omitempty"`
	CanonicalSmiles      string                 `protobuf:"bytes,2,opt,name=canonical_smiles,json=canonicalSmiles,proto3" json:"canonical_smiles,omitempty"`
	PropertyId           string                 `protobuf:"bytes,3,opt,name=property_id,json=propertyId,proto3" json:"property_id,omitempty"`
	Model                *ModelRef              `protobuf:"bytes,4,opt,name=model,proto3" json:"model,omitempty"`
	Prediction           float64                `protobuf:"fixed64,5,opt,name=prediction,proto3" json:"prediction,omitempty"`
	Interval             *PredictionInterval    `protobuf:"bytes,6,opt,name=interval,proto3" json:"interval,omitempty"`
	Warnings             []string               `protobuf:"bytes,7,rep,name=warnings,proto3" json:"warnings,omitempty"`
	SolubilityMolL       *float64               `protobuf:"fixed64,8,opt,name=solubility_mol_l,json=solubilityMolL,proto3,oneof" json:"solubility_mol_l,omitempty"`
	Applicability        *Applicability         `protobuf:"bytes,9,opt,name=applicability,proto3" json:"applicability,omitempty"`
	Target               string                 `protobuf:"bytes,10,opt,name=target,proto3" json:"target,omitempty"`
	FeatureSchemaVersion string                 `protobuf:"bytes,11,opt,name=feature_schema_version,json=featureSchemaVersion,proto3" json:"feature_schema_version,omitempty"`
	Descriptors          map[string]float64     `protobuf:"bytes,12,rep,name=descriptors,proto3" json:"descriptors,omitempty" protobuf_key:"bytes,1,opt,name=key" protobuf_val:"fixed64,2,opt,name=value"`
	unknownFields        protoimpl.UnknownFields
	sizeCache            protoimpl.SizeCache
}

func (x *PredictResponse) Reset() {
	*x = PredictResponse{}
	mi := &file_pharmalab_v1_inference_proto_msgTypes[6]
	ms := protoimpl.X.MessageStateOf(protoimpl.Pointer(x))
	ms.StoreMessageInfo(mi)
}

func (x *PredictResponse) String() string {
	return protoimpl.X.MessageStringOf(x)
}

func (*PredictResponse) ProtoMessage() {}

func (x *PredictResponse) ProtoReflect() protoreflect.Message {
	mi := &file_pharmalab_v1_inference_proto_msgTypes[6]
	if x != nil {
		ms := protoimpl.X.MessageStateOf(protoimpl.Pointer(x))
		if ms.LoadMessageInfo() == nil {
			ms.StoreMessageInfo(mi)
		}
		return ms
	}
	return mi.MessageOf(x)
}

func (*PredictResponse) Descriptor() ([]byte, []int) {
	return file_pharmalab_v1_inference_proto_rawDescGZIP(), []int{6}
}

func (x *PredictResponse) GetRequestId() string {
	if x != nil {
		return x.RequestId
	}
	return ""
}

func (x *PredictResponse) GetCanonicalSmiles() string {
	if x != nil {
		return x.CanonicalSmiles
	}
	return ""
}

func (x *PredictResponse) GetPropertyId() string {
	if x != nil {
		return x.PropertyId
	}
	return ""
}

func (x *PredictResponse) GetModel() *ModelRef {
	if x != nil {
		return x.Model
	}
	return nil
}

func (x *PredictResponse) GetPrediction() float64 {
	if x != nil {
		return x.Prediction
	}
	return 0
}

func (x *PredictResponse) GetInterval() *PredictionInterval {
	if x != nil {
		return x.Interval
	}
	return nil
}

func (x *PredictResponse) GetWarnings() []string {
	if x != nil {
		return x.Warnings
	}
	return nil
}

func (x *PredictResponse) GetSolubilityMolL() float64 {
	if x != nil && x.SolubilityMolL != nil {
		return *x.SolubilityMolL
	}
	return 0
}

func (x *PredictResponse) GetApplicability() *Applicability {
	if x != nil {
		return x.Applicability
	}
	return nil
}

func (x *PredictResponse) GetTarget() string {
	if x != nil {
		return x.Target
	}
	return ""
}

func (x *PredictResponse) GetFeatureSchemaVersion() string {
	if x != nil {
		return x.FeatureSchemaVersion
	}
	return ""
}

func (x *PredictResponse) GetDescriptors() map[string]float64 {
	if x != nil {
		return x.Descriptors
	}
	return nil
}

type BatchItem struct {
	state         protoimpl.MessageState `protogen:"open.v1"`
	ItemId        string                 `protobuf:"bytes,1,opt,name=item_id,json=itemId,proto3" json:"item_id,omitempty"`
	Smiles        string                 `protobuf:"bytes,2,opt,name=smiles,proto3" json:"smiles,omitempty"`
	unknownFields protoimpl.UnknownFields
	sizeCache     protoimpl.SizeCache
}

func (x *BatchItem) Reset() {
	*x = BatchItem{}
	mi := &file_pharmalab_v1_inference_proto_msgTypes[7]
	ms := protoimpl.X.MessageStateOf(protoimpl.Pointer(x))
	ms.StoreMessageInfo(mi)
}

func (x *BatchItem) String() string {
	return protoimpl.X.MessageStringOf(x)
}

func (*BatchItem) ProtoMessage() {}

func (x *BatchItem) ProtoReflect() protoreflect.Message {
	mi := &file_pharmalab_v1_inference_proto_msgTypes[7]
	if x != nil {
		ms := protoimpl.X.MessageStateOf(protoimpl.Pointer(x))
		if ms.LoadMessageInfo() == nil {
			ms.StoreMessageInfo(mi)
		}
		return ms
	}
	return mi.MessageOf(x)
}

func (*BatchItem) Descriptor() ([]byte, []int) {
	return file_pharmalab_v1_inference_proto_rawDescGZIP(), []int{7}
}

func (x *BatchItem) GetItemId() string {
	if x != nil {
		return x.ItemId
	}
	return ""
}

func (x *BatchItem) GetSmiles() string {
	if x != nil {
		return x.Smiles
	}
	return ""
}

type BatchRequest struct {
	state              protoimpl.MessageState `protogen:"open.v1"`
	RequestId          string                 `protobuf:"bytes,1,opt,name=request_id,json=requestId,proto3" json:"request_id,omitempty"`
	Items              []*BatchItem           `protobuf:"bytes,2,rep,name=items,proto3" json:"items,omitempty"`
	PropertyId         string                 `protobuf:"bytes,3,opt,name=property_id,json=propertyId,proto3" json:"property_id,omitempty"`
	Model              *ModelRef              `protobuf:"bytes,4,opt,name=model,proto3" json:"model,omitempty"`
	IncludeUncertainty bool                   `protobuf:"varint,5,opt,name=include_uncertainty,json=includeUncertainty,proto3" json:"include_uncertainty,omitempty"`
	IncludeSimilarity  bool                   `protobuf:"varint,6,opt,name=include_similarity,json=includeSimilarity,proto3" json:"include_similarity,omitempty"`
	unknownFields      protoimpl.UnknownFields
	sizeCache          protoimpl.SizeCache
}

func (x *BatchRequest) Reset() {
	*x = BatchRequest{}
	mi := &file_pharmalab_v1_inference_proto_msgTypes[8]
	ms := protoimpl.X.MessageStateOf(protoimpl.Pointer(x))
	ms.StoreMessageInfo(mi)
}

func (x *BatchRequest) String() string {
	return protoimpl.X.MessageStringOf(x)
}

func (*BatchRequest) ProtoMessage() {}

func (x *BatchRequest) ProtoReflect() protoreflect.Message {
	mi := &file_pharmalab_v1_inference_proto_msgTypes[8]
	if x != nil {
		ms := protoimpl.X.MessageStateOf(protoimpl.Pointer(x))
		if ms.LoadMessageInfo() == nil {
			ms.StoreMessageInfo(mi)
		}
		return ms
	}
	return mi.MessageOf(x)
}

func (*BatchRequest) Descriptor() ([]byte, []int) {
	return file_pharmalab_v1_inference_proto_rawDescGZIP(), []int{8}
}

func (x *BatchRequest) GetRequestId() string {
	if x != nil {
		return x.RequestId
	}
	return ""
}

func (x *BatchRequest) GetItems() []*BatchItem {
	if x != nil {
		return x.Items
	}
	return nil
}

func (x *BatchRequest) GetPropertyId() string {
	if x != nil {
		return x.PropertyId
	}
	return ""
}

func (x *BatchRequest) GetModel() *ModelRef {
	if x != nil {
		return x.Model
	}
	return nil
}

func (x *BatchRequest) GetIncludeUncertainty() bool {
	if x != nil {
		return x.IncludeUncertainty
	}
	return false
}

func (x *BatchRequest) GetIncludeSimilarity() bool {
	if x != nil {
		return x.IncludeSimilarity
	}
	return false
}

type ItemError struct {
	state         protoimpl.MessageState `protogen:"open.v1"`
	Code          string                 `protobuf:"bytes,1,opt,name=code,proto3" json:"code,omitempty"`
	Message       string                 `protobuf:"bytes,2,opt,name=message,proto3" json:"message,omitempty"`
	unknownFields protoimpl.UnknownFields
	sizeCache     protoimpl.SizeCache
}

func (x *ItemError) Reset() {
	*x = ItemError{}
	mi := &file_pharmalab_v1_inference_proto_msgTypes[9]
	ms := protoimpl.X.MessageStateOf(protoimpl.Pointer(x))
	ms.StoreMessageInfo(mi)
}

func (x *ItemError) String() string {
	return protoimpl.X.MessageStringOf(x)
}

func (*ItemError) ProtoMessage() {}

func (x *ItemError) ProtoReflect() protoreflect.Message {
	mi := &file_pharmalab_v1_inference_proto_msgTypes[9]
	if x != nil {
		ms := protoimpl.X.MessageStateOf(protoimpl.Pointer(x))
		if ms.LoadMessageInfo() == nil {
			ms.StoreMessageInfo(mi)
		}
		return ms
	}
	return mi.MessageOf(x)
}

func (*ItemError) Descriptor() ([]byte, []int) {
	return file_pharmalab_v1_inference_proto_rawDescGZIP(), []int{9}
}

func (x *ItemError) GetCode() string {
	if x != nil {
		return x.Code
	}
	return ""
}

func (x *ItemError) GetMessage() string {
	if x != nil {
		return x.Message
	}
	return ""
}

type BatchResult struct {
	state  protoimpl.MessageState `protogen:"open.v1"`
	ItemId string                 `protobuf:"bytes,1,opt,name=item_id,json=itemId,proto3" json:"item_id,omitempty"`

	Outcome       isBatchResult_Outcome `protobuf_oneof:"outcome"`
	unknownFields protoimpl.UnknownFields
	sizeCache     protoimpl.SizeCache
}

func (x *BatchResult) Reset() {
	*x = BatchResult{}
	mi := &file_pharmalab_v1_inference_proto_msgTypes[10]
	ms := protoimpl.X.MessageStateOf(protoimpl.Pointer(x))
	ms.StoreMessageInfo(mi)
}

func (x *BatchResult) String() string {
	return protoimpl.X.MessageStringOf(x)
}

func (*BatchResult) ProtoMessage() {}

func (x *BatchResult) ProtoReflect() protoreflect.Message {
	mi := &file_pharmalab_v1_inference_proto_msgTypes[10]
	if x != nil {
		ms := protoimpl.X.MessageStateOf(protoimpl.Pointer(x))
		if ms.LoadMessageInfo() == nil {
			ms.StoreMessageInfo(mi)
		}
		return ms
	}
	return mi.MessageOf(x)
}

func (*BatchResult) Descriptor() ([]byte, []int) {
	return file_pharmalab_v1_inference_proto_rawDescGZIP(), []int{10}
}

func (x *BatchResult) GetItemId() string {
	if x != nil {
		return x.ItemId
	}
	return ""
}

func (x *BatchResult) GetOutcome() isBatchResult_Outcome {
	if x != nil {
		return x.Outcome
	}
	return nil
}

func (x *BatchResult) GetPrediction() *PredictResponse {
	if x != nil {
		if x, ok := x.Outcome.(*BatchResult_Prediction); ok {
			return x.Prediction
		}
	}
	return nil
}

func (x *BatchResult) GetError() *ItemError {
	if x != nil {
		if x, ok := x.Outcome.(*BatchResult_Error); ok {
			return x.Error
		}
	}
	return nil
}

type isBatchResult_Outcome interface {
	isBatchResult_Outcome()
}

type BatchResult_Prediction struct {
	Prediction *PredictResponse `protobuf:"bytes,2,opt,name=prediction,proto3,oneof"`
}

type BatchResult_Error struct {
	Error *ItemError `protobuf:"bytes,3,opt,name=error,proto3,oneof"`
}

func (*BatchResult_Prediction) isBatchResult_Outcome() {}

func (*BatchResult_Error) isBatchResult_Outcome() {}

type BatchResponse struct {
	state         protoimpl.MessageState `protogen:"open.v1"`
	Results       []*BatchResult         `protobuf:"bytes,1,rep,name=results,proto3" json:"results,omitempty"`
	unknownFields protoimpl.UnknownFields
	sizeCache     protoimpl.SizeCache
}

func (x *BatchResponse) Reset() {
	*x = BatchResponse{}
	mi := &file_pharmalab_v1_inference_proto_msgTypes[11]
	ms := protoimpl.X.MessageStateOf(protoimpl.Pointer(x))
	ms.StoreMessageInfo(mi)
}

func (x *BatchResponse) String() string {
	return protoimpl.X.MessageStringOf(x)
}

func (*BatchResponse) ProtoMessage() {}

func (x *BatchResponse) ProtoReflect() protoreflect.Message {
	mi := &file_pharmalab_v1_inference_proto_msgTypes[11]
	if x != nil {
		ms := protoimpl.X.MessageStateOf(protoimpl.Pointer(x))
		if ms.LoadMessageInfo() == nil {
			ms.StoreMessageInfo(mi)
		}
		return ms
	}
	return mi.MessageOf(x)
}

func (*BatchResponse) Descriptor() ([]byte, []int) {
	return file_pharmalab_v1_inference_proto_rawDescGZIP(), []int{11}
}

func (x *BatchResponse) GetResults() []*BatchResult {
	if x != nil {
		return x.Results
	}
	return nil
}

type SimilarityRequest struct {
	state         protoimpl.MessageState `protogen:"open.v1"`
	RequestId     string                 `protobuf:"bytes,1,opt,name=request_id,json=requestId,proto3" json:"request_id,omitempty"`
	Smiles        string                 `protobuf:"bytes,2,opt,name=smiles,proto3" json:"smiles,omitempty"`
	Model         *ModelRef              `protobuf:"bytes,3,opt,name=model,proto3" json:"model,omitempty"`
	Limit         uint32                 `protobuf:"varint,4,opt,name=limit,proto3" json:"limit,omitempty"`
	unknownFields protoimpl.UnknownFields
	sizeCache     protoimpl.SizeCache
}

func (x *SimilarityRequest) Reset() {
	*x = SimilarityRequest{}
	mi := &file_pharmalab_v1_inference_proto_msgTypes[12]
	ms := protoimpl.X.MessageStateOf(protoimpl.Pointer(x))
	ms.StoreMessageInfo(mi)
}

func (x *SimilarityRequest) String() string {
	return protoimpl.X.MessageStringOf(x)
}

func (*SimilarityRequest) ProtoMessage() {}

func (x *SimilarityRequest) ProtoReflect() protoreflect.Message {
	mi := &file_pharmalab_v1_inference_proto_msgTypes[12]
	if x != nil {
		ms := protoimpl.X.MessageStateOf(protoimpl.Pointer(x))
		if ms.LoadMessageInfo() == nil {
			ms.StoreMessageInfo(mi)
		}
		return ms
	}
	return mi.MessageOf(x)
}

func (*SimilarityRequest) Descriptor() ([]byte, []int) {
	return file_pharmalab_v1_inference_proto_rawDescGZIP(), []int{12}
}

func (x *SimilarityRequest) GetRequestId() string {
	if x != nil {
		return x.RequestId
	}
	return ""
}

func (x *SimilarityRequest) GetSmiles() string {
	if x != nil {
		return x.Smiles
	}
	return ""
}

func (x *SimilarityRequest) GetModel() *ModelRef {
	if x != nil {
		return x.Model
	}
	return nil
}

func (x *SimilarityRequest) GetLimit() uint32 {
	if x != nil {
		return x.Limit
	}
	return 0
}

type Neighbor struct {
	state         protoimpl.MessageState `protogen:"open.v1"`
	RowId         int64                  `protobuf:"varint,1,opt,name=row_id,json=rowId,proto3" json:"row_id,omitempty"`
	Smiles        string                 `protobuf:"bytes,2,opt,name=smiles,proto3" json:"smiles,omitempty"`
	Similarity    float64                `protobuf:"fixed64,3,opt,name=similarity,proto3" json:"similarity,omitempty"`
	MeasuredLogs  float64                `protobuf:"fixed64,4,opt,name=measured_logs,json=measuredLogs,proto3" json:"measured_logs,omitempty"`
	unknownFields protoimpl.UnknownFields
	sizeCache     protoimpl.SizeCache
}

func (x *Neighbor) Reset() {
	*x = Neighbor{}
	mi := &file_pharmalab_v1_inference_proto_msgTypes[13]
	ms := protoimpl.X.MessageStateOf(protoimpl.Pointer(x))
	ms.StoreMessageInfo(mi)
}

func (x *Neighbor) String() string {
	return protoimpl.X.MessageStringOf(x)
}

func (*Neighbor) ProtoMessage() {}

func (x *Neighbor) ProtoReflect() protoreflect.Message {
	mi := &file_pharmalab_v1_inference_proto_msgTypes[13]
	if x != nil {
		ms := protoimpl.X.MessageStateOf(protoimpl.Pointer(x))
		if ms.LoadMessageInfo() == nil {
			ms.StoreMessageInfo(mi)
		}
		return ms
	}
	return mi.MessageOf(x)
}

func (*Neighbor) Descriptor() ([]byte, []int) {
	return file_pharmalab_v1_inference_proto_rawDescGZIP(), []int{13}
}

func (x *Neighbor) GetRowId() int64 {
	if x != nil {
		return x.RowId
	}
	return 0
}

func (x *Neighbor) GetSmiles() string {
	if x != nil {
		return x.Smiles
	}
	return ""
}

func (x *Neighbor) GetSimilarity() float64 {
	if x != nil {
		return x.Similarity
	}
	return 0
}

func (x *Neighbor) GetMeasuredLogs() float64 {
	if x != nil {
		return x.MeasuredLogs
	}
	return 0
}

type SimilarityResponse struct {
	state         protoimpl.MessageState `protogen:"open.v1"`
	Neighbors     []*Neighbor            `protobuf:"bytes,1,rep,name=neighbors,proto3" json:"neighbors,omitempty"`
	Applicability *Applicability         `protobuf:"bytes,2,opt,name=applicability,proto3" json:"applicability,omitempty"`
	unknownFields protoimpl.UnknownFields
	sizeCache     protoimpl.SizeCache
}

func (x *SimilarityResponse) Reset() {
	*x = SimilarityResponse{}
	mi := &file_pharmalab_v1_inference_proto_msgTypes[14]
	ms := protoimpl.X.MessageStateOf(protoimpl.Pointer(x))
	ms.StoreMessageInfo(mi)
}

func (x *SimilarityResponse) String() string {
	return protoimpl.X.MessageStringOf(x)
}

func (*SimilarityResponse) ProtoMessage() {}

func (x *SimilarityResponse) ProtoReflect() protoreflect.Message {
	mi := &file_pharmalab_v1_inference_proto_msgTypes[14]
	if x != nil {
		ms := protoimpl.X.MessageStateOf(protoimpl.Pointer(x))
		if ms.LoadMessageInfo() == nil {
			ms.StoreMessageInfo(mi)
		}
		return ms
	}
	return mi.MessageOf(x)
}

func (*SimilarityResponse) Descriptor() ([]byte, []int) {
	return file_pharmalab_v1_inference_proto_rawDescGZIP(), []int{14}
}

func (x *SimilarityResponse) GetNeighbors() []*Neighbor {
	if x != nil {
		return x.Neighbors
	}
	return nil
}

func (x *SimilarityResponse) GetApplicability() *Applicability {
	if x != nil {
		return x.Applicability
	}
	return nil
}

type ExplainRequest struct {
	state         protoimpl.MessageState `protogen:"open.v1"`
	RequestId     string                 `protobuf:"bytes,1,opt,name=request_id,json=requestId,proto3" json:"request_id,omitempty"`
	Smiles        string                 `protobuf:"bytes,2,opt,name=smiles,proto3" json:"smiles,omitempty"`
	Model         *ModelRef              `protobuf:"bytes,3,opt,name=model,proto3" json:"model,omitempty"`
	unknownFields protoimpl.UnknownFields
	sizeCache     protoimpl.SizeCache
}

func (x *ExplainRequest) Reset() {
	*x = ExplainRequest{}
	mi := &file_pharmalab_v1_inference_proto_msgTypes[15]
	ms := protoimpl.X.MessageStateOf(protoimpl.Pointer(x))
	ms.StoreMessageInfo(mi)
}

func (x *ExplainRequest) String() string {
	return protoimpl.X.MessageStringOf(x)
}

func (*ExplainRequest) ProtoMessage() {}

func (x *ExplainRequest) ProtoReflect() protoreflect.Message {
	mi := &file_pharmalab_v1_inference_proto_msgTypes[15]
	if x != nil {
		ms := protoimpl.X.MessageStateOf(protoimpl.Pointer(x))
		if ms.LoadMessageInfo() == nil {
			ms.StoreMessageInfo(mi)
		}
		return ms
	}
	return mi.MessageOf(x)
}

func (*ExplainRequest) Descriptor() ([]byte, []int) {
	return file_pharmalab_v1_inference_proto_rawDescGZIP(), []int{15}
}

func (x *ExplainRequest) GetRequestId() string {
	if x != nil {
		return x.RequestId
	}
	return ""
}

func (x *ExplainRequest) GetSmiles() string {
	if x != nil {
		return x.Smiles
	}
	return ""
}

func (x *ExplainRequest) GetModel() *ModelRef {
	if x != nil {
		return x.Model
	}
	return nil
}

type Contribution struct {
	state         protoimpl.MessageState `protogen:"open.v1"`
	Feature       string                 `protobuf:"bytes,1,opt,name=feature,proto3" json:"feature,omitempty"`
	Value         float64                `protobuf:"fixed64,2,opt,name=value,proto3" json:"value,omitempty"`
	unknownFields protoimpl.UnknownFields
	sizeCache     protoimpl.SizeCache
}

func (x *Contribution) Reset() {
	*x = Contribution{}
	mi := &file_pharmalab_v1_inference_proto_msgTypes[16]
	ms := protoimpl.X.MessageStateOf(protoimpl.Pointer(x))
	ms.StoreMessageInfo(mi)
}

func (x *Contribution) String() string {
	return protoimpl.X.MessageStringOf(x)
}

func (*Contribution) ProtoMessage() {}

func (x *Contribution) ProtoReflect() protoreflect.Message {
	mi := &file_pharmalab_v1_inference_proto_msgTypes[16]
	if x != nil {
		ms := protoimpl.X.MessageStateOf(protoimpl.Pointer(x))
		if ms.LoadMessageInfo() == nil {
			ms.StoreMessageInfo(mi)
		}
		return ms
	}
	return mi.MessageOf(x)
}

func (*Contribution) Descriptor() ([]byte, []int) {
	return file_pharmalab_v1_inference_proto_rawDescGZIP(), []int{16}
}

func (x *Contribution) GetFeature() string {
	if x != nil {
		return x.Feature
	}
	return ""
}

func (x *Contribution) GetValue() float64 {
	if x != nil {
		return x.Value
	}
	return 0
}

type ExplainResponse struct {
	state          protoimpl.MessageState `protogen:"open.v1"`
	Method         string                 `protobuf:"bytes,1,opt,name=method,proto3" json:"method,omitempty"`
	Contributions  []*Contribution        `protobuf:"bytes,2,rep,name=contributions,proto3" json:"contributions,omitempty"`
	Interpretation string                 `protobuf:"bytes,3,opt,name=interpretation,proto3" json:"interpretation,omitempty"`
	unknownFields  protoimpl.UnknownFields
	sizeCache      protoimpl.SizeCache
}

func (x *ExplainResponse) Reset() {
	*x = ExplainResponse{}
	mi := &file_pharmalab_v1_inference_proto_msgTypes[17]
	ms := protoimpl.X.MessageStateOf(protoimpl.Pointer(x))
	ms.StoreMessageInfo(mi)
}

func (x *ExplainResponse) String() string {
	return protoimpl.X.MessageStringOf(x)
}

func (*ExplainResponse) ProtoMessage() {}

func (x *ExplainResponse) ProtoReflect() protoreflect.Message {
	mi := &file_pharmalab_v1_inference_proto_msgTypes[17]
	if x != nil {
		ms := protoimpl.X.MessageStateOf(protoimpl.Pointer(x))
		if ms.LoadMessageInfo() == nil {
			ms.StoreMessageInfo(mi)
		}
		return ms
	}
	return mi.MessageOf(x)
}

func (*ExplainResponse) Descriptor() ([]byte, []int) {
	return file_pharmalab_v1_inference_proto_rawDescGZIP(), []int{17}
}

func (x *ExplainResponse) GetMethod() string {
	if x != nil {
		return x.Method
	}
	return ""
}

func (x *ExplainResponse) GetContributions() []*Contribution {
	if x != nil {
		return x.Contributions
	}
	return nil
}

func (x *ExplainResponse) GetInterpretation() string {
	if x != nil {
		return x.Interpretation
	}
	return ""
}

type ListModelsRequest struct {
	state         protoimpl.MessageState `protogen:"open.v1"`
	unknownFields protoimpl.UnknownFields
	sizeCache     protoimpl.SizeCache
}

func (x *ListModelsRequest) Reset() {
	*x = ListModelsRequest{}
	mi := &file_pharmalab_v1_inference_proto_msgTypes[18]
	ms := protoimpl.X.MessageStateOf(protoimpl.Pointer(x))
	ms.StoreMessageInfo(mi)
}

func (x *ListModelsRequest) String() string {
	return protoimpl.X.MessageStringOf(x)
}

func (*ListModelsRequest) ProtoMessage() {}

func (x *ListModelsRequest) ProtoReflect() protoreflect.Message {
	mi := &file_pharmalab_v1_inference_proto_msgTypes[18]
	if x != nil {
		ms := protoimpl.X.MessageStateOf(protoimpl.Pointer(x))
		if ms.LoadMessageInfo() == nil {
			ms.StoreMessageInfo(mi)
		}
		return ms
	}
	return mi.MessageOf(x)
}

func (*ListModelsRequest) Descriptor() ([]byte, []int) {
	return file_pharmalab_v1_inference_proto_rawDescGZIP(), []int{18}
}

type ModelInfo struct {
	state                protoimpl.MessageState `protogen:"open.v1"`
	Model                *ModelRef              `protobuf:"bytes,1,opt,name=model,proto3" json:"model,omitempty"`
	PropertyId           string                 `protobuf:"bytes,2,opt,name=property_id,json=propertyId,proto3" json:"property_id,omitempty"`
	State                string                 `protobuf:"bytes,3,opt,name=state,proto3" json:"state,omitempty"`
	Capabilities         map[string]bool        `protobuf:"bytes,4,rep,name=capabilities,proto3" json:"capabilities,omitempty" protobuf_key:"bytes,1,opt,name=key" protobuf_val:"varint,2,opt,name=value"`
	Evaluation           map[string]float64     `protobuf:"bytes,5,rep,name=evaluation,proto3" json:"evaluation,omitempty" protobuf_key:"bytes,1,opt,name=key" protobuf_val:"fixed64,2,opt,name=value"`
	FeatureSchemaVersion string                 `protobuf:"bytes,6,opt,name=feature_schema_version,json=featureSchemaVersion,proto3" json:"feature_schema_version,omitempty"`
	Runtime              string                 `protobuf:"bytes,7,opt,name=runtime,proto3" json:"runtime,omitempty"`
	ModelCard            string                 `protobuf:"bytes,8,opt,name=model_card,json=modelCard,proto3" json:"model_card,omitempty"`
	ManifestHash         string                 `protobuf:"bytes,9,opt,name=manifest_hash,json=manifestHash,proto3" json:"manifest_hash,omitempty"`
	Algorithm            string                 `protobuf:"bytes,10,opt,name=algorithm,proto3" json:"algorithm,omitempty"`
	Representation       string                 `protobuf:"bytes,11,opt,name=representation,proto3" json:"representation,omitempty"`
	ArtifactSizeBytes    uint64                 `protobuf:"varint,12,opt,name=artifact_size_bytes,json=artifactSizeBytes,proto3" json:"artifact_size_bytes,omitempty"`
	TrainedAt            *string                `protobuf:"bytes,13,opt,name=trained_at,json=trainedAt,proto3,oneof" json:"trained_at,omitempty"`
	unknownFields        protoimpl.UnknownFields
	sizeCache            protoimpl.SizeCache
}

func (x *ModelInfo) Reset() {
	*x = ModelInfo{}
	mi := &file_pharmalab_v1_inference_proto_msgTypes[19]
	ms := protoimpl.X.MessageStateOf(protoimpl.Pointer(x))
	ms.StoreMessageInfo(mi)
}

func (x *ModelInfo) String() string {
	return protoimpl.X.MessageStringOf(x)
}

func (*ModelInfo) ProtoMessage() {}

func (x *ModelInfo) ProtoReflect() protoreflect.Message {
	mi := &file_pharmalab_v1_inference_proto_msgTypes[19]
	if x != nil {
		ms := protoimpl.X.MessageStateOf(protoimpl.Pointer(x))
		if ms.LoadMessageInfo() == nil {
			ms.StoreMessageInfo(mi)
		}
		return ms
	}
	return mi.MessageOf(x)
}

func (*ModelInfo) Descriptor() ([]byte, []int) {
	return file_pharmalab_v1_inference_proto_rawDescGZIP(), []int{19}
}

func (x *ModelInfo) GetModel() *ModelRef {
	if x != nil {
		return x.Model
	}
	return nil
}

func (x *ModelInfo) GetPropertyId() string {
	if x != nil {
		return x.PropertyId
	}
	return ""
}

func (x *ModelInfo) GetState() string {
	if x != nil {
		return x.State
	}
	return ""
}

func (x *ModelInfo) GetCapabilities() map[string]bool {
	if x != nil {
		return x.Capabilities
	}
	return nil
}

func (x *ModelInfo) GetEvaluation() map[string]float64 {
	if x != nil {
		return x.Evaluation
	}
	return nil
}

func (x *ModelInfo) GetFeatureSchemaVersion() string {
	if x != nil {
		return x.FeatureSchemaVersion
	}
	return ""
}

func (x *ModelInfo) GetRuntime() string {
	if x != nil {
		return x.Runtime
	}
	return ""
}

func (x *ModelInfo) GetModelCard() string {
	if x != nil {
		return x.ModelCard
	}
	return ""
}

func (x *ModelInfo) GetManifestHash() string {
	if x != nil {
		return x.ManifestHash
	}
	return ""
}

func (x *ModelInfo) GetAlgorithm() string {
	if x != nil {
		return x.Algorithm
	}
	return ""
}

func (x *ModelInfo) GetRepresentation() string {
	if x != nil {
		return x.Representation
	}
	return ""
}

func (x *ModelInfo) GetArtifactSizeBytes() uint64 {
	if x != nil {
		return x.ArtifactSizeBytes
	}
	return 0
}

func (x *ModelInfo) GetTrainedAt() string {
	if x != nil && x.TrainedAt != nil {
		return *x.TrainedAt
	}
	return ""
}

type ListModelsResponse struct {
	state         protoimpl.MessageState `protogen:"open.v1"`
	Models        []*ModelInfo           `protobuf:"bytes,1,rep,name=models,proto3" json:"models,omitempty"`
	unknownFields protoimpl.UnknownFields
	sizeCache     protoimpl.SizeCache
}

func (x *ListModelsResponse) Reset() {
	*x = ListModelsResponse{}
	mi := &file_pharmalab_v1_inference_proto_msgTypes[20]
	ms := protoimpl.X.MessageStateOf(protoimpl.Pointer(x))
	ms.StoreMessageInfo(mi)
}

func (x *ListModelsResponse) String() string {
	return protoimpl.X.MessageStringOf(x)
}

func (*ListModelsResponse) ProtoMessage() {}

func (x *ListModelsResponse) ProtoReflect() protoreflect.Message {
	mi := &file_pharmalab_v1_inference_proto_msgTypes[20]
	if x != nil {
		ms := protoimpl.X.MessageStateOf(protoimpl.Pointer(x))
		if ms.LoadMessageInfo() == nil {
			ms.StoreMessageInfo(mi)
		}
		return ms
	}
	return mi.MessageOf(x)
}

func (*ListModelsResponse) Descriptor() ([]byte, []int) {
	return file_pharmalab_v1_inference_proto_rawDescGZIP(), []int{20}
}

func (x *ListModelsResponse) GetModels() []*ModelInfo {
	if x != nil {
		return x.Models
	}
	return nil
}

var File_pharmalab_v1_inference_proto protoreflect.FileDescriptor

const file_pharmalab_v1_inference_proto_rawDesc = "" +
	"\n" +
	"\x1cpharmalab/v1/inference.proto\x12\fpharmalab.v1\"?\n" +
	"\bModelRef\x12\x19\n" +
	"\bmodel_id\x18\x01 \x01(\tR\amodelId\x12\x18\n" +
	"\aversion\x18\x02 \x01(\tR\aversion\"G\n" +
	"\x0eInspectRequest\x12\x1d\n" +
	"\n" +
	"request_id\x18\x01 \x01(\tR\trequestId\x12\x16\n" +
	"\x06smiles\x18\x02 \x01(\tR\x06smiles\"\x9d\x03\n" +
	"\x0fInspectResponse\x12)\n" +
	"\x10canonical_smiles\x18\x01 \x01(\tR\x0fcanonicalSmiles\x12\x18\n" +
	"\aformula\x18\x02 \x01(\tR\aformula\x12\x1d\n" +
	"\n" +
	"atom_count\x18\x03 \x01(\rR\tatomCount\x12%\n" +
	"\x0efragment_count\x18\x04 \x01(\rR\rfragmentCount\x12#\n" +
	"\rformal_charge\x18\x05 \x01(\x05R\fformalCharge\x12P\n" +
	"\vdescriptors\x18\x06 \x03(\v2..pharmalab.v1.InspectResponse.DescriptorsEntryR\vdescriptors\x12#\n" +
	"\rstructure_svg\x18\a \x01(\tR\fstructureSvg\x12#\n" +
	"\rstructure_png\x18\b \x01(\fR\fstructurePng\x1a>\n" +
	"\x10DescriptorsEntry\x12\x10\n" +
	"\x03key\x18\x01 \x01(\tR\x03key\x12\x14\n" +
	"\x05value\x18\x02 \x01(\x01R\x05value:\x028\x01\"\xf6\x01\n" +
	"\x0ePredictRequest\x12\x1d\n" +
	"\n" +
	"request_id\x18\x01 \x01(\tR\trequestId\x12\x16\n" +
	"\x06smiles\x18\x02 \x01(\tR\x06smiles\x12\x1f\n" +
	"\vproperty_id\x18\x03 \x01(\tR\n" +
	"propertyId\x12,\n" +
	"\x05model\x18\x04 \x01(\v2\x16.pharmalab.v1.ModelRefR\x05model\x12/\n" +
	"\x13include_uncertainty\x18\x05 \x01(\bR\x12includeUncertainty\x12-\n" +
	"\x12include_similarity\x18\x06 \x01(\bR\x11includeSimilarity\"\xb4\x01\n" +
	"\x12PredictionInterval\x12\x14\n" +
	"\x05lower\x18\x01 \x01(\x01R\x05lower\x12\x14\n" +
	"\x05upper\x18\x02 \x01(\x01R\x05upper\x12)\n" +
	"\x10nominal_coverage\x18\x03 \x01(\x01R\x0fnominalCoverage\x12\x16\n" +
	"\x06method\x18\x04 \x01(\tR\x06method\x12/\n" +
	"\x13guaranteed_coverage\x18\x05 \x01(\bR\x12guaranteedCoverage\"\x84\x01\n" +
	"\rApplicability\x12%\n" +
	"\x0emax_similarity\x18\x01 \x01(\x01R\rmaxSimilarity\x120\n" +
	"\x14mean_top5_similarity\x18\x02 \x01(\x01R\x12meanTop5Similarity\x12\x1a\n" +
	"\bcategory\x18\x03 \x01(\tR\bcategory\"\x8b\x05\n" +
	"\x0fPredictResponse\x12\x1d\n" +
	"\n" +
	"request_id\x18\x01 \x01(\tR\trequestId\x12)\n" +
	"\x10canonical_smiles\x18\x02 \x01(\tR\x0fcanonicalSmiles\x12\x1f\n" +
	"\vproperty_id\x18\x03 \x01(\tR\n" +
	"propertyId\x12,\n" +
	"\x05model\x18\x04 \x01(\v2\x16.pharmalab.v1.ModelRefR\x05model\x12\x1e\n" +
	"\n" +
	"prediction\x18\x05 \x01(\x01R\n" +
	"prediction\x12<\n" +
	"\binterval\x18\x06 \x01(\v2 .pharmalab.v1.PredictionIntervalR\binterval\x12\x1a\n" +
	"\bwarnings\x18\a \x03(\tR\bwarnings\x12-\n" +
	"\x10solubility_mol_l\x18\b \x01(\x01H\x00R\x0esolubilityMolL\x88\x01\x01\x12A\n" +
	"\rapplicability\x18\t \x01(\v2\x1b.pharmalab.v1.ApplicabilityR\rapplicability\x12\x16\n" +
	"\x06target\x18\n" +
	" \x01(\tR\x06target\x124\n" +
	"\x16feature_schema_version\x18\v \x01(\tR\x14featureSchemaVersion\x12P\n" +
	"\vdescriptors\x18\f \x03(\v2..pharmalab.v1.PredictResponse.DescriptorsEntryR\vdescriptors\x1a>\n" +
	"\x10DescriptorsEntry\x12\x10\n" +
	"\x03key\x18\x01 \x01(\tR\x03key\x12\x14\n" +
	"\x05value\x18\x02 \x01(\x01R\x05value:\x028\x01B\x13\n" +
	"\x11_solubility_mol_l\"<\n" +
	"\tBatchItem\x12\x17\n" +
	"\aitem_id\x18\x01 \x01(\tR\x06itemId\x12\x16\n" +
	"\x06smiles\x18\x02 \x01(\tR\x06smiles\"\x8b\x02\n" +
	"\fBatchRequest\x12\x1d\n" +
	"\n" +
	"request_id\x18\x01 \x01(\tR\trequestId\x12-\n" +
	"\x05items\x18\x02 \x03(\v2\x17.pharmalab.v1.BatchItemR\x05items\x12\x1f\n" +
	"\vproperty_id\x18\x03 \x01(\tR\n" +
	"propertyId\x12,\n" +
	"\x05model\x18\x04 \x01(\v2\x16.pharmalab.v1.ModelRefR\x05model\x12/\n" +
	"\x13include_uncertainty\x18\x05 \x01(\bR\x12includeUncertainty\x12-\n" +
	"\x12include_similarity\x18\x06 \x01(\bR\x11includeSimilarity\"9\n" +
	"\tItemError\x12\x12\n" +
	"\x04code\x18\x01 \x01(\tR\x04code\x12\x18\n" +
	"\amessage\x18\x02 \x01(\tR\amessage\"\xa3\x01\n" +
	"\vBatchResult\x12\x17\n" +
	"\aitem_id\x18\x01 \x01(\tR\x06itemId\x12?\n" +
	"\n" +
	"prediction\x18\x02 \x01(\v2\x1d.pharmalab.v1.PredictResponseH\x00R\n" +
	"prediction\x12/\n" +
	"\x05error\x18\x03 \x01(\v2\x17.pharmalab.v1.ItemErrorH\x00R\x05errorB\t\n" +
	"\aoutcome\"D\n" +
	"\rBatchResponse\x123\n" +
	"\aresults\x18\x01 \x03(\v2\x19.pharmalab.v1.BatchResultR\aresults\"\x8e\x01\n" +
	"\x11SimilarityRequest\x12\x1d\n" +
	"\n" +
	"request_id\x18\x01 \x01(\tR\trequestId\x12\x16\n" +
	"\x06smiles\x18\x02 \x01(\tR\x06smiles\x12,\n" +
	"\x05model\x18\x03 \x01(\v2\x16.pharmalab.v1.ModelRefR\x05model\x12\x14\n" +
	"\x05limit\x18\x04 \x01(\rR\x05limit\"~\n" +
	"\bNeighbor\x12\x15\n" +
	"\x06row_id\x18\x01 \x01(\x03R\x05rowId\x12\x16\n" +
	"\x06smiles\x18\x02 \x01(\tR\x06smiles\x12\x1e\n" +
	"\n" +
	"similarity\x18\x03 \x01(\x01R\n" +
	"similarity\x12#\n" +
	"\rmeasured_logs\x18\x04 \x01(\x01R\fmeasuredLogs\"\x8d\x01\n" +
	"\x12SimilarityResponse\x124\n" +
	"\tneighbors\x18\x01 \x03(\v2\x16.pharmalab.v1.NeighborR\tneighbors\x12A\n" +
	"\rapplicability\x18\x02 \x01(\v2\x1b.pharmalab.v1.ApplicabilityR\rapplicability\"u\n" +
	"\x0eExplainRequest\x12\x1d\n" +
	"\n" +
	"request_id\x18\x01 \x01(\tR\trequestId\x12\x16\n" +
	"\x06smiles\x18\x02 \x01(\tR\x06smiles\x12,\n" +
	"\x05model\x18\x03 \x01(\v2\x16.pharmalab.v1.ModelRefR\x05model\">\n" +
	"\fContribution\x12\x18\n" +
	"\afeature\x18\x01 \x01(\tR\afeature\x12\x14\n" +
	"\x05value\x18\x02 \x01(\x01R\x05value\"\x93\x01\n" +
	"\x0fExplainResponse\x12\x16\n" +
	"\x06method\x18\x01 \x01(\tR\x06method\x12@\n" +
	"\rcontributions\x18\x02 \x03(\v2\x1a.pharmalab.v1.ContributionR\rcontributions\x12&\n" +
	"\x0einterpretation\x18\x03 \x01(\tR\x0einterpretation\"\x13\n" +
	"\x11ListModelsRequest\"\xc5\x05\n" +
	"\tModelInfo\x12,\n" +
	"\x05model\x18\x01 \x01(\v2\x16.pharmalab.v1.ModelRefR\x05model\x12\x1f\n" +
	"\vproperty_id\x18\x02 \x01(\tR\n" +
	"propertyId\x12\x14\n" +
	"\x05state\x18\x03 \x01(\tR\x05state\x12M\n" +
	"\fcapabilities\x18\x04 \x03(\v2).pharmalab.v1.ModelInfo.CapabilitiesEntryR\fcapabilities\x12G\n" +
	"\n" +
	"evaluation\x18\x05 \x03(\v2'.pharmalab.v1.ModelInfo.EvaluationEntryR\n" +
	"evaluation\x124\n" +
	"\x16feature_schema_version\x18\x06 \x01(\tR\x14featureSchemaVersion\x12\x18\n" +
	"\aruntime\x18\a \x01(\tR\aruntime\x12\x1d\n" +
	"\n" +
	"model_card\x18\b \x01(\tR\tmodelCard\x12#\n" +
	"\rmanifest_hash\x18\t \x01(\tR\fmanifestHash\x12\x1c\n" +
	"\talgorithm\x18\n" +
	" \x01(\tR\talgorithm\x12&\n" +
	"\x0erepresentation\x18\v \x01(\tR\x0erepresentation\x12.\n" +
	"\x13artifact_size_bytes\x18\f \x01(\x04R\x11artifactSizeBytes\x12\"\n" +
	"\n" +
	"trained_at\x18\r \x01(\tH\x00R\ttrainedAt\x88\x01\x01\x1a?\n" +
	"\x11CapabilitiesEntry\x12\x10\n" +
	"\x03key\x18\x01 \x01(\tR\x03key\x12\x14\n" +
	"\x05value\x18\x02 \x01(\bR\x05value:\x028\x01\x1a=\n" +
	"\x0fEvaluationEntry\x12\x10\n" +
	"\x03key\x18\x01 \x01(\tR\x03key\x12\x14\n" +
	"\x05value\x18\x02 \x01(\x01R\x05value:\x028\x01B\r\n" +
	"\v_trained_at\"E\n" +
	"\x12ListModelsResponse\x12/\n" +
	"\x06models\x18\x01 \x03(\v2\x17.pharmalab.v1.ModelInfoR\x06models2\xe0\x03\n" +
	"\x12MolecularInference\x12N\n" +
	"\x0fInspectMolecule\x12\x1c.pharmalab.v1.InspectRequest\x1a\x1d.pharmalab.v1.InspectResponse\x12F\n" +
	"\aPredict\x12\x1c.pharmalab.v1.PredictRequest\x1a\x1d.pharmalab.v1.PredictResponse\x12G\n" +
	"\fPredictBatch\x12\x1a.pharmalab.v1.BatchRequest\x1a\x1b.pharmalab.v1.BatchResponse\x12P\n" +
	"\vFindSimilar\x12\x1f.pharmalab.v1.SimilarityRequest\x1a .pharmalab.v1.SimilarityResponse\x12F\n" +
	"\aExplain\x12\x1c.pharmalab.v1.ExplainRequest\x1a\x1d.pharmalab.v1.ExplainResponse\x12O\n" +
	"\n" +
	"ListModels\x12\x1f.pharmalab.v1.ListModelsRequest\x1a .pharmalab.v1.ListModelsResponseBGZEgithub.com/Aam-Shaegar/PharmaLab/backend/gen/pharmalab/v1;pharmalabv1b\x06proto3"

var (
	file_pharmalab_v1_inference_proto_rawDescOnce sync.Once
	file_pharmalab_v1_inference_proto_rawDescData []byte
)

func file_pharmalab_v1_inference_proto_rawDescGZIP() []byte {
	file_pharmalab_v1_inference_proto_rawDescOnce.Do(func() {
		file_pharmalab_v1_inference_proto_rawDescData = protoimpl.X.CompressGZIP(unsafe.Slice(unsafe.StringData(file_pharmalab_v1_inference_proto_rawDesc), len(file_pharmalab_v1_inference_proto_rawDesc)))
	})
	return file_pharmalab_v1_inference_proto_rawDescData
}

var file_pharmalab_v1_inference_proto_msgTypes = make([]protoimpl.MessageInfo, 25)
var file_pharmalab_v1_inference_proto_goTypes = []any{
	(*ModelRef)(nil),
	(*InspectRequest)(nil),
	(*InspectResponse)(nil),
	(*PredictRequest)(nil),
	(*PredictionInterval)(nil),
	(*Applicability)(nil),
	(*PredictResponse)(nil),
	(*BatchItem)(nil),
	(*BatchRequest)(nil),
	(*ItemError)(nil),
	(*BatchResult)(nil),
	(*BatchResponse)(nil),
	(*SimilarityRequest)(nil),
	(*Neighbor)(nil),
	(*SimilarityResponse)(nil),
	(*ExplainRequest)(nil),
	(*Contribution)(nil),
	(*ExplainResponse)(nil),
	(*ListModelsRequest)(nil),
	(*ModelInfo)(nil),
	(*ListModelsResponse)(nil),
	nil,
	nil,
	nil,
	nil,
}
var file_pharmalab_v1_inference_proto_depIdxs = []int32{
	21,
	0,
	0,
	4,
	5,
	22,
	7,
	0,
	6,
	9,
	10,
	0,
	13,
	5,
	0,
	16,
	0,
	23,
	24,
	19,
	1,
	3,
	8,
	12,
	15,
	18,
	2,
	6,
	11,
	14,
	17,
	20,
	26,
	20,
	20,
	20,
	0,
}

func init() { file_pharmalab_v1_inference_proto_init() }
func file_pharmalab_v1_inference_proto_init() {
	if File_pharmalab_v1_inference_proto != nil {
		return
	}
	file_pharmalab_v1_inference_proto_msgTypes[6].OneofWrappers = []any{}
	file_pharmalab_v1_inference_proto_msgTypes[10].OneofWrappers = []any{
		(*BatchResult_Prediction)(nil),
		(*BatchResult_Error)(nil),
	}
	file_pharmalab_v1_inference_proto_msgTypes[19].OneofWrappers = []any{}
	type x struct{}
	out := protoimpl.TypeBuilder{
		File: protoimpl.DescBuilder{
			GoPackagePath: reflect.TypeOf(x{}).PkgPath(),
			RawDescriptor: unsafe.Slice(unsafe.StringData(file_pharmalab_v1_inference_proto_rawDesc), len(file_pharmalab_v1_inference_proto_rawDesc)),
			NumEnums:      0,
			NumMessages:   25,
			NumExtensions: 0,
			NumServices:   1,
		},
		GoTypes:           file_pharmalab_v1_inference_proto_goTypes,
		DependencyIndexes: file_pharmalab_v1_inference_proto_depIdxs,
		MessageInfos:      file_pharmalab_v1_inference_proto_msgTypes,
	}.Build()
	File_pharmalab_v1_inference_proto = out.File
	file_pharmalab_v1_inference_proto_goTypes = nil
	file_pharmalab_v1_inference_proto_depIdxs = nil
}
