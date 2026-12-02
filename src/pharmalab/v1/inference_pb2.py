"""Generated protocol buffer code."""
from google.protobuf import descriptor as _descriptor
from google.protobuf import descriptor_pool as _descriptor_pool
from google.protobuf import runtime_version as _runtime_version
from google.protobuf import symbol_database as _symbol_database
from google.protobuf.internal import builder as _builder

_runtime_version.ValidateProtobufRuntimeVersion(
    _runtime_version.Domain.PUBLIC,
    7,
    35,
    1,
    '',
    'pharmalab/v1/inference.proto'
)

_sym_db = _symbol_database.Default()




DESCRIPTOR = _descriptor_pool.Default().AddSerializedFile(b'\n\x1cpharmalab/v1/inference.proto\x12\x0cpharmalab.v1\"-\n\x08ModelRef\x12\x10\n\x08model_id\x18\x01 \x01(\t\x12\x0f\n\x07version\x18\x02 \x01(\t\"4\n\x0eInspectRequest\x12\x12\n\nrequest_id\x18\x01 \x01(\t\x12\x0e\n\x06smiles\x18\x02 \x01(\t\"\xa6\x02\n\x0fInspectResponse\x12\x18\n\x10\x63\x61nonical_smiles\x18\x01 \x01(\t\x12\x0f\n\x07\x66ormula\x18\x02 \x01(\t\x12\x12\n\natom_count\x18\x03 \x01(\r\x12\x16\n\x0e\x66ragment_count\x18\x04 \x01(\r\x12\x15\n\rformal_charge\x18\x05 \x01(\x05\x12\x43\n\x0b\x64\x65scriptors\x18\x06 \x03(\x0b\x32..pharmalab.v1.InspectResponse.DescriptorsEntry\x12\x15\n\rstructure_svg\x18\x07 \x01(\t\x12\x15\n\rstructure_png\x18\x08 \x01(\x0c\x1a\x32\n\x10\x44\x65scriptorsEntry\x12\x0b\n\x03key\x18\x01 \x01(\t\x12\r\n\x05value\x18\x02 \x01(\x01:\x02\x38\x01\"\xa9\x01\n\x0ePredictRequest\x12\x12\n\nrequest_id\x18\x01 \x01(\t\x12\x0e\n\x06smiles\x18\x02 \x01(\t\x12\x13\n\x0bproperty_id\x18\x03 \x01(\t\x12%\n\x05model\x18\x04 \x01(\x0b\x32\x16.pharmalab.v1.ModelRef\x12\x1b\n\x13include_uncertainty\x18\x05 \x01(\x08\x12\x1a\n\x12include_similarity\x18\x06 \x01(\x08\"y\n\x12PredictionInterval\x12\r\n\x05lower\x18\x01 \x01(\x01\x12\r\n\x05upper\x18\x02 \x01(\x01\x12\x18\n\x10nominal_coverage\x18\x03 \x01(\x01\x12\x0e\n\x06method\x18\x04 \x01(\t\x12\x1b\n\x13guaranteed_coverage\x18\x05 \x01(\x08\"W\n\rApplicability\x12\x16\n\x0emax_similarity\x18\x01 \x01(\x01\x12\x1c\n\x14mean_top5_similarity\x18\x02 \x01(\x01\x12\x10\n\x08\x63\x61tegory\x18\x03 \x01(\t\"\xe6\x03\n\x0fPredictResponse\x12\x12\n\nrequest_id\x18\x01 \x01(\t\x12\x18\n\x10\x63\x61nonical_smiles\x18\x02 \x01(\t\x12\x13\n\x0bproperty_id\x18\x03 \x01(\t\x12%\n\x05model\x18\x04 \x01(\x0b\x32\x16.pharmalab.v1.ModelRef\x12\x12\n\nprediction\x18\x05 \x01(\x01\x12\x32\n\x08interval\x18\x06 \x01(\x0b\x32 .pharmalab.v1.PredictionInterval\x12\x10\n\x08warnings\x18\x07 \x03(\t\x12\x1d\n\x10solubility_mol_l\x18\x08 \x01(\x01H\x00\x88\x01\x01\x12\x32\n\rapplicability\x18\t \x01(\x0b\x32\x1b.pharmalab.v1.Applicability\x12\x0e\n\x06target\x18\n \x01(\t\x12\x1e\n\x16\x66\x65\x61ture_schema_version\x18\x0b \x01(\t\x12\x43\n\x0b\x64\x65scriptors\x18\x0c \x03(\x0b\x32..pharmalab.v1.PredictResponse.DescriptorsEntry\x1a\x32\n\x10\x44\x65scriptorsEntry\x12\x0b\n\x03key\x18\x01 \x01(\t\x12\r\n\x05value\x18\x02 \x01(\x01:\x02\x38\x01\x42\x13\n\x11_solubility_mol_l\",\n\tBatchItem\x12\x0f\n\x07item_id\x18\x01 \x01(\t\x12\x0e\n\x06smiles\x18\x02 \x01(\t\"\xbf\x01\n\x0c\x42\x61tchRequest\x12\x12\n\nrequest_id\x18\x01 \x01(\t\x12&\n\x05items\x18\x02 \x03(\x0b\x32\x17.pharmalab.v1.BatchItem\x12\x13\n\x0bproperty_id\x18\x03 \x01(\t\x12%\n\x05model\x18\x04 \x01(\x0b\x32\x16.pharmalab.v1.ModelRef\x12\x1b\n\x13include_uncertainty\x18\x05 \x01(\x08\x12\x1a\n\x12include_similarity\x18\x06 \x01(\x08\"*\n\tItemError\x12\x0c\n\x04\x63ode\x18\x01 \x01(\t\x12\x0f\n\x07message\x18\x02 \x01(\t\"\x88\x01\n\x0b\x42\x61tchResult\x12\x0f\n\x07item_id\x18\x01 \x01(\t\x12\x33\n\nprediction\x18\x02 \x01(\x0b\x32\x1d.pharmalab.v1.PredictResponseH\x00\x12(\n\x05\x65rror\x18\x03 \x01(\x0b\x32\x17.pharmalab.v1.ItemErrorH\x00\x42\t\n\x07outcome\";\n\rBatchResponse\x12*\n\x07results\x18\x01 \x03(\x0b\x32\x19.pharmalab.v1.BatchResult\"m\n\x11SimilarityRequest\x12\x12\n\nrequest_id\x18\x01 \x01(\t\x12\x0e\n\x06smiles\x18\x02 \x01(\t\x12%\n\x05model\x18\x03 \x01(\x0b\x32\x16.pharmalab.v1.ModelRef\x12\r\n\x05limit\x18\x04 \x01(\r\"U\n\x08Neighbor\x12\x0e\n\x06row_id\x18\x01 \x01(\x03\x12\x0e\n\x06smiles\x18\x02 \x01(\t\x12\x12\n\nsimilarity\x18\x03 \x01(\x01\x12\x15\n\rmeasured_logs\x18\x04 \x01(\x01\"s\n\x12SimilarityResponse\x12)\n\tneighbors\x18\x01 \x03(\x0b\x32\x16.pharmalab.v1.Neighbor\x12\x32\n\rapplicability\x18\x02 \x01(\x0b\x32\x1b.pharmalab.v1.Applicability\"[\n\x0e\x45xplainRequest\x12\x12\n\nrequest_id\x18\x01 \x01(\t\x12\x0e\n\x06smiles\x18\x02 \x01(\t\x12%\n\x05model\x18\x03 \x01(\x0b\x32\x16.pharmalab.v1.ModelRef\".\n\x0c\x43ontribution\x12\x0f\n\x07\x66\x65\x61ture\x18\x01 \x01(\t\x12\r\n\x05value\x18\x02 \x01(\x01\"l\n\x0f\x45xplainResponse\x12\x0e\n\x06method\x18\x01 \x01(\t\x12\x31\n\rcontributions\x18\x02 \x03(\x0b\x32\x1a.pharmalab.v1.Contribution\x12\x16\n\x0einterpretation\x18\x03 \x01(\t\"\x13\n\x11ListModelsRequest\"\x88\x04\n\tModelInfo\x12%\n\x05model\x18\x01 \x01(\x0b\x32\x16.pharmalab.v1.ModelRef\x12\x13\n\x0bproperty_id\x18\x02 \x01(\t\x12\r\n\x05state\x18\x03 \x01(\t\x12?\n\x0c\x63\x61pabilities\x18\x04 \x03(\x0b\x32).pharmalab.v1.ModelInfo.CapabilitiesEntry\x12;\n\nevaluation\x18\x05 \x03(\x0b\x32\'.pharmalab.v1.ModelInfo.EvaluationEntry\x12\x1e\n\x16\x66\x65\x61ture_schema_version\x18\x06 \x01(\t\x12\x0f\n\x07runtime\x18\x07 \x01(\t\x12\x12\n\nmodel_card\x18\x08 \x01(\t\x12\x15\n\rmanifest_hash\x18\t \x01(\t\x12\x11\n\talgorithm\x18\n \x01(\t\x12\x16\n\x0erepresentation\x18\x0b \x01(\t\x12\x1b\n\x13\x61rtifact_size_bytes\x18\x0c \x01(\x04\x12\x17\n\ntrained_at\x18\r \x01(\tH\x00\x88\x01\x01\x1a\x33\n\x11\x43\x61pabilitiesEntry\x12\x0b\n\x03key\x18\x01 \x01(\t\x12\r\n\x05value\x18\x02 \x01(\x08:\x02\x38\x01\x1a\x31\n\x0f\x45valuationEntry\x12\x0b\n\x03key\x18\x01 \x01(\t\x12\r\n\x05value\x18\x02 \x01(\x01:\x02\x38\x01\x42\r\n\x0b_trained_at\"=\n\x12ListModelsResponse\x12\'\n\x06models\x18\x01 \x03(\x0b\x32\x17.pharmalab.v1.ModelInfo2\xe0\x03\n\x12MolecularInference\x12N\n\x0fInspectMolecule\x12\x1c.pharmalab.v1.InspectRequest\x1a\x1d.pharmalab.v1.InspectResponse\x12\x46\n\x07Predict\x12\x1c.pharmalab.v1.PredictRequest\x1a\x1d.pharmalab.v1.PredictResponse\x12G\n\x0cPredictBatch\x12\x1a.pharmalab.v1.BatchRequest\x1a\x1b.pharmalab.v1.BatchResponse\x12P\n\x0b\x46indSimilar\x12\x1f.pharmalab.v1.SimilarityRequest\x1a .pharmalab.v1.SimilarityResponse\x12\x46\n\x07\x45xplain\x12\x1c.pharmalab.v1.ExplainRequest\x1a\x1d.pharmalab.v1.ExplainResponse\x12O\n\nListModels\x12\x1f.pharmalab.v1.ListModelsRequest\x1a .pharmalab.v1.ListModelsResponseBGZEgithub.com/Aam-Shaegar/PharmaLab/backend/gen/pharmalab/v1;pharmalabv1b\x06proto3')

_globals = globals()
_builder.BuildMessageAndEnumDescriptors(DESCRIPTOR, _globals)
_builder.BuildTopDescriptorsAndMessages(DESCRIPTOR, 'pharmalab.v1.inference_pb2', _globals)
if not _descriptor._USE_C_DESCRIPTORS:
  _globals['DESCRIPTOR']._loaded_options = None
  _globals['DESCRIPTOR']._serialized_options = b'ZEgithub.com/Aam-Shaegar/PharmaLab/backend/gen/pharmalab/v1;pharmalabv1'
  _globals['_INSPECTRESPONSE_DESCRIPTORSENTRY']._loaded_options = None
  _globals['_INSPECTRESPONSE_DESCRIPTORSENTRY']._serialized_options = b'8\001'
  _globals['_PREDICTRESPONSE_DESCRIPTORSENTRY']._loaded_options = None
  _globals['_PREDICTRESPONSE_DESCRIPTORSENTRY']._serialized_options = b'8\001'
  _globals['_MODELINFO_CAPABILITIESENTRY']._loaded_options = None
  _globals['_MODELINFO_CAPABILITIESENTRY']._serialized_options = b'8\001'
  _globals['_MODELINFO_EVALUATIONENTRY']._loaded_options = None
  _globals['_MODELINFO_EVALUATIONENTRY']._serialized_options = b'8\001'
  _globals['_MODELREF']._serialized_start=46
  _globals['_MODELREF']._serialized_end=91
  _globals['_INSPECTREQUEST']._serialized_start=93
  _globals['_INSPECTREQUEST']._serialized_end=145
  _globals['_INSPECTRESPONSE']._serialized_start=148
  _globals['_INSPECTRESPONSE']._serialized_end=442
  _globals['_INSPECTRESPONSE_DESCRIPTORSENTRY']._serialized_start=392
  _globals['_INSPECTRESPONSE_DESCRIPTORSENTRY']._serialized_end=442
  _globals['_PREDICTREQUEST']._serialized_start=445
  _globals['_PREDICTREQUEST']._serialized_end=614
  _globals['_PREDICTIONINTERVAL']._serialized_start=616
  _globals['_PREDICTIONINTERVAL']._serialized_end=737
  _globals['_APPLICABILITY']._serialized_start=739
  _globals['_APPLICABILITY']._serialized_end=826
  _globals['_PREDICTRESPONSE']._serialized_start=829
  _globals['_PREDICTRESPONSE']._serialized_end=1315
  _globals['_PREDICTRESPONSE_DESCRIPTORSENTRY']._serialized_start=392
  _globals['_PREDICTRESPONSE_DESCRIPTORSENTRY']._serialized_end=442
  _globals['_BATCHITEM']._serialized_start=1317
  _globals['_BATCHITEM']._serialized_end=1361
  _globals['_BATCHREQUEST']._serialized_start=1364
  _globals['_BATCHREQUEST']._serialized_end=1555
  _globals['_ITEMERROR']._serialized_start=1557
  _globals['_ITEMERROR']._serialized_end=1599
  _globals['_BATCHRESULT']._serialized_start=1602
  _globals['_BATCHRESULT']._serialized_end=1738
  _globals['_BATCHRESPONSE']._serialized_start=1740
  _globals['_BATCHRESPONSE']._serialized_end=1799
  _globals['_SIMILARITYREQUEST']._serialized_start=1801
  _globals['_SIMILARITYREQUEST']._serialized_end=1910
  _globals['_NEIGHBOR']._serialized_start=1912
  _globals['_NEIGHBOR']._serialized_end=1997
  _globals['_SIMILARITYRESPONSE']._serialized_start=1999
  _globals['_SIMILARITYRESPONSE']._serialized_end=2114
  _globals['_EXPLAINREQUEST']._serialized_start=2116
  _globals['_EXPLAINREQUEST']._serialized_end=2207
  _globals['_CONTRIBUTION']._serialized_start=2209
  _globals['_CONTRIBUTION']._serialized_end=2255
  _globals['_EXPLAINRESPONSE']._serialized_start=2257
  _globals['_EXPLAINRESPONSE']._serialized_end=2365
  _globals['_LISTMODELSREQUEST']._serialized_start=2367
  _globals['_LISTMODELSREQUEST']._serialized_end=2386
  _globals['_MODELINFO']._serialized_start=2389
  _globals['_MODELINFO']._serialized_end=2909
  _globals['_MODELINFO_CAPABILITIESENTRY']._serialized_start=2792
  _globals['_MODELINFO_CAPABILITIESENTRY']._serialized_end=2843
  _globals['_MODELINFO_EVALUATIONENTRY']._serialized_start=2845
  _globals['_MODELINFO_EVALUATIONENTRY']._serialized_end=2894
  _globals['_LISTMODELSRESPONSE']._serialized_start=2911
  _globals['_LISTMODELSRESPONSE']._serialized_end=2972
  _globals['_MOLECULARINFERENCE']._serialized_start=2975
  _globals['_MOLECULARINFERENCE']._serialized_end=3455
