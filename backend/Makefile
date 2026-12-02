PROTOC ?= protoc
PROTO_ROOT := ../contracts/proto

.PHONY: proto sql
proto:
	$(PROTOC) -I $(PROTO_ROOT) --go_out=. --go_opt=module=github.com/Aam-Shaegar/PharmaLab/backend --go-grpc_out=. --go-grpc_opt=module=github.com/Aam-Shaegar/PharmaLab/backend $(PROTO_ROOT)/pharmalab/v1/inference.proto
	go run ./tools/strip.go gen
sql:
	sqlc generate
	go run ./tools/strip.go internal/repository/db
