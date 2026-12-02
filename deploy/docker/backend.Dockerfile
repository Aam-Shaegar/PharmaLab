FROM golang:1.26.11-bookworm AS build
WORKDIR /src
COPY backend/go.mod backend/go.sum ./
RUN go mod download
COPY backend/ ./
RUN --mount=type=cache,target=/root/.cache/go-build CGO_ENABLED=0 go build -trimpath -ldflags="-s -w" -o /out/ ./cmd/...
FROM alpine:3.23.3
WORKDIR /app
COPY --from=build /out/ /usr/local/bin/
COPY backend/migrations/ migrations/
COPY public/research/ public/research/
ENV RESEARCH_DIR=/app/public/research
USER 65532:65532
CMD ["server"]
