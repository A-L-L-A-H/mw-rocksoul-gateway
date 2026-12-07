---
contract: "DOCUMENTATION_CONTRACT.md"
id: "AGENTS"
version: "1.0.0"
owner: "rocksoul-team"
status: "implemented"
last_verified: "2026-12-07"
---
# AGENTS.md

mw-rocksoul-gateway — Rocksoul AI gateway.

## Exec

| Key | Value |
|---|---|
| Mode | Autonomous. Zero micro-confirmations on safe tasks. |
| Repo | `A-L-L-A-H/mw-rocksoul-gateway` · branch `main` |
| Stack | Go |
| Profile | rocksoul |
| Loop | `DISCOVER → PLAN → AUDIT → IMPLEMENT → VERIFY → DOCUMENT → PUSH → EVOLVE` |

## Language Standards

- **gofmt**: `gofmt -w .`
- **go-vet**: `go vet ./...`
- **Dependency auditing**: `go mod tidy` + vulnerability scanning

## Commands

- `go run ./cmd/rocksoul-gateway` — start the gateway
- `go test ./...` — run all tests
- `go build ./...` — build the binary

## Documentation

- See `README.md` for gateway overview
- See `docs/` for usage guides

## Security

- Prefer keeping the local authentication token inside native application/backend memory
- Do not expose the token through: command-line arguments, persistent files, logs, frontend source code, URLs, or error messages
- Use narrowly scoped Tauri capabilities for native command mediation
