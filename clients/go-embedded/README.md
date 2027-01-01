# ProximaDB Go Embedded

Go bindings that run ProximaDB inside the Go process.

**Frozen ([ADR-105](../../docs/12-design/adr/ADR-105-product-shape-reconcile-one-identity-and-its-gates.adoc)),
and does not link as shipped:** the package asks for `-lproximadb`, the library is
`libproximadb_embedded` ([TD-EXAMPLES-1](../../docs/10-quality/td/TD-EXAMPLES-1-example-and-demo-scripts-that-cannot-start.adoc)).
For Go, use the REST or gRPC API of a server, or a PostgreSQL driver.

## Installation

First, build the ProximaDB native library:

```bash
cd /path/to/proximadb
cargo build --release -p proximadb-embedded --features c_ffi
```

Then add to your Go project:

```bash
go get github.com/anvai-labs/proximaDB/clients/go-embedded
```

## Quick Start

```go
package main

import (
    "fmt"
    "log"

    proximadb "github.com/anvai-labs/proximaDB/clients/go-embedded"
)

func main() {
    // Open database
    db, err := proximadb.Open("./my_database", nil)
    if err != nil {
        log.Fatal(err)
    }
    defer db.Close()

    // Create collection
    err = db.CreateCollection("embeddings", 128, "")
    if err != nil {
        log.Fatal(err)
    }

    // Insert vectors
    ids := []string{"vec_0", "vec_1", "vec_2"}
    vectors := [][]float32{
        make([]float32, 128),
        make([]float32, 128),
        make([]float32, 128),
    }
    // Fill vectors with data...

    err = db.Insert("embeddings", ids, vectors)
    if err != nil {
        log.Fatal(err)
    }

    // Search
    query := make([]float32, 128)
    results, err := db.Search("embeddings", query, 10)
    if err != nil {
        log.Fatal(err)
    }

    for _, r := range results {
        fmt.Printf("%s: %.4f\n", r.ID, r.Score)
    }
}
```

## Multi-Disk Configuration

```go
disks := []proximadb.DiskConfig{
    {Path: "/nvme/data", Weight: 2},  // Fast SSD
    {Path: "/hdd/data", Weight: 1},   // Slower HDD
}

config := &proximadb.Config{
    MetadataDir:   "/nvme/metadata",
    CacheSizeMB:   2048,
    DefaultEngine: "sst",
}

db, err := proximadb.OpenMultiDisk(disks, config)
```

## API Reference

### Types

- `DB` - Database handle
- `Config` - Configuration options
- `DiskConfig` - Disk configuration for multi-disk setups
- `SearchResult` - Search result containing ID and score

### Functions

- `Open(dataDir string, config *Config) (*DB, error)`
- `OpenMultiDisk(disks []DiskConfig, config *Config) (*DB, error)`
- `Version() string`

### DB Methods

- `Close()`
- `CreateCollection(name string, dimension int, engine string) error`
- `DeleteCollection(name string) error`
- `Insert(collection string, ids []string, vectors [][]float32) error`
- `Search(collection string, query []float32, topK int) ([]SearchResult, error)`
- `Flush() error`

## Building from Source

### Prerequisites

- Go 1.21+
- Rust, the version in `rust-toolchain.toml`
- CGO enabled

### Build Steps

```bash
# Build Rust library
cd /path/to/proximadb
cargo build --release -p proximadb-embedded --features c_ffi

# Build Go package
cd clients/go-embedded
go build
```

## Environment Variables

Set the library path before running:

```bash
# Linux
export LD_LIBRARY_PATH=/path/to/proximadb/target/release:$LD_LIBRARY_PATH

# macOS
export DYLD_LIBRARY_PATH=/path/to/proximadb/target/release:$DYLD_LIBRARY_PATH
```

## License

Apache License 2.0
