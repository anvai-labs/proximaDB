// pgwire-drivers/pgx runs the driver-compatibility matrix with pgx v5.
//
// pgx sends Parse with no parameter OIDs and encodes each argument by the
// OID the server reports in ParameterDescription, so it fails on a server
// that types every open parameter as text ("cannot find encode plan").
//
//	go run ./scripts/pgwire_drivers/pgx -dsn postgres://postgres@127.0.0.1:55432/postgres
//
// It reads matrix.tsv (written by driver_matrix.py --write-matrix) and writes
// the same TSV lines as driver_matrix.py: driver, case, outcome, detail. The
// outcome is `ok`, `error:<SQLSTATE>` for a server refusal, or
// `error:<Go error type>` for a refusal pgx raised on its own.
package main

import (
	"bufio"
	"context"
	"encoding/hex"
	"encoding/json"
	"errors"
	"flag"
	"fmt"
	"os"
	"strings"
	"time"

	"github.com/jackc/pgx/v5"
	"github.com/jackc/pgx/v5/pgconn"
	"github.com/jackc/pgx/v5/pgtype"
)

// The value of each parameter type, as driver_matrix.py binds it.
func valueOf(parameter string, runID int) any {
	switch parameter {
	case "integer":
		return int32(7)
	case "bigint":
		return int64(5000000000)
	case "float":
		return 2.5
	case "boolean":
		return true
	case "text":
		return "héllo wörld 日本語"
	case "text_quote":
		return "O'Reilly \"x\" \\ it's"
	case "text_multibyte":
		return "héllo wörld 日本語 🙂"
	case "timestamp":
		return time.Date(2024, 1, 2, 3, 4, 5, 0, time.UTC)
	case "uuid":
		var id [16]byte
		raw, _ := hex.DecodeString("6f9097c14c5a4b9f8a6e2d3f1b0c9e11")
		copy(id[:], raw)
		return pgtype.UUID{Bytes: id, Valid: true}
	case "bytes":
		raw, _ := hex.DecodeString("0001FF204E554C2D66726565")
		return raw
	case "integer_negative":
		return int32(-5)
	case "integer_dml":
		return int32(runID)
	}
	return nil
}

func outcome(err error) string {
	var pgErr *pgconn.PgError
	if errors.As(err, &pgErr) {
		return "error:" + pgErr.Code
	}
	// The refusal pgx raised itself, by the type at the end of its wrap
	// chain ("cannot find encode plan").
	for {
		next := errors.Unwrap(err)
		if next == nil {
			break
		}
		err = next
	}
	return fmt.Sprintf("error:%T", err)
}

type caseRow struct {
	name, kind, sql string
	params          []string
}

func readMatrix(path string) ([]caseRow, error) {
	f, err := os.Open(path)
	if err != nil {
		return nil, err
	}
	defer f.Close()
	var rows []caseRow
	scanner := bufio.NewScanner(f)
	first := true
	for scanner.Scan() {
		if first {
			first = false
			continue
		}
		parts := strings.SplitN(scanner.Text(), "\t", 4)
		if len(parts) != 4 {
			continue
		}
		var params []string
		if parts[2] != "" {
			params = strings.Split(parts[2], ",")
		}
		rows = append(rows, caseRow{name: parts[0], kind: parts[1], sql: parts[3], params: params})
	}
	return rows, scanner.Err()
}

const (
	table   = "probe_types"
	seedID  = 7
	seedSQL = "INSERT INTO probe_types (id, big, fl, flag, name, ts, u) VALUES " +
		"(7, 10, 1.5, true, 'seed', '2024-01-01 00:00:00', '6f9097c1-4c5a-4b9f-8a6e-2d3f1b0c9e11')"
	create = "CREATE TABLE probe_types (id INT PRIMARY KEY, big BIGINT, fl DOUBLE PRECISION, " +
		"flag BOOLEAN, name TEXT, ts TIMESTAMP, u UUID)"
)

func main() {
	dsn := flag.String("dsn", "", "PostgreSQL URL or DSN")
	matrix := flag.String("matrix", "matrix.tsv", "the case list driver_matrix.py writes")
	runID := flag.Int("run-id", 1424242, "the first id DML cases insert")
	out := flag.String("json", "", "also write the outcomes to this JSON file")
	flag.Parse()
	if *dsn == "" {
		flag.Usage()
		os.Exit(2)
	}
	rows, err := readMatrix(*matrix)
	if err != nil {
		fmt.Fprintln(os.Stderr, err)
		os.Exit(2)
	}
	ctx := context.Background()
	conn, err := pgx.Connect(ctx, *dsn)
	if err != nil {
		fmt.Fprintf(os.Stderr, "connect: %v\n", err)
		os.Exit(1)
	}
	defer conn.Close(ctx)

	for _, statement := range []string{"DROP TABLE IF EXISTS " + table, create, seedSQL} {
		if _, err := conn.Exec(ctx, statement); err != nil {
			fmt.Fprintf(os.Stderr, "setup %q: %v\n", statement, err)
			os.Exit(1)
		}
	}

	results := map[string]string{}
	details := map[string]string{}
	w := bufio.NewWriter(os.Stdout)
	defer w.Flush()
	for index, row := range rows {
		args := make([]any, len(row.params))
		for i, parameter := range row.params {
			args[i] = valueOf(parameter, *runID+index)
		}
		detail, err := run(ctx, conn, row, args)
		result := "ok"
		if err != nil {
			result = outcome(err)
			detail = err.Error()
		}
		detail = strings.NewReplacer("\t", " ", "\n", " ").Replace(detail)
		if len(detail) > 160 {
			detail = detail[:160]
		}
		results[row.name] = result
		details[row.name] = detail
		fmt.Fprintf(w, "pgx\t%s\t%s\t%s\n", row.name, result, detail)
	}
	if *out != "" {
		document, _ := json.MarshalIndent(map[string]any{"driver": "pgx", "outcomes": results, "details": details}, "", " ")
		_ = os.WriteFile(*out, document, 0o644)
	}
}

func run(ctx context.Context, conn *pgx.Conn, row caseRow, args []any) (string, error) {
	if row.kind == "select" {
		rows, err := conn.Query(ctx, row.sql, args...)
		if err != nil {
			return "", err
		}
		defer rows.Close()
		var first []any
		if rows.Next() {
			values, err := rows.Values()
			if err != nil {
				return "", err
			}
			first = values
		}
		if err := rows.Err(); err != nil {
			return "", err
		}
		return fmt.Sprintf("%v", first), nil
	}
	tag, err := conn.Exec(ctx, row.sql, args...)
	if err != nil {
		return "", err
	}
	return tag.String(), nil
}
