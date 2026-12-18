import java.io.BufferedReader;
import java.nio.charset.StandardCharsets;
import java.nio.file.Files;
import java.nio.file.Path;
import java.sql.Connection;
import java.sql.DriverManager;
import java.sql.PreparedStatement;
import java.sql.ResultSet;
import java.sql.SQLException;
import java.sql.Statement;
import java.sql.Timestamp;
import java.util.ArrayList;
import java.util.List;
import java.util.UUID;

/**
 * pgwire-drivers/jdbc runs the driver-compatibility matrix with pgjdbc 42.7.5.
 *
 * <p>pgjdbc declares an OID for every parameter (from the Java type of each
 * {@code setObject}), so it never depends on server inference: the control that
 * must keep working.
 *
 * <pre>
 *   javac -d /tmp/pgwire_jdbc/classes PgwireJdbcProbe.java
 *   java -cp /tmp/pgwire_jdbc/postgresql-42.7.5.jar:/tmp/pgwire_jdbc/classes PgwireJdbcProbe \
 *        jdbc:postgresql://127.0.0.1:55432/postgres?user=postgres ../matrix.tsv 424242
 * </pre>
 *
 * <p>It reads matrix.tsv (written by driver_matrix.py --write-matrix) and writes the
 * same TSV lines as driver_matrix.py: driver, case, outcome, detail. The outcome is
 * {@code ok}, {@code error:<SQLSTATE>} for a server refusal, or {@code
 * error:<Java exception class>} for a refusal the driver raised on its own.
 */
public final class PgwireJdbcProbe {
    private static final String TABLE = "probe_types";
    private static final String CREATE =
            "CREATE TABLE probe_types (id INT PRIMARY KEY, big BIGINT, fl DOUBLE PRECISION, "
                    + "flag BOOLEAN, name TEXT, ts TIMESTAMP, u UUID)";
    private static final String SEED =
            "INSERT INTO probe_types (id, big, fl, flag, name, ts, u) VALUES "
                    + "(7, 10, 1.5, true, 'seed', '2024-01-01 00:00:00', "
                    + "'6f9097c1-4c5a-4b9f-8a6e-2d3f1b0c9e11')";

    private PgwireJdbcProbe() {}

    /** The value of each parameter type, as driver_matrix.py binds it. */
    static Object valueOf(String parameter, int runId) throws SQLException {
        switch (parameter) {
            case "integer":
                return 7;
            case "bigint":
                return 5_000_000_000L;
            case "float":
                return 2.5d;
            case "boolean":
                return Boolean.TRUE;
            case "text":
                return "héllo wörld 日本語";
            case "text_quote":
                return "O'Reilly \"x\" \\ it's";
            case "text_multibyte":
                return "héllo wörld 日本語 🙂";
            case "timestamp":
                return Timestamp.valueOf("2024-01-02 03:04:05");
            case "uuid":
                return UUID.fromString("6f9097c1-4c5a-4b9f-8a6e-2d3f1b0c9e11");
            case "bytes":
                return hex("0001FF204E554C2D66726565");
            case "integer_negative":
                return -5;
            case "integer_dml":
                return runId;
            default:
                throw new SQLException("no value for parameter type " + parameter);
        }
    }

    /** A cell's text without tabs or newlines (a bytea value can carry any byte). */
    static String printable(String text) {
        StringBuilder out = new StringBuilder(text.length());
        for (int i = 0; i < text.length() && out.length() < 160; i++) {
            char c = text.charAt(i);
            out.append(c >= 0x20 && c != 0x7f ? c : ' ');
        }
        return out.toString();
    }

    static byte[] hex(String digits) {
        byte[] bytes = new byte[digits.length() / 2];
        for (int i = 0; i < bytes.length; i++) {
            bytes[i] = (byte) Integer.parseInt(digits.substring(2 * i, 2 * i + 2), 16);
        }
        return bytes;
    }

    static String outcome(SQLException error) {
        return error.getSQLState() == null || error.getSQLState().isEmpty()
                ? "error:" + error.getClass().getName()
                : "error:" + error.getSQLState();
    }

    public static void main(String[] args) throws Exception {
        if (args.length < 2) {
            System.err.println("usage: PgwireJdbcProbe JDBC_URL MATRIX_TSV [RUN_ID]");
            System.exit(2);
        }
        int runId = args.length > 2 ? Integer.parseInt(args[2]) : 1_424_242;
        List<String[]> rows = new ArrayList<>();
        try (BufferedReader reader = Files.newBufferedReader(Path.of(args[1]), StandardCharsets.UTF_8)) {
            String line = reader.readLine();
            while ((line = reader.readLine()) != null) {
                String[] parts = line.split("\t", -1);
                if (parts.length == 4) {
                    rows.add(parts);
                }
            }
        }
        try (Connection connection = DriverManager.getConnection(args[0])) {
            try (Statement statement = connection.createStatement()) {
                statement.execute("DROP TABLE IF EXISTS " + TABLE);
                statement.execute(CREATE);
                statement.execute(SEED);
            }
            connection.setAutoCommit(true);
            int index = 0;
            for (String[] row : rows) {
                String name = row[0];
                String kind = row[1];
                String[] params = row[2].isEmpty() ? new String[0] : row[2].split(",");
                // pgjdbc names a parameter `?`; the matrix is written with
                // `$N` as the wire protocol and every other driver names it.
                String sql = row[3].replaceAll("\\$\\d+", "?");
                String result = "ok";
                String detail;
                try (PreparedStatement prepared = connection.prepareStatement(sql)) {
                    for (int i = 0; i < params.length; i++) {
                        Object value = valueOf(params[i], runId + index);
                        if (value instanceof byte[] bytes) {
                            prepared.setBytes(i + 1, bytes);
                        } else {
                            prepared.setObject(i + 1, value);
                        }
                    }
                    boolean hasResult = prepared.execute();
                    if (hasResult) {
                        try (ResultSet set = prepared.getResultSet()) {
                            detail = set.next() ? set.getObject(1).toString() : "<no rows>";
                        }
                    } else {
                        detail = prepared.getUpdateCount() + " row(s)";
                    }
                } catch (SQLException error) {
                    result = outcome(error);
                    detail = error.getMessage();
                }
                index++;
                System.out.println("jdbc\t" + name + "\t" + result + "\t" + printable(detail));
            }
        }
    }
}
