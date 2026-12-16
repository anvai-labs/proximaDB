#[test]
fn scratch() {
    for sql in ["SELECT $1 = 'x'::bpchar", "SELECT $1::bpchar", "SELECT $1::timestamptz", "SELECT $1::serial", "SELECT $1::\"int4\"", "SELECT $1::double precision", "SELECT $1::varchar(10)", "SELECT $1::numeric(10,2)", "SELECT $1::timetz", "SELECT $1::interval"] {
        let stmts = sqlparser::parser::Parser::parse_sql(&sqlparser::dialect::GenericDialect {}, sql).unwrap();
        eprintln!("{sql} => {}", stmts[0]);
    }
}
