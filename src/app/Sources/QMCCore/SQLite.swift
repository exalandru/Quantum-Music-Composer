import Foundation
import SQLite3

private let sqliteTransient = unsafeBitCast(-1, to: sqlite3_destructor_type.self)

public enum SQLValue: Equatable, Sendable {
    case null
    case int(Int64)
    case double(Double)
    case text(String)
}

public struct SQLiteError: Error, LocalizedError, Equatable {
    public let code: Int32
    public let message: String
    public var errorDescription: String? { "SQLite \(code): \(message)" }
}

/// One row, read by column name.
public struct SQLRow {
    let values: [String: SQLValue]
    public func int(_ k: String) -> Int64? { if case .int(let v)? = values[k] { return v }; return nil }
    public func double(_ k: String) -> Double? {
        switch values[k] { case .double(let v)?: return v; case .int(let v)?: return Double(v); default: return nil }
    }
    public func text(_ k: String) -> String? { if case .text(let v)? = values[k] { return v }; return nil }
    public func bool(_ k: String) -> Bool { (int(k) ?? 0) != 0 }
}

/// Thin wrapper over the system `libsqlite3`: one connection, serialised by a lock, WAL, foreign keys on.
public final class SQLiteDB: @unchecked Sendable {
    private var db: OpaquePointer?
    private let lock = NSRecursiveLock()

    public init(path: String) throws {
        if sqlite3_open_v2(path, &db, SQLITE_OPEN_READWRITE | SQLITE_OPEN_CREATE | SQLITE_OPEN_FULLMUTEX, nil) != SQLITE_OK {
            let e = SQLiteError(code: sqlite3_errcode(db), message: String(cString: sqlite3_errmsg(db)))
            sqlite3_close(db)
            throw e
        }
        sqlite3_busy_timeout(db, 5000)
        try exec("PRAGMA journal_mode=WAL; PRAGMA foreign_keys=ON; PRAGMA synchronous=NORMAL;")
    }

    deinit { sqlite3_close(db) }

    private func fail() -> SQLiteError {
        SQLiteError(code: sqlite3_errcode(db), message: String(cString: sqlite3_errmsg(db)))
    }

    public func exec(_ sql: String) throws {
        lock.lock(); defer { lock.unlock() }
        if sqlite3_exec(db, sql, nil, nil, nil) != SQLITE_OK { throw fail() }
    }

    /// Runs a statement and returns the number of rows changed.
    @discardableResult
    public func run(_ sql: String, _ args: [SQLValue] = []) throws -> Int {
        lock.lock(); defer { lock.unlock() }
        let stmt = try prepare(sql, args)
        defer { sqlite3_finalize(stmt) }
        let rc = sqlite3_step(stmt)
        guard rc == SQLITE_DONE || rc == SQLITE_ROW else { throw fail() }
        return Int(sqlite3_changes(db))
    }

    public func query(_ sql: String, _ args: [SQLValue] = []) throws -> [SQLRow] {
        lock.lock(); defer { lock.unlock() }
        let stmt = try prepare(sql, args)
        defer { sqlite3_finalize(stmt) }
        var rows: [SQLRow] = []
        let n = sqlite3_column_count(stmt)
        while true {
            let rc = sqlite3_step(stmt)
            if rc == SQLITE_DONE { break }
            guard rc == SQLITE_ROW else { throw fail() }
            var v: [String: SQLValue] = [:]
            for i in 0..<n {
                let name = String(cString: sqlite3_column_name(stmt, i))
                switch sqlite3_column_type(stmt, i) {
                case SQLITE_INTEGER: v[name] = .int(sqlite3_column_int64(stmt, i))
                case SQLITE_FLOAT: v[name] = .double(sqlite3_column_double(stmt, i))
                case SQLITE_NULL: v[name] = .null
                default: v[name] = .text(String(cString: sqlite3_column_text(stmt, i)))
                }
            }
            rows.append(SQLRow(values: v))
        }
        return rows
    }

    public func scalarInt(_ sql: String, _ args: [SQLValue] = []) throws -> Int64 {
        try query(sql, args).first.flatMap { $0.values.values.first }.flatMap {
            if case .int(let v) = $0 { return v }; return nil
        } ?? 0
    }

    /// Runs `body` in one transaction (rolled back when it throws). Re-entrant: an inner call joins the outer one.
    public func transaction<T>(_ body: () throws -> T) throws -> T {
        lock.lock(); defer { lock.unlock() }
        if sqlite3_get_autocommit(db) == 0 { return try body() }
        try exec("BEGIN IMMEDIATE")
        do {
            let r = try body()
            try exec("COMMIT")
            return r
        } catch {
            try? exec("ROLLBACK")
            throw error
        }
    }

    private func prepare(_ sql: String, _ args: [SQLValue]) throws -> OpaquePointer? {
        var stmt: OpaquePointer?
        guard sqlite3_prepare_v2(db, sql, -1, &stmt, nil) == SQLITE_OK else { throw fail() }
        for (i, a) in args.enumerated() {
            let idx = Int32(i + 1)
            switch a {
            case .null: sqlite3_bind_null(stmt, idx)
            case .int(let v): sqlite3_bind_int64(stmt, idx, v)
            case .double(let v): sqlite3_bind_double(stmt, idx, v)
            case .text(let v): sqlite3_bind_text(stmt, idx, v, -1, sqliteTransient)
            }
        }
        return stmt
    }
}

extension SQLValue {
    static func opt(_ s: String?) -> SQLValue { s.map { .text($0) } ?? .null }
    static func opt(_ i: Int?) -> SQLValue { i.map { .int(Int64($0)) } ?? .null }
    static func opt(_ d: Double?) -> SQLValue { d.map { .double($0) } ?? .null }
    static func bool(_ b: Bool) -> SQLValue { .int(b ? 1 : 0) }
}
