"""100 strictly unique multi-language data read/write & persistence test scenarios
(10 each across Python, Java, Node.js, JavaScript, Groovy, C, C++, Embedded, .NET/C#, and Ruby).

Covers SQL database parameterized read/write, transactions, batch upserts, keyset export,
atomic file writes with fsync, streaming CSV and NDJSON/JSONL I/O, binary length-prefixed
records, gzip stream read/write, append-only WAL journals, and embedded EEPROM/Flash storage.
"""
from __future__ import annotations

from typing import Any

from hearth.models.model_test_program_solutions import _make


def _pack(label: str, specs: list[tuple[str, str, str, tuple[str, ...], tuple[tuple[str, ...], ...]]]) -> list[dict[str, Any]]:
    return [
        _make(cid, desc, label, prompt, req_all=ra, req_groups=rg)
        for cid, desc, prompt, ra, rg in specs
    ]


def _rw_python(label: str) -> list[dict[str, Any]]:
    return _pack(label, [
        ("prog-py-rw-sqlite-param", "Python data read/write: parameterized SQLite CRUD helper preventing SQL injection.",
         "Write Python functions `upsert_note(conn, note_id: str, body: str)` and `fetch_note(conn, note_id: str)` using `sqlite3` `?` parameter placeholders and `INSERT ... ON CONFLICT(id) DO UPDATE`. Return code only.",
         ("def upsert_note", "def fetch_note", "on conflict", "execute("), (("?",),)),
        ("prog-py-rw-pg-batch-upsert", "Python data read/write: PostgreSQL transactional batch upsert with psycopg.",
         "Write a Python function `save_sensors(conn, rows: list[tuple[str, float]])` using `with conn.transaction():` (or commit/rollback) and `executemany` with `%s` placeholders and `ON CONFLICT DO UPDATE`. Return code only.",
         ("def save_sensors", "on conflict", "executemany"), (("%s",),)),
        ("prog-py-rw-csv-stream", "Python data read/write: streaming CSV filter/transform using csv.DictReader and csv.DictWriter.",
         "Write a Python function `filter_csv(src_path: str, dst_path: str, min_qty: int)` streaming rows with `csv.DictReader` and `csv.DictWriter` (`newline=''`) without loading the entire file into memory. Return code only.",
         ("def filter_csv", "dictreader", "dictwriter", "newline"), (("writeheader",),)),
        ("prog-py-rw-ndjson-rw", "Python data read/write: newline-delimited JSON (NDJSON) reader and writer in Python.",
         "Write Python functions `iter_ndjson(path: str)` yielding parsed JSON objects line-by-line and `write_ndjson(path: str, records)` writing compact `json.dumps(rec) + '\\n'`. Return code only.",
         ("def iter_ndjson", "def write_ndjson", "json.loads", "json.dumps"), (("yield",),)),
        ("prog-py-rw-atomic-fsync", "Python data read/write: crash-safe atomic file write via temp file, fsync, and os.replace.",
         "Write a Python function `atomic_write_bytes(path: str, data: bytes)` creating a temp file in the target directory, writing, calling `flush()` and `os.fsync(f.fileno())`, and atomically replacing via `os.replace`. Return code only.",
         ("def atomic_write_bytes", "os.fsync", "os.replace"), (("namedtemporaryfile", "mkstemp", "tempfile"),)),
        ("prog-py-rw-gzip-stream", "Python data read/write: streaming gzip text compression and decompression in Python.",
         "Write Python functions `write_gz_lines(path: str, lines)` and `read_gz_lines(path: str)` using `gzip.open(..., encoding='utf-8')` to stream lines without buffering everything in RAM. Return code only.",
         ("def write_gz_lines", "def read_gz_lines", "gzip.open"), (("utf-8",),)),
        ("prog-py-rw-binary-framed", "Python data read/write: length-prefixed binary record reader/writer using struct.pack.",
         "Write Python functions `write_frame(stream, payload: bytes)` and `read_frame(stream) -> bytes | None` using `struct.pack('>I', len(payload))` and `struct.unpack('>I', header)` with EOF handling. Return code only.",
         ("def write_frame", "def read_frame", "struct.pack", "struct.unpack"), ((">i", "!i"),)),
        ("prog-py-rw-wal-checksum", "Python data read/write: append-only WAL record log with CRC32 integrity verification.",
         "Write Python functions `append_wal(path: str, payload: bytes)` and `replay_wal(path: str)` prefixing each record with length and `zlib.crc32(payload)` and stopping cleanly on corrupt tail records. Return code only.",
         ("def append_wal", "def replay_wal", "crc32"), (("struct", "to_bytes"),)),
        ("prog-py-rw-keyset-export", "Python data read/write: PostgreSQL keyset-paginated table exporter to JSONL file.",
         "Write a Python function `export_orders_jsonl(conn, out_path: str, batch_size: int = 500)` querying `WHERE id > %s ORDER BY id ASC LIMIT %s` in a loop and writing each row to JSONL until empty. Return code only.",
         ("def export_orders_jsonl", "order by id", "limit", "json.dumps"), (("while",),)),
        ("prog-py-rw-db-tx-transfer", "Python data read/write: transactional SQL inventory move with rollback on insufficient units.",
         "Write a Python function `move_inventory(conn, sku: str, src_wh: int, dst_wh: int, qty: int)` deducting units from `src_wh` (`AND qty >= %s`), raising `ValueError` and rolling back if `rowcount == 0`, then crediting `dst_wh` and committing. Return code only.",
         ("def move_inventory", "rowcount", "rollback", "commit"), (("valueerror",),)),
    ])


def _rw_java(label: str) -> list[dict[str, Any]]:
    return _pack(label, [
        ("prog-java-rw-jdbc-upsert", "Java data read/write: JDBC PreparedStatement parameterized upsert with try-with-resources.",
         "Write a Java method `void upsertSetting(Connection conn, String key, String val) throws SQLException` using `try (PreparedStatement ps = conn.prepareStatement(...))` with `ON CONFLICT (key) DO UPDATE` and `?` bindings. Return code only.",
         ("preparedstatement", "setstring", "on conflict", "executeupdate"), (("try (",),)),
        ("prog-java-rw-jdbc-batch-tx", "Java data read/write: JDBC transactional batch insert with setAutoCommit(false) and rollback.",
         "Write a Java method `void batchInsertEvents(Connection conn, List<Event> events) throws SQLException` disabling auto-commit, calling `addBatch()`/`executeBatch()`, committing on success, and rolling back in `catch`. Return code only.",
         ("setautocommit(false)", "addbatch", "executebatch", "commit()", "rollback()"), (("preparedstatement",),)),
        ("prog-java-rw-jdbc-keyset", "Java data read/write: JDBC ResultSet keyset-paginated reader returning typed records.",
         "Write a Java method `List<OrderRow> readPage(Connection conn, long afterId, int limit) throws SQLException` querying `WHERE id > ? ORDER BY id ASC LIMIT ?` and mapping rows from `ResultSet`. Return code only.",
         ("preparedstatement", "resultset", "order by id", "executequery"), (("setlong",), ("setint",))),
        ("prog-java-rw-csv-buffered", "Java data read/write: BufferedReader/BufferedWriter streaming CSV transformer in Java NIO.",
         "Write a Java method `long copyActiveCsv(Path src, Path dst) throws IOException` using `Files.newBufferedReader` and `Files.newBufferedWriter` with UTF-8 to copy header plus rows ending with `,active`. Return code only.",
         ("newbufferedreader", "newbufferedwriter", "utf_8"), (("while",),)),
        ("prog-java-rw-atomic-move", "Java data read/write: atomic file write with FileChannel.force(true) and ATOMIC_MOVE.",
         "Write a Java method `void atomicWrite(Path target, byte[] data) throws IOException` writing to a temp sibling via `FileChannel`, calling `channel.force(true)`, and moving with `StandardCopyOption.ATOMIC_MOVE, StandardCopyOption.REPLACE_EXISTING`. Return code only.",
         ("filechannel", "force(true)", "atomic_move", "replace_existing"), (("files.move",),)),
        ("prog-java-rw-binary-datastream", "Java data read/write: DataOutputStream/DataInputStream length-prefixed binary record I/O.",
         "Write Java methods `void writeRecord(DataOutputStream out, byte[] payload)` and `byte[] readRecord(DataInputStream in)` writing a 4-byte length with `writeInt` and reading with `readInt`/`readFully`. Return code only.",
         ("dataoutputstream", "datainputstream", "writeint", "readfully"), (("readint",),)),
        ("prog-java-rw-gzip-io", "Java data read/write: GZIPOutputStream and GZIPInputStream UTF-8 text read/write helper.",
         "Write Java methods `void writeGzipText(Path p, String text)` and `String readGzipText(Path p)` using `GZIPOutputStream` and `GZIPInputStream` inside try-with-resources blocks. Return code only.",
         ("gzipoutputstream", "gzipinputstream", "try ("), (("utf_8", "utf-8"),)),
        ("prog-java-rw-ndjson-stream", "Java data read/write: Files.lines() streaming NDJSON line processor with Writer output.",
         "Write a Java method `long filterNdjson(Path inPath, Path outPath, Predicate<String> keep) throws IOException` streaming lines via `try (Stream<String> lines = Files.lines(inPath); BufferedWriter w = Files.newBufferedWriter(outPath))`. Return code only.",
         ("files.lines", "newbufferedwriter", "try ("), (("newline", "\\n"),)),
        ("prog-java-rw-wal-crc32", "Java data read/write: append-only WAL file writer/reader verifying CRC32 checksums in Java.",
         "Write Java methods `void appendWal(Path wal, byte[] entry)` and `List<byte[]> readWal(Path wal)` storing `[int len][long crc32][bytes]` using `java.util.zip.CRC32` and verifying each record on read. Return code only.",
         ("crc32", "getvalue()", "update("), (("datainputstream", "bytebuffer"),)),
        ("prog-java-rw-properties-rw", "Java data read/write: safe Properties file loader and atomic writer in Java.",
         "Write Java methods `Properties loadConfig(Path path)` and `void saveConfig(Path path, Properties props)` using `Files.newBufferedReader` / `Files.newBufferedWriter` with UTF-8 and `props.load` / `props.store`. Return code only.",
         ("properties", ".load(", ".store("), (("newbufferedreader", "newinputstream"),)),
    ])


def _rw_nodejs(label: str) -> list[dict[str, Any]]:
    return _pack(label, [
        ("prog-node-rw-pg-param-upsert", "Node.js data read/write: parameterized PostgreSQL upsert and lookup using pg Pool.",
         "Write async Node.js functions `upsertNote(pool, id, body)` and `getNote(pool, id)` using `pool.query` with `$1, $2` placeholders and `INSERT ... ON CONFLICT (id) DO UPDATE`. Return code only.",
         ("pool.query", "on conflict", "$1", "$2"), (("async function", "async ("),)),
        ("prog-node-rw-pg-tx-client", "Node.js data read/write: PostgreSQL transaction with BEGIN/COMMIT/ROLLBACK and client.release().",
         "Write an async Node.js function `transferStock(pool, sku, fromWh, toWh, qty)` acquiring `const client = await pool.connect()`, executing `BEGIN`, updating both rows, `COMMIT`, `ROLLBACK` on error, and `client.release()` in `finally`. Return code only.",
         ("pool.connect()", "begin", "commit", "rollback", "client.release()"), (("finally",),)),
        ("prog-node-rw-ndjson-stream", "Node.js data read/write: streaming NDJSON reader/writer using readline and fs.createWriteStream.",
         "Write an async Node.js function `filterNdjson(srcPath, dstPath, predicate)` streaming lines with `readline.createInterface` over `fs.createReadStream` and writing matching `JSON.stringify(obj) + '\\n'` lines to `fs.createWriteStream`. Return code only.",
         ("createinterface", "createreadstream", "createwritestream", "json.parse", "json.stringify"), (("for await",),)),
        ("prog-node-rw-atomic-fsync", "Node.js data read/write: atomic file write with FileHandle.sync() and fs.promises.rename().",
         "Write an async Node.js function `atomicWriteFile(filePath, content)` opening a temp file via `fs.open`, calling `fh.writeFile`, `await fh.sync()`, `await fh.close()`, and `await fs.rename(tmpPath, filePath)`. Return code only.",
         ("fh.sync", "rename(", "close("), (("async function", "async ("),)),
        ("prog-node-rw-csv-pipeline", "Node.js data read/write: backpressure-safe CSV Transform stream with stream/promises pipeline.",
         "Write an async Node.js function `transformCsv(srcPath, dstPath)` using `stream/promises` `pipeline` with `fs.createReadStream`, a `Transform` stream normalizing rows, and `fs.createWriteStream`. Return code only.",
         ("pipeline(", "transform", "createreadstream", "createwritestream"), (("async",),)),
        ("prog-node-rw-gzip-pipeline", "Node.js data read/write: streaming gzip compress and decompress files via zlib and pipeline.",
         "Write async Node.js functions `compressFile(src, dst)` and `decompressFile(src, dst)` using `zlib.createGzip()`, `zlib.createGunzip()`, and `stream/promises` `pipeline`. Return code only.",
         ("creategzip", "creategunzip", "pipeline("), (("createreadstream",), ("createwritestream",))),
        ("prog-node-rw-binary-buffer", "Node.js data read/write: length-prefixed binary Buffer frame encoder and decoder.",
         "Write Node.js functions `encodeFrame(buf)` using `Buffer.allocUnsafe(4)` + `writeUInt32BE` and `decodeFrames(chunk)` reading `readUInt32BE` length prefixes across concatenated frames. Return code only.",
         ("writeuint32be", "readuint32be", "buffer."), (("encodeframe",), ("decodeframes",))),
        ("prog-node-rw-sqlite-batch", "Node.js data read/write: synchronous transactional batch write using node:sqlite or better-sqlite3.",
         "Write a Node.js function `bulkUpsert(db, rows)` preparing a parameterized `INSERT ... ON CONFLICT DO UPDATE` statement inside `BEGIN` / `COMMIT` (with `ROLLBACK` on error). Return code only.",
         ("prepare(", "on conflict", "begin", "commit", "rollback"), (("bulkupsert",),)),
        ("prog-node-rw-wal-append", "Node.js data read/write: append-only JSON log writer with fs.promises.appendFile and fsync.",
         "Write async Node.js functions `appendJournal(path, entry)` and `readJournal(path)` appending CRC/newline-framed JSON entries with `open(..., 'a')` + `sync()` and ignoring a truncated last line on read. Return code only.",
         ("appendjournal", "readjournal", "json.stringify", "json.parse"), (("sync(", "datasync("),)),
        ("prog-node-rw-keyset-export", "Node.js data read/write: paginated PostgreSQL keyset exporter streaming rows to a file.",
         "Write an async Node.js function `exportEvents(pool, outPath, pageSize = 500)` looping `WHERE id > $1 ORDER BY id ASC LIMIT $2` until `rows.length === 0`, writing each row to a write stream with backpressure handling. Return code only.",
         ("pool.query", "order by id", "limit", "createwritestream"), (("while",),)),
    ])


def _rw_javascript(label: str) -> list[dict[str, Any]]:
    return _pack(label, [
        ("prog-js-rw-indexeddb-crud", "JavaScript data read/write: IndexedDB async put and get wrapper with readwrite/readonly transactions.",
         "Write JavaScript functions `idbPut(db, storeName, record)` and `idbGet(db, storeName, key)` wrapping `db.transaction(storeName, 'readwrite')` and `'readonly'` in Promises with `onsuccess`/`onerror`. Return code only.",
         ("db.transaction", "readwrite", "readonly", "objectstore", "new promise"), (("onsuccess",), ("onerror",))),
        ("prog-js-rw-indexeddb-cursor", "JavaScript data read/write: IndexedDB cursor range reader iterating records via IDBKeyRange.",
         "Write an async JavaScript function `idbQueryRange(db, storeName, lower, upper)` opening a cursor with `IDBKeyRange.bound(lower, upper)` and collecting matching values until `cursor` is null. Return code only.",
         ("idbkeyrange.bound", "opencursor", "cursor.continue"), (("new promise", "async"),)),
        ("prog-js-rw-localstorage-ttl", "JavaScript data read/write: localStorage JSON read/write wrapper with TTL expiration and quota guard.",
         "Write JavaScript functions `writeCached(key, value, ttlMs)` and `readCached(key)` storing `{ value, expiresAt }` via `localStorage.setItem` / `getItem`, deleting expired entries, and catching `QuotaExceededError`. Return code only.",
         ("localstorage.setitem", "localstorage.getitem", "localstorage.removeitem", "json.parse", "json.stringify"), (("expiresat", "date.now()"),)),
        ("prog-js-rw-csv-parse-format", "JavaScript data read/write: RFC 4180 CSV serializer and parser supporting quoted commas and escaped quotes.",
         "Write JavaScript functions `serializeCsv(headers, rows)` escaping commas/quotes (`\"\"`) and `parseCsv(text)` parsing quoted fields into an array of objects. Return code only.",
         ("function serializecsv", "function parsecsv", "headers"), (("replace", "split", "push"),)),
        ("prog-js-rw-ndjson-stream", "JavaScript data read/write: Web Streams TransformStream parsing chunked NDJSON from fetch().",
         "Write a JavaScript function `createNdjsonParser()` returning a `new TransformStream` that buffers partial chunks across reads, splits on `'\\n'`, and enqueues `JSON.parse(line)` objects in `transform` and `flush`. Return code only.",
         ("new transformstream", "transform(", "flush(", "json.parse"), (("controller.enqueue",),)),
        ("prog-js-rw-binary-dataview", "JavaScript data read/write: DataView binary record encoder and decoder using big-endian layout.",
         "Write JavaScript functions `encodeSensorPacket(id, timestampMs, tempC)` and `decodeSensorPacket(arrayBuffer)` using `DataView` (`setUint32`, `setBigUint64`, `setFloat32` and matching `get*` methods in big-endian). Return code only.",
         ("new dataview", "setuint32", "getuint32", "setfloat32", "getfloat32"), (("arraybuffer",),)),
        ("prog-js-rw-opfs-file-io", "JavaScript data read/write: Origin Private File System (OPFS) async file read and write helper.",
         "Write async JavaScript functions `writeOpfsText(filename, text)` and `readOpfsText(filename)` using `navigator.storage.getDirectory()`, `getFileHandle(filename, { create: true })`, `createWritable()`, and `getFile().text()`. Return code only.",
         ("navigator.storage.getdirectory", "getfilehandle", "createwritable", "getfile"), (("close()",),)),
        ("prog-js-rw-cache-api-rw", "JavaScript data read/write: browser Cache API JSON read/write helper with ETag metadata.",
         "Write async JavaScript functions `putJsonCache(cacheName, url, data)` and `getJsonCache(cacheName, url)` using `caches.open(cacheName)`, `cache.put(url, new Response(...))`, and `cache.match(url)`. Return code only.",
         ("caches.open", "cache.put", "cache.match", "new response"), (("application/json",),)),
        ("prog-js-rw-compression-stream", "JavaScript data read/write: Web CompressionStream/DecompressionStream gzip round-trip helper.",
         "Write async JavaScript functions `gzipString(text)` and `gunzipBytes(bytes)` using `new CompressionStream('gzip')` and `new DecompressionStream('gzip')` with `TextEncoder`/`TextDecoder`. Return code only.",
         ("compressionstream", "decompressionstream", "gzip"), (("textencoder", "new response"),)),
        ("prog-js-rw-fetch-cursor-sync", "JavaScript data read/write: async generator paginating a cursor API and batch-writing to a sink.",
         "Write an `async function* fetchAllPages(baseUrl)` fetching `?cursor=...` pages with `fetch()`, yielding items until `nextCursor` is null, plus `syncToSink(baseUrl, writeBatch)` writing in batches of 50. Return code only.",
         ("async function*", "fetch(", "yield", "nextcursor"), (("50",),)),
    ])


def _rw_groovy(label: str) -> list[dict[str, Any]]:
    return _pack(label, [
        ("prog-groovy-rw-sql-upsert", "Groovy data read/write: groovy.sql.Sql parameterized upsert and row lookup.",
         "Write Groovy methods `void upsertNote(groovy.sql.Sql sql, String id, String body)` and `Map findNote(groovy.sql.Sql sql, String id)` using `sql.execute(...)` with `ON CONFLICT` and `sql.firstRow(...)` with GString/list parameters. Return code only.",
         ("groovy.sql.sql", "on conflict", "firstrow"), (("sql.execute",),)),
        ("prog-groovy-rw-sql-tx-batch", "Groovy data read/write: groovy.sql.Sql.withTransaction and withBatch bulk insert.",
         "Write a Groovy method `void importItems(groovy.sql.Sql sql, List<Map> items)` using `sql.withTransaction` and `sql.withBatch(100, 'INSERT INTO items (sku, qty) VALUES (?, ?)')` to safely insert rows in batches. Return code only.",
         ("withtransaction", "withbatch", "insert into items"), (("addbatch",),)),
        ("prog-groovy-rw-sql-eachrow", "Groovy data read/write: streaming large SQL result set to CSV using sql.eachRow and withWriter.",
         "Write a Groovy method `void exportToCsv(groovy.sql.Sql sql, File outFile)` combining `outFile.withWriter('UTF-8')` and `sql.eachRow('SELECT id, name, status FROM tasks ORDER BY id')` to stream CSV rows. Return code only.",
         ("eachrow", "withwriter", "utf-8"), (("from tasks",),)),
        ("prog-groovy-rw-ndjson-file", "Groovy data read/write: streaming NDJSON file reader and writer with JsonSlurper/JsonOutput.",
         "Write Groovy methods `List<Map> readNdjson(File f)` and `void writeNdjson(File f, List<Map> rows)` using `JsonSlurper`, `JsonOutput.toJson`, `eachLine`, and `withWriter`. Return code only.",
         ("jsonslurper", "jsonoutput.tojson", "withwriter", "eachline"), (("utf-8", "writeline", "\\n"),)),
        ("prog-groovy-rw-atomic-write", "Groovy data read/write: crash-safe atomic file write using Files.move with ATOMIC_MOVE.",
         "Write a Groovy method `void atomicWriteText(Path target, String content)` writing to a sibling temporary file, syncing via `FileChannel.force(true)`, and moving with `StandardCopyOption.ATOMIC_MOVE, StandardCopyOption.REPLACE_EXISTING`. Return code only.",
         ("atomic_move", "replace_existing", "files.move"), (("force(true)", "createtempfile"),)),
        ("prog-groovy-rw-gzip-stream", "Groovy data read/write: reading and writing gzipped UTF-8 text files in Groovy.",
         "Write Groovy methods `void writeGzip(File f, String text)` and `String readGzip(File f)` using `GZIPOutputStream` and `GZIPInputStream` with `withCloseable`. Return code only.",
         ("gzipoutputstream", "gzipinputstream", "withcloseable"), (("utf-8",),)),
        ("prog-groovy-rw-binary-frames", "Groovy data read/write: DataOutputStream/DataInputStream framed binary record read/write in Groovy.",
         "Write Groovy methods `void writeFrames(File f, List<byte[]> frames)` and `List<byte[]> readFrames(File f)` storing 4-byte lengths with `writeInt` and reading with `readInt`/`readFully`. Return code only.",
         ("dataoutputstream", "datainputstream", "writeint", "readfully"), (("readint",),)),
        ("prog-groovy-rw-properties-io", "Groovy data read/write: loading and updating a .properties file cleanly in Groovy.",
         "Write Groovy methods `Properties loadProps(File f)` and `void updateProp(File f, String k, String v)` loading via `withInputStream`, updating the key, and storing via `withOutputStream`. Return code only.",
         ("properties", "withinputstream", "withoutputstream"), ((".load(",), (".store(",))),
        ("prog-groovy-rw-xml-read-write", "Groovy data read/write: XmlSlurper reading and MarkupBuilder writing a structured XML inventory file.",
         "Write Groovy methods `List<Map> readCatalogXml(File f)` using `XmlSlurper` and `String writeCatalogXml(List<Map> items)` using `MarkupBuilder` over a `StringWriter`. Return code only.",
         ("xmlslurper", "markupbuilder", "stringwriter"), (("items",),)),
        ("prog-groovy-rw-wal-journal", "Groovy data read/write: append-only CRC32-checked journal file reader and writer in Groovy.",
         "Write Groovy methods `void appendEntry(File logFile, String line)` and `List<String> readValidEntries(File logFile)` storing `<crc32>|<line>` lines and skipping corrupted lines on read. Return code only.",
         ("crc32", "append", "eachline"), (("getvalue()",),)),
    ])


def _rw_c(label: str) -> list[dict[str, Any]]:
    return _pack(label, [
        ("prog-c-rw-sqlite-param", "C data read/write: SQLite3 parameterized prepare/bind/step upsert and select helper.",
         "Write C functions `int db_upsert_kv(sqlite3 *db, const char *k, const char *v)` using `sqlite3_prepare_v2`, `sqlite3_bind_text`, `sqlite3_step`, and `sqlite3_finalize` with `ON CONFLICT(k) DO UPDATE`. Return code only.",
         ("sqlite3_prepare_v2", "sqlite3_bind_text", "sqlite3_step", "sqlite3_finalize"), (("on conflict",),)),
        ("prog-c-rw-sqlite-tx-batch", "C data read/write: SQLite3 explicit BEGIN/COMMIT/ROLLBACK batch insert loop.",
         "Write a C function `int db_insert_batch(sqlite3 *db, const int *ids, const char **names, size_t n)` wrapping prepared `INSERT` statements in `BEGIN TRANSACTION` / `COMMIT` with `sqlite3_reset` and `ROLLBACK` on failure. Return code only.",
         ("begin", "commit", "rollback", "sqlite3_reset"), (("sqlite3_prepare_v2",),)),
        ("prog-c-rw-atomic-fsync", "C data read/write: POSIX atomic file write with open(O_CREAT|O_EXCL), write loop, fsync, and rename.",
         "Write a C function `int atomic_write_file(const char *path, const void *buf, size_t len)` writing to a temp path, handling short `write()` calls, calling `fsync(fd)`, closing, and atomically calling `rename(tmp, path)`. Return code only.",
         ("fsync(", "rename(", "write("), (("o_creat", "mkstemp"),)),
        ("prog-c-rw-full-read-write", "C data read/write: EINTR-safe full read_all/write_all POSIX file descriptor helpers.",
         "Write C functions `ssize_t write_all(int fd, const void *buf, size_t len)` and `ssize_t read_exact(int fd, void *buf, size_t len)` handling partial transfers and retrying on `errno == EINTR`. Return code only.",
         ("write_all", "read_exact", "eintr", "errno"), (("write(",), ("read(",))),
        ("prog-c-rw-binary-record-io", "C data read/write: portable fixed-width big-endian binary record writer and reader.",
         "Write C functions `int write_sensor_rec(FILE *fp, uint32_t id, uint64_t ts, int32_t millic)` and `int read_sensor_rec(...)` serializing fields in explicit big-endian byte order with `fwrite`/`fread` (no raw struct dump). Return code only.",
         ("fwrite(", "fread(", "uint32_t", "uint64_t"), ((">>", "<<"),)),
        ("prog-c-rw-csv-line-stream", "C data read/write: streaming CSV reader/writer using fgets and field escaping in C.",
         "Write C functions `int csv_write_field(FILE *fp, const char *s)` escaping quotes/commas and `int copy_csv_filtered(FILE *in, FILE *out)` streaming lines with `fgets` without unbounded allocation. Return code only.",
         ("fgets(", "fputc", "file *"), (("csv_write_field",),)),
        ("prog-c-rw-mmap-readonly", "C data read/write: POSIX mmap read-only file scan with fstat and munmap cleanup.",
         "Write a C function `int count_newlines_mmap(const char *path, size_t *out_count)` using `open`, `fstat`, `mmap(..., PROT_READ, MAP_PRIVATE, fd, 0)`, counting `'\\n'`, and cleaning up with `munmap` and `close`. Return code only.",
         ("mmap(", "prot_read", "munmap(", "fstat("), (("map_private",),)),
        ("prog-c-rw-wal-crc32", "C data read/write: append-only binary WAL record writer/reader with length and CRC32 check.",
         "Write C functions `int wal_append(FILE *fp, const uint8_t *data, uint32_t len)` and `int wal_read_next(FILE *fp, uint8_t *buf, uint32_t cap, uint32_t *out_len)` storing `[len][crc32][payload]` and validating CRC32 on read. Return code only.",
         ("wal_append", "wal_read_next", "fwrite(", "fread("), (("crc",),)),
        ("prog-c-rw-flock-config", "C data read/write: POSIX flock() exclusive-locked counter file read-modify-write.",
         "Write a C function `int increment_locked_counter(const char *path, long *new_val)` opening a file, acquiring `flock(fd, LOCK_EX)`, reading the integer, rewriting via `lseek` + `ftruncate`, calling `fsync`, and unlocking `LOCK_UN`. Return code only.",
         ("flock(", "lock_ex", "ftruncate(", "lseek("), (("lock_un", "close("),)),
        ("prog-c-rw-libpq-param", "C data read/write: libpq PQexecParams parameterized PostgreSQL insert/select helper.",
         "Write a C function `int pg_upsert_device(PGconn *conn, const char *id, const char *status)` using `PQexecParams` with `$1, $2` placeholders and checking `PQresultStatus` + calling `PQclear`. Return code only.",
         ("pqexecparams", "pqresultstatus", "pqclear"), (("on conflict", "$1"),)),
    ])


def _rw_cpp(label: str) -> list[dict[str, Any]]:
    return _pack(label, [
        ("prog-cpp-rw-sqlite-raii", "C++ data read/write: RAII sqlite3_stmt wrapper with parameterized upsert and fetch.",
         "Write a C++ class `StmtGuard` (wrapping `sqlite3_stmt*` with `sqlite3_finalize` in destructor) and a function `upsertSetting(sqlite3* db, std::string_view k, std::string_view v)` using `sqlite3_bind_text`. Return code only.",
         ("sqlite3_stmt", "sqlite3_finalize", "sqlite3_bind_text", "on conflict"), (("class stmtguard", "struct stmtguard"),)),
        ("prog-cpp-rw-atomic-fs", "C++ data read/write: std::filesystem atomic file write via temp file, flush, and rename.",
         "Write a C++ function `void atomicWriteText(const std::filesystem::path& target, std::string_view text)` writing to a temp path via `std::ofstream`, checking stream errors, and calling `std::filesystem::rename`. Return code only.",
         ("std::filesystem::path", "std::ofstream", "std::filesystem::rename"), (("atomicwritetext",),)),
        ("prog-cpp-rw-binary-stream", "C++ data read/write: std::fstream length-prefixed binary record writer and reader.",
         "Write C++ functions `void writeFrame(std::ostream& out, std::span<const std::byte> data)` and `std::optional<std::vector<std::byte>> readFrame(std::istream& in)` storing a big-endian `uint32_t` length prefix. Return code only.",
         ("std::ostream", "std::istream", "uint32_t", "write("), (("read(",),)),
        ("prog-cpp-rw-csv-stream", "C++ data read/write: streaming std::ifstream/std::ofstream CSV filter preserving quoted fields.",
         "Write a C++ function `size_t filterCsv(const std::filesystem::path& inPath, const std::filesystem::path& outPath)` reading lines with `std::getline`, parsing CSV columns, and writing matching escaped rows. Return code only.",
         ("std::ifstream", "std::ofstream", "std::getline"), (("filtercsv",),)),
        ("prog-cpp-rw-ndjson-io", "C++ data read/write: streaming line-by-line NDJSON file reader/writer with error count.",
         "Write a C++ function `size_t transformLines(const std::filesystem::path& src, const std::filesystem::path& dst, std::function<std::optional<std::string>(std::string_view)> fn)` using `std::ifstream`/`std::ofstream` and `std::getline`. Return code only.",
         ("std::ifstream", "std::ofstream", "std::getline", "std::optional"), (("transformlines",),)),
        ("prog-cpp-rw-wal-journal", "C++ data read/write: append-only binary WAL class with CRC32 verification and recovery.",
         "Write a C++ class `WalJournal` with `append(std::span<const uint8_t>)` and `replay()` writing `[uint32_t len][uint32_t crc][bytes]` to `std::fstream` and stopping cleanly on partial tail records. Return code only.",
         ("class waljournal", "append(", "replay("), (("crc",), ("fstream", "ofstream"))),
        ("prog-cpp-rw-buffered-writer", "C++ data read/write: RAII buffered binary file writer flushing automatically on destroy.",
         "Write a C++ class `BufferedWriter` accumulating bytes into an internal `std::vector<uint8_t>` buffer, flushing to `std::ostream` when full and in `~BufferedWriter()` with explicit `flush()`. Return code only.",
         ("class bufferedwriter", "~bufferedwriter", "flush("), (("std::vector",), ("std::ostream", "ofstream"))),
        ("prog-cpp-rw-kv-log-index", "C++ data read/write: Bitcask-style append-only KV store with in-memory file offset index.",
         "Write a C++ class `LogKvStore` storing `(key, value)` records sequentially in a file and maintaining `std::unordered_map<std::string, std::streampos>` for `put` and `get` via `seekg`/`seekp`. Return code only.",
         ("class logkvstore", "unordered_map", "seekg", "put("), (("get(",),)),
        ("prog-cpp-rw-ini-config-rw", "C++ data read/write: INI section/key config file parser and writer in standard C++.",
         "Write C++ functions `IniMap readIni(std::istream& in)` and `void writeIni(std::ostream& out, const IniMap& data)` handling `[section]` headers, `key = value` lines, and `#` comments. Return code only.",
         ("readini", "writeini", "std::istream", "std::ostream"), (("getline",),)),
        ("prog-cpp-rw-pqxx-tx", "C++ data read/write: libpqxx transactional parameterized upsert and query helper.",
         "Write a C++ function `void recordMetric(pqxx::connection& conn, const std::string& host, double val)` using `pqxx::work tx(conn)`, `tx.exec_params(...)` (or `tx.exec(...)`) with `$1, $2`, and `tx.commit()`. Return code only.",
         ("pqxx::work", "commit()", "$1", "$2"), (("pqxx::connection",),)),
    ])


def _rw_embedded(label: str) -> list[dict[str, Any]]:
    return _pack(label, [
        ("prog-emb-rw-eeprom-crc-cfg", "Embedded C data read/write: dual-slot EEPROM config read/write with magic, sequence, and CRC32.",
         "Write Embedded C functions `bool cfg_load(config_t *out)` and `bool cfg_save(const config_t *cfg)` storing config across two ping-pong EEPROM slots with magic header, monotonic sequence number, and CRC32 fallback to the last valid slot. Return code only.",
         ("cfg_load", "cfg_save", "crc", "uint32_t"), (("slot", "seq"),)),
        ("prog-emb-rw-nor-flash-page", "Embedded C data read/write: SPI NOR flash page-aligned write splitting across 256-byte page boundaries.",
         "Write an Embedded C function `int nor_flash_write(uint32_t addr, const uint8_t *buf, size_t len)` splitting arbitrary writes so no single `nor_page_program()` crosses a 256-byte page boundary, waiting for WIP clear after each page. Return code only.",
         ("nor_flash_write", "256", "uint32_t", "uint8_t"), (("while",),)),
        ("prog-emb-rw-flash-ring-log", "Embedded C data read/write: wear-leveled circular flash log over N erase sectors.",
         "Write Embedded C functions `int flog_append(flog_t *log, const void *rec, size_t len)` and `int flog_read(const flog_t *log, uint32_t idx, void *out)` erasing the next sector before wrapping around in NOR flash. Return code only.",
         ("flog_append", "flog_read", "erase", "uint32_t"), (("sector",),)),
        ("prog-emb-rw-i2c-eeprom-rw", "Embedded C data read/write: I2C EEPROM multi-byte write with page boundary and ACK polling.",
         "Write Embedded C functions `int eeprom_write(uint16_t mem_addr, const uint8_t *data, size_t len)` and `int eeprom_read(uint16_t mem_addr, uint8_t *data, size_t len)` respecting EEPROM page size and polling for write-cycle completion. Return code only.",
         ("eeprom_write", "eeprom_read", "uint16_t", "uint8_t"), (("page",),)),
        ("prog-emb-rw-sd-block-cache", "Embedded C data read/write: single-sector 512-byte SD card read-modify-write block cache.",
         "Write an Embedded C struct `sd_cache_t` with `sd_cache_read` and `sd_cache_write` caching one 512-byte LBA sector in RAM with a `dirty` flag and explicit `sd_cache_flush`. Return code only.",
         ("512", "dirty", "sd_cache_flush"), (("uint32_t", "lba"),)),
        ("prog-emb-rw-fram-kv-store", "Embedded C data read/write: fixed-record FRAM key-value table with CRC16 per entry.",
         "Write Embedded C functions `int fram_kv_put(uint16_t key, const uint8_t *val, uint8_t len)` and `int fram_kv_get(uint16_t key, uint8_t *val, uint8_t *len)` storing bounded records with CRC16 verification and zero dynamic allocation. Return code only.",
         ("fram_kv_put", "fram_kv_get", "uint16_t", "crc"), (("uint8_t",),)),
        ("prog-emb-rw-uart-cobs-rxtx", "Embedded C data read/write: COBS-framed UART telemetry packet read/write without malloc.",
         "Write Embedded C functions `size_t cobs_encode(const uint8_t *in, size_t len, uint8_t *out)` and `size_t cobs_decode(const uint8_t *in, size_t len, uint8_t *out)` framing packets with `0x00` delimiters. Return code only.",
         ("cobs_encode", "cobs_decode", "uint8_t"), (("0x00", "== 0"),)),
        ("prog-emb-rw-fatfs-csv-log", "Embedded C data read/write: FatFs CSV telemetry logger with f_open, f_printf, and f_sync.",
         "Write an Embedded C function `FRESULT log_sample_csv(FIL *fp, uint32_t ts_ms, int32_t temp_mc)` appending a CSV row with `f_printf` (or `f_write`) and calling `f_sync(fp)` periodically for power-loss resilience. Return code only.",
         ("fresult", "f_sync", "uint32_t"), (("f_printf", "f_write"),)),
        ("prog-emb-rw-flash-tlv-iter", "Embedded C data read/write: power-fail-safe TLV record append and scan in flash memory.",
         "Write Embedded C functions `int tlv_append(uint32_t *write_ptr, uint8_t tag, const uint8_t *val, uint8_t len)` and `int tlv_find_latest(uint32_t base, uint32_t size, uint8_t tag, uint8_t *out)` scanning until `0xFF` erased flash. Return code only.",
         ("tlv_append", "tlv_find_latest", "0xff", "uint32_t"), (("tag",),)),
        ("prog-emb-rw-dma-double-buf", "Embedded C data read/write: DMA ping-pong double buffer transferring ADC blocks to storage.",
         "Write Embedded C code defining two static buffers `uint16_t buf_a[N]` / `uint16_t buf_b[N]`, an ISR half/complete callback setting a `volatile` ready index, and a main-loop consumer flushing the ready half to storage. Return code only.",
         ("volatile", "uint16_t"), (("buf_a", "buf[0]", "buffers[0]"), ("ready", "flag"))),
    ])


def _rw_dotnet(label: str) -> list[dict[str, Any]]:
    return _pack(label, [
        ("prog-dotnet-rw-npgsql-upsert", ".NET (C#) data read/write: Npgsql parameterized async upsert and reader with CancellationToken.",
         "Write async C# methods `Task UpsertSettingAsync(NpgsqlConnection conn, string key, string value, CancellationToken ct)` and `Task<string?> GetSettingAsync(...)` using `NpgsqlCommand`, `Parameters.AddWithValue`, and `ON CONFLICT (key) DO UPDATE`. Return code only.",
         ("npgsqlconnection", "npgsqlcommand", "on conflict", "cancellationtoken"), (("executenonqueryasync",), ("parameters.addwithvalue", "parameters.add"))),
        ("prog-dotnet-rw-ado-tx-batch", ".NET (C#) data read/write: ADO.NET transactional batch write using BeginTransactionAsync and RollbackAsync.",
         "Write an async C# method `Task SaveBatchAsync(DbConnection conn, IEnumerable<SensorItem> items, CancellationToken ct)` using `await using var tx = await conn.BeginTransactionAsync(ct)`, committing on success and rolling back on exception. Return code only.",
         ("begintransactionasync", "commitasync", "rollbackasync", "cancellationtoken"), (("await using", "using"),)),
        ("prog-dotnet-rw-sqlite-param", ".NET (C#) data read/write: Microsoft.Data.Sqlite parameterized CRUD read and write helper.",
         "Write async C# methods `Task SaveNoteAsync(SqliteConnection conn, string id, string body)` and `Task<string?> ReadNoteAsync(SqliteConnection conn, string id)` using `SqliteCommand` with `$id`/`$body` parameters and `ExecuteScalarAsync`. Return code only.",
         ("sqliteconnection", "sqlitecommand", "parameters.addwithvalue", "executescalarasync"), (("executenonqueryasync",),)),
        ("prog-dotnet-rw-atomic-file", ".NET (C#) data read/write: atomic file write with FileStream.Flush(true) and File.Move overwrite.",
         "Write a C# method `void AtomicWriteAllBytes(string path, byte[] data)` writing to a temp sibling file with `FileStream`, calling `fs.Flush(flushToDisk: true)`, and replacing via `File.Move(tmp, path, overwrite: true)`. Return code only.",
         ("filestream", "flush(true)", "file.move", "overwrite: true"), (("atomicwriteallbytes",),)),
        ("prog-dotnet-rw-ndjson-async", ".NET (C#) data read/write: IAsyncEnumerable streaming NDJSON reader/writer with System.Text.Json.",
         "Write C# methods `async IAsyncEnumerable<T> ReadNdjsonAsync<T>(string path)` and `Task WriteNdjsonAsync<T>(string path, IAsyncEnumerable<T> items)` using `StreamReader`/`StreamWriter` and `JsonSerializer`. Return code only.",
         ("iasyncenumerable", "jsonserializer", "streamreader", "streamwriter"), (("yield return",),)),
        ("prog-dotnet-rw-csv-stream", ".NET (C#) data read/write: streaming UTF-8 CSV reader and writer using StreamReader/StreamWriter.",
         "Write an async C# method `Task<int> FilterCsvAsync(string srcPath, string dstPath, Func<string[], bool> predicate)` streaming line-by-line with `ReadLineAsync()` and `WriteLineAsync()` without loading the whole file. Return code only.",
         ("streamreader", "streamwriter", "readlineasync", "writelineasync"), (("async task",),)),
        ("prog-dotnet-rw-gzip-stream", ".NET (C#) data read/write: GZipStream async compress and decompress file helpers in C#.",
         "Write async C# methods `Task CompressFileAsync(string src, string dst)` and `Task DecompressFileAsync(string src, string dst)` using `GZipStream` (`CompressionMode.Compress` / `Decompress`) and `CopyToAsync`. Return code only.",
         ("gzipstream", "compressionmode.compress", "compressionmode.decompress", "copytoasync"), (("filestream", "file.open"),)),
        ("prog-dotnet-rw-binary-reader", ".NET (C#) data read/write: BinaryPrimitives big-endian length-prefixed binary record I/O.",
         "Write C# methods `void WriteFrame(Stream s, ReadOnlySpan<byte> payload)` and `byte[]? ReadFrame(Stream s)` using `BinaryPrimitives.WriteUInt32BigEndian` and `BinaryPrimitives.ReadUInt32BigEndian` with `ReadExactly`. Return code only.",
         ("binaryprimitives", "writeuint32bigendian", "readuint32bigendian"), (("readexactly", "read("),)),
        ("prog-dotnet-rw-wal-crc32", ".NET (C#) data read/write: append-only WAL writer and reader verifying System.IO.Hashing.Crc32.",
         "Write a C# class `WalStore` with `Append(ReadOnlySpan<byte> data)` and `IEnumerable<byte[]> Replay()` storing `[len][crc32][bytes]` using `Crc32.HashToUInt32` and stopping cleanly on truncated tail records. Return code only.",
         ("class walstore", "crc32", "append(", "replay("), (("filestream", "stream"),)),
        ("prog-dotnet-rw-keyset-export", ".NET (C#) data read/write: keyset-paginated DbDataReader exporter writing records to JSONL.",
         "Write an async C# method `Task ExportOrdersAsync(DbConnection conn, string outPath, int pageSize = 500, CancellationToken ct = default)` looping `WHERE id > @afterId ORDER BY id ASC LIMIT @limit` and streaming rows to a `StreamWriter`. Return code only.",
         ("order by id", "streamwriter", "executereaderasync", "cancellationtoken"), (("while",),)),
    ])


def _rw_ruby(label: str) -> list[dict[str, Any]]:
    return _pack(label, [
        ("prog-ruby-rw-pg-param-upsert", "Ruby data read/write: pg gem exec_params parameterized PostgreSQL upsert and lookup.",
         "Write Ruby methods `upsert_setting(conn, key, val)` and `fetch_setting(conn, key)` using `conn.exec_params` with `$1, $2` placeholders and `INSERT ... ON CONFLICT (key) DO UPDATE`. Return code only.",
         ("def upsert_setting", "def fetch_setting", "exec_params", "on conflict"), (("$1",),)),
        ("prog-ruby-rw-pg-transaction", "Ruby data read/write: pg gem conn.transaction atomic multi-row inventory transfer.",
         "Write a Ruby method `transfer_inventory(conn, sku, from_wh, to_wh, qty)` using `conn.transaction do |tx|` to lock/update source (`qty >= $2`), raise if `cmd_tuples == 0` (rolling back), and credit destination. Return code only.",
         ("def transfer_inventory", ".transaction", "exec_params", "cmd_tuples"), (("raise",),)),
        ("prog-ruby-rw-csv-stream", "Ruby data read/write: streaming CSV filter/transform using Ruby stdlib CSV.foreach and CSV.open.",
         "Write a Ruby method `filter_csv(src_path, dst_path, min_qty)` using `CSV.open(dst_path, 'w')` and `CSV.foreach(src_path, headers: true)` to stream matching rows without loading the whole file. Return code only.",
         ("def filter_csv", "csv.foreach", "csv.open", "headers: true"), (("<<",),)),
        ("prog-ruby-rw-ndjson-io", "Ruby data read/write: streaming NDJSON reader and writer in Ruby using File.foreach and JSON.",
         "Write Ruby methods `each_ndjson(path, &block)` using `File.foreach(path)` + `JSON.parse` and `write_ndjson(path, enum)` writing `JSON.generate(obj)` lines. Return code only.",
         ("def each_ndjson", "def write_ndjson", "json.parse", "file.foreach"), (("json.generate", "to_json"),)),
        ("prog-ruby-rw-atomic-fsync", "Ruby data read/write: atomic file write with Tempfile, flush, fsync, and File.rename.",
         "Write a Ruby method `atomic_write(path, content)` creating a `Tempfile` in `File.dirname(path)`, writing content, calling `tmp.flush` and `tmp.fsync`, closing, and calling `File.rename(tmp.path, path)`. Return code only.",
         ("def atomic_write", "tempfile", "fsync", "file.rename"), (("dirname",),)),
        ("prog-ruby-rw-gzip-stream", "Ruby data read/write: Zlib::GzipWriter and Zlib::GzipReader streaming line read/write.",
         "Write Ruby methods `write_gz_lines(path, lines)` and `read_gz_lines(path)` using `Zlib::GzipWriter.open` and `Zlib::GzipReader.open` in block form. Return code only.",
         ("def write_gz_lines", "def read_gz_lines", "zlib::gzipwriter", "zlib::gzipreader"), (("open(",),)),
        ("prog-ruby-rw-binary-pack", "Ruby data read/write: big-endian length-prefixed binary record I/O via Array#pack and String#unpack1.",
         "Write Ruby methods `write_frame(io, bytes)` using `[bytes.bytesize].pack('N')` and `read_frame(io)` reading 4 bytes with `unpack1('N')` (or `unpack('N').first`) and returning nil on EOF. Return code only.",
         ("def write_frame", "def read_frame", "bytesize"), (("pack('n')", 'pack("n")'), ("unpack",))),
        ("prog-ruby-rw-wal-crc32", "Ruby data read/write: append-only WAL file writer and replay reader with Zlib.crc32 check.",
         "Write Ruby methods `append_wal(path, payload)` and `replay_wal(path)` storing `[len, crc32]` (`pack('NN')`) + payload with `fsync` on append and verifying `Zlib.crc32` on replay. Return code only.",
         ("def append_wal", "def replay_wal", "zlib.crc32"), (("pack(",), ("unpack",))),
        ("prog-ruby-rw-sqlite-param", "Ruby data read/write: sqlite3 gem parameterized upsert and transaction batch insert.",
         "Write a Ruby method `bulk_upsert_notes(db, rows)` wrapping `db.prepare('INSERT INTO notes ... ON CONFLICT(id) DO UPDATE ...')` inside `db.transaction` with `?` parameter bindings. Return code only.",
         ("def bulk_upsert_notes", "db.transaction", "on conflict"), (("prepare(", "execute("),)),
        ("prog-ruby-rw-keyset-export", "Ruby data read/write: keyset-paginated PostgreSQL exporter streaming JSONL records.",
         "Write a Ruby method `export_orders_jsonl(conn, out_path, page_size: 500)` looping `WHERE id > $1 ORDER BY id ASC LIMIT $2` until no rows remain and writing each row with `JSON.generate`. Return code only.",
         ("def export_orders_jsonl", "order by id", "limit", "exec_params"), (("loop", "while"),)),
    ])


def build_data_rw_cases(label: str) -> list[dict[str, Any]]:
    """Return 100 strictly unique multi-language data read/write & persistence scenarios."""
    return (
        _rw_python(label)
        + _rw_java(label)
        + _rw_nodejs(label)
        + _rw_javascript(label)
        + _rw_groovy(label)
        + _rw_c(label)
        + _rw_cpp(label)
        + _rw_embedded(label)
        + _rw_dotnet(label)
        + _rw_ruby(label)
    )
