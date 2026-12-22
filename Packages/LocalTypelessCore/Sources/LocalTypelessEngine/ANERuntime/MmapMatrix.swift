// SPDX-License-Identifier: Apache-2.0

import Foundation

#if canImport(Darwin)
import Darwin
#elseif canImport(Glibc)
import Glibc
#endif

/// Errors thrown while opening or reading a memory-mapped float16 embedding matrix.
public enum MmapMatrixError: Error, LocalizedError, Sendable {
    case openFailed(path: String, errnoCode: Int32)
    case statFailed(path: String, errnoCode: Int32)
    case mmapFailed(path: String, errnoCode: Int32)
    case emptyFile(String)
    case sizeMismatch(detail: String)
    case invalidHeader(String)
    case closed
    case rowOutOfBounds(row: Int, rowCount: Int)

    public var errorDescription: String? {
        switch self {
        case .openFailed(let path, let code):
            return "Failed to open \(path) (errno \(code))."
        case .statFailed(let path, let code):
            return "Failed to stat \(path) (errno \(code))."
        case .mmapFailed(let path, let code):
            return "Failed to mmap \(path) (errno \(code))."
        case .emptyFile(let path):
            return "Embedding file is empty: \(path)."
        case .sizeMismatch(let detail):
            return "Embedding matrix size mismatch: \(detail)"
        case .invalidHeader(let detail):
            return "Invalid NumPy .npy header: \(detail)"
        case .closed:
            return "Memory-mapped matrix has already been closed."
        case .rowOutOfBounds(let row, let rowCount):
            return "Embedding row \(row) out of bounds (0..<\(rowCount))."
        }
    }
}

/// Parsed metadata from a NumPy `.npy` v1.0 / v2.0 / v3.0 header.
public struct NumPyHeader: Equatable, Sendable {
    public let majorVersion: UInt8
    public let minorVersion: UInt8
    public let descr: String
    public let fortranOrder: Bool
    public let shape: [Int]
    public let dataOffset: Int

    public init(
        majorVersion: UInt8,
        minorVersion: UInt8,
        descr: String,
        fortranOrder: Bool,
        shape: [Int],
        dataOffset: Int
    ) {
        self.majorVersion = majorVersion
        self.minorVersion = minorVersion
        self.descr = descr
        self.fortranOrder = fortranOrder
        self.shape = shape
        self.dataOffset = dataOffset
    }
}

/// Read-only POSIX `mmap` view over a row-major little-endian IEEE-754 `float16` matrix.
///
/// Supports both raw headerless `embed.f16` files and NumPy `.npy` v1.0/v2.0/v3.0 `<f2` files.
/// Always unmaps and closes the underlying file descriptor in `close()` and `deinit`.
public final class MmapMatrix: @unchecked Sendable {
    public let rowCount: Int
    public let columnCount: Int
    public let dataOffset: Int
    public let fileSize: Int

    private let lock = NSLock()
    private var mappedBase: UnsafeMutableRawPointer?
    private var fileDescriptor: Int32

    private static let numpyMagic: [UInt8] = [0x93, 0x4E, 0x55, 0x4D, 0x50, 0x59] // "\x93NUMPY"
    private static let maxHeaderInspectionBytes = 65_536

    public var isOpen: Bool {
        lock.lock()
        defer { lock.unlock() }
        return mappedBase != nil
    }

    private init(
        mappedBase: UnsafeMutableRawPointer,
        fileDescriptor: Int32,
        fileSize: Int,
        dataOffset: Int,
        rowCount: Int,
        columnCount: Int
    ) {
        self.mappedBase = mappedBase
        self.fileDescriptor = fileDescriptor
        self.fileSize = fileSize
        self.dataOffset = dataOffset
        self.rowCount = rowCount
        self.columnCount = columnCount
    }

    deinit {
        close()
    }

    /// Explicitly unmaps the region and closes the file descriptor. Safe to call multiple times.
    public func close() {
        lock.lock()
        let base = mappedBase
        let fd = fileDescriptor
        let size = fileSize
        mappedBase = nil
        fileDescriptor = -1
        lock.unlock()

        if let base, size > 0 {
            _ = munmap(base, size)
        }
        if fd >= 0 {
            _ = Self.platformClose(fd)
        }
    }

    // MARK: - Factory Openers

    /// Opens a raw headerless little-endian `float16` matrix of shape `[rows, columns]`.
    public static func openRawFloat16(
        at url: URL,
        columns: Int,
        expectedRows: Int? = nil
    ) throws -> MmapMatrix {
        guard columns > 0 else {
            throw MmapMatrixError.sizeMismatch(detail: "Column count must be positive (got \(columns)).")
        }
        let (base, fd, size) = try mapReadOnly(url: url)
        let rowBytes = columns * MemoryLayout<UInt16>.stride
        guard size % rowBytes == 0 else {
            cleanupMapping(base: base, fd: fd, size: size)
            throw MmapMatrixError.sizeMismatch(
                detail: "File size \(size) is not divisible by row byte width \(rowBytes)."
            )
        }
        let rows = size / rowBytes
        if let expectedRows, rows != expectedRows {
            cleanupMapping(base: base, fd: fd, size: size)
            throw MmapMatrixError.sizeMismatch(
                detail: "Expected \(expectedRows) rows of width \(columns), found \(rows) rows."
            )
        }
        return MmapMatrix(
            mappedBase: base,
            fileDescriptor: fd,
            fileSize: size,
            dataOffset: 0,
            rowCount: rows,
            columnCount: columns
        )
    }

    /// Opens a NumPy `.npy` (v1.0/v2.0/v3.0) C-contiguous `<f2` 2-D matrix.
    public static func openNumPyFloat16(
        at url: URL,
        expectedColumns: Int? = nil,
        expectedRows: Int? = nil
    ) throws -> MmapMatrix {
        let (base, fd, size) = try mapReadOnly(url: url)
        let prefixLen = min(size, maxHeaderInspectionBytes)
        let headerData = Data(bytes: base, count: prefixLen)

        let header: NumPyHeader
        do {
            header = try parseNumPyHeader(headerData)
        } catch {
            cleanupMapping(base: base, fd: fd, size: size)
            throw error
        }

        guard header.descr == "<f2" else {
            cleanupMapping(base: base, fd: fd, size: size)
            throw MmapMatrixError.invalidHeader("Expected dtype '<f2' (little-endian float16), got '\(header.descr)'.")
        }
        guard !header.fortranOrder else {
            cleanupMapping(base: base, fd: fd, size: size)
            throw MmapMatrixError.invalidHeader("Fortran-order arrays are not supported.")
        }
        guard header.shape.count == 2 else {
            cleanupMapping(base: base, fd: fd, size: size)
            throw MmapMatrixError.invalidHeader("Expected 2-D shape, got \(header.shape).")
        }

        let rows = header.shape[0]
        let cols = header.shape[1]
        guard rows > 0, cols > 0 else {
            cleanupMapping(base: base, fd: fd, size: size)
            throw MmapMatrixError.invalidHeader("Shape dimensions must be positive, got \(header.shape).")
        }
        if let expectedColumns, cols != expectedColumns {
            cleanupMapping(base: base, fd: fd, size: size)
            throw MmapMatrixError.sizeMismatch(detail: "Expected \(expectedColumns) columns, found \(cols).")
        }
        if let expectedRows, rows != expectedRows {
            cleanupMapping(base: base, fd: fd, size: size)
            throw MmapMatrixError.sizeMismatch(detail: "Expected \(expectedRows) rows, found \(rows).")
        }

        let (elemCount, overflow1) = rows.multipliedReportingOverflow(by: cols)
        let (dataBytes, overflow2) = elemCount.multipliedReportingOverflow(by: MemoryLayout<UInt16>.stride)
        guard !overflow1, !overflow2,
              header.dataOffset >= 0,
              header.dataOffset <= size,
              size - header.dataOffset >= dataBytes else {
            cleanupMapping(base: base, fd: fd, size: size)
            throw MmapMatrixError.sizeMismatch(
                detail: "File truncated: offset=\(header.dataOffset), size=\(size), expectedDataBytes=\(dataBytes)."
            )
        }

        return MmapMatrix(
            mappedBase: base,
            fileDescriptor: fd,
            fileSize: size,
            dataOffset: header.dataOffset,
            rowCount: rows,
            columnCount: cols
        )
    }

    // MARK: - Pure Header Parser (Unit-Testable)

    /// Parses a NumPy `.npy` v1.0, v2.0, or v3.0 header from raw leading bytes.
    public static func parseNumPyHeader(_ data: Data) throws -> NumPyHeader {
        guard data.count >= 10 else {
            throw MmapMatrixError.invalidHeader("File shorter than 10-byte NumPy header prefix.")
        }

        let bytes = Array(data)
        for i in 0..<numpyMagic.count where bytes[i] != numpyMagic[i] {
            throw MmapMatrixError.invalidHeader("Missing \\x93NUMPY magic bytes.")
        }

        let major = bytes[6]
        let minor = bytes[7]
        let headerLen: Int
        let dictOffset: Int

        switch major {
        case 1:
            headerLen = Int(UInt16(bytes[8]) | (UInt16(bytes[9]) << 8))
            dictOffset = 10
        case 2, 3:
            guard bytes.count >= 12 else {
                throw MmapMatrixError.invalidHeader("Truncated v\(major) header length.")
            }
            let len32 =
                UInt32(bytes[8]) |
                (UInt32(bytes[9]) << 8) |
                (UInt32(bytes[10]) << 16) |
                (UInt32(bytes[11]) << 24)
            headerLen = Int(len32)
            dictOffset = 12
        default:
            throw MmapMatrixError.invalidHeader("Unsupported .npy format version \(major).\(minor).")
        }

        guard headerLen > 0, dictOffset + headerLen <= bytes.count else {
            throw MmapMatrixError.invalidHeader(
                "Header length \(headerLen) exceeds available bytes (\(bytes.count - dictOffset))."
            )
        }

        let dictSlice = bytes[dictOffset..<(dictOffset + headerLen)]
        let dictString: String
        if major >= 3 {
            guard let s = String(bytes: dictSlice, encoding: .utf8) else {
                throw MmapMatrixError.invalidHeader("Invalid UTF-8 in .npy v3 header.")
            }
            dictString = s
        } else {
            guard let s = String(bytes: dictSlice, encoding: .isoLatin1) else {
                throw MmapMatrixError.invalidHeader("Invalid Latin-1 in .npy header.")
            }
            dictString = s
        }

        guard let descr = extractQuotedValue(forKey: "descr", in: dictString) else {
            throw MmapMatrixError.invalidHeader("Missing 'descr' field in header: \(dictString)")
        }
        guard let fortranOrder = extractBoolValue(forKey: "fortran_order", in: dictString) else {
            throw MmapMatrixError.invalidHeader("Missing 'fortran_order' field in header: \(dictString)")
        }
        guard let shape = extractShapeTuple(in: dictString) else {
            throw MmapMatrixError.invalidHeader("Missing or invalid 'shape' field in header: \(dictString)")
        }

        return NumPyHeader(
            majorVersion: major,
            minorVersion: minor,
            descr: descr,
            fortranOrder: fortranOrder,
            shape: shape,
            dataOffset: dictOffset + headerLen
        )
    }

    // MARK: - Bounds-Checked Row Reads

    /// Copies a single row of raw IEEE-754 `float16` bit patterns (`UInt16`) into `destination`.
    public func copyRowUInt16(index row: Int, into destination: UnsafeMutablePointer<UInt16>) throws {
        lock.lock()
        guard let base = mappedBase else {
            lock.unlock()
            throw MmapMatrixError.closed
        }
        guard row >= 0, row < rowCount else {
            lock.unlock()
            throw MmapMatrixError.rowOutOfBounds(row: row, rowCount: rowCount)
        }
        let rowBytes = columnCount * MemoryLayout<UInt16>.stride
        let byteOffset = dataOffset + row * rowBytes
        memcpy(destination, base.advanced(by: byteOffset), rowBytes)
        lock.unlock()
    }

    /// Returns a copied `[UInt16]` row of raw IEEE-754 `float16` bit patterns.
    public func copyRowUInt16(index row: Int) throws -> [UInt16] {
        var result = [UInt16](repeating: 0, count: columnCount)
        try result.withUnsafeMutableBufferPointer { dst in
            guard let ptr = dst.baseAddress else { return }
            try copyRowUInt16(index: row, into: ptr)
        }
        return result
    }

    /// Copies multiple rows sequentially into a flat `[rows.count * columnCount]` buffer.
    public func copyRowsUInt16(indices rows: [Int], into destination: UnsafeMutablePointer<UInt16>) throws {
        lock.lock()
        defer { lock.unlock() }
        guard let base = mappedBase else {
            throw MmapMatrixError.closed
        }
        let rowBytes = columnCount * MemoryLayout<UInt16>.stride
        for (outIndex, row) in rows.enumerated() {
            guard row >= 0, row < rowCount else {
                throw MmapMatrixError.rowOutOfBounds(row: row, rowCount: rowCount)
            }
            let src = base.advanced(by: dataOffset + row * rowBytes)
            let dst = destination.advanced(by: outIndex * columnCount)
            memcpy(dst, src, rowBytes)
        }
    }

    /// Copies multiple rows into a newly allocated flat `[rows.count * columnCount]` array.
    public func copyRowsUInt16(indices rows: [Int]) throws -> [UInt16] {
        guard !rows.isEmpty else { return [] }
        var output = [UInt16](repeating: 0, count: rows.count * columnCount)
        try output.withUnsafeMutableBufferPointer { dst in
            guard let ptr = dst.baseAddress else { return }
            try copyRowsUInt16(indices: rows, into: ptr)
        }
        return output
    }

    #if arch(arm64)
    /// Copies a single row directly as native `Float16` values.
    public func copyRowFloat16(index row: Int) throws -> [Float16] {
        var result = [Float16](repeating: 0, count: columnCount)
        try result.withUnsafeMutableBufferPointer { dst in
            guard let ptr = dst.baseAddress else { return }
            let rawPtr = UnsafeMutableRawPointer(ptr).assumingMemoryBound(to: UInt16.self)
            try copyRowUInt16(index: row, into: rawPtr)
        }
        return result
    }
    #endif

    // MARK: - Private POSIX Helpers

    private static func mapReadOnly(url: URL) throws -> (UnsafeMutableRawPointer, Int32, Int) {
        let path = url.path
        let fd = open(path, O_RDONLY)
        guard fd >= 0 else {
            throw MmapMatrixError.openFailed(path: path, errnoCode: errno)
        }

        var st = stat()
        guard fstat(fd, &st) == 0 else {
            let code = errno
            _ = platformClose(fd)
            throw MmapMatrixError.statFailed(path: path, errnoCode: code)
        }

        let size = Int(st.st_size)
        guard size > 0 else {
            _ = platformClose(fd)
            throw MmapMatrixError.emptyFile(path)
        }

        let mapped = mmap(nil, size, PROT_READ, MAP_PRIVATE, fd, 0)
        guard let mapped, mapped != MAP_FAILED else {
            let code = errno
            _ = platformClose(fd)
            throw MmapMatrixError.mmapFailed(path: path, errnoCode: code)
        }
        return (mapped, fd, size)
    }

    private static func cleanupMapping(base: UnsafeMutableRawPointer, fd: Int32, size: Int) {
        _ = munmap(base, size)
        _ = platformClose(fd)
    }

    private static func platformClose(_ fd: Int32) -> Int32 {
        #if canImport(Darwin)
        return Darwin.close(fd)
        #else
        return Glibc.close(fd)
        #endif
    }

    // MARK: - Header Dict Parsing

    private static func extractQuotedValue(forKey key: String, in text: String) -> String? {
        let pattern = #"['"]"# + NSRegularExpression.escapedPattern(for: key) + #"['"]\s*:\s*['"]([^'"]+)['"]"#
        guard let regex = try? NSRegularExpression(pattern: pattern) else { return nil }
        let range = NSRange(text.startIndex..., in: text)
        guard let match = regex.firstMatch(in: text, range: range),
              let valueRange = Range(match.range(at: 1), in: text) else {
            return nil
        }
        return String(text[valueRange])
    }

    private static func extractBoolValue(forKey key: String, in text: String) -> Bool? {
        let pattern = #"['"]"# + NSRegularExpression.escapedPattern(for: key) + #"['"]\s*:\s*(True|False)"#
        guard let regex = try? NSRegularExpression(pattern: pattern) else { return nil }
        let range = NSRange(text.startIndex..., in: text)
        guard let match = regex.firstMatch(in: text, range: range),
              let valueRange = Range(match.range(at: 1), in: text) else {
            return nil
        }
        return text[valueRange] == "True"
    }

    private static func extractShapeTuple(in text: String) -> [Int]? {
        let pattern = #"['"]shape['"]\s*:\s*\(([^)]*)\)"#
        guard let regex = try? NSRegularExpression(pattern: pattern) else { return nil }
        let range = NSRange(text.startIndex..., in: text)
        guard let match = regex.firstMatch(in: text, range: range),
              let bodyRange = Range(match.range(at: 1), in: text) else {
            return nil
        }
        let body = text[bodyRange].trimmingCharacters(in: .whitespacesAndNewlines)
        if body.isEmpty { return [] }
        var dims: [Int] = []
        for rawPart in body.split(separator: ",") {
            let trimmed = rawPart.trimmingCharacters(in: .whitespacesAndNewlines)
            if trimmed.isEmpty { continue }
            guard let dim = Int(trimmed) else { return nil }
            dims.append(dim)
        }
        return dims
    }
}
