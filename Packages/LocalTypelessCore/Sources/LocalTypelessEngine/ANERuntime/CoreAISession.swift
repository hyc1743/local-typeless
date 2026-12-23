// SPDX-License-Identifier: Apache-2.0
//
// Clean-room Swift wrapper around Apple's public CoreAI framework (iOS 27 / macOS 27),
// following the public API and IOSurface layout rules documented in MIT-licensed
// Anemll/anemll-forge (`coreai/swift_bridge/CoreAIBridge.swift`, commit 703131eb).

import Foundation
import LocalTypelessIPC

#if canImport(CoreAI)
import CoreAI
#endif

#if canImport(IOSurface)
import IOSurface
#endif

#if canImport(Darwin)
import Darwin
#elseif canImport(Glibc)
import Glibc
#endif

// MARK: - Errors & Options

/// Errors produced by `CoreAISession`, `CoreAIFunction`, `CoreAIBinding`, and `IOSurfaceBuffer`.
public enum CoreAIRuntimeError: Error, LocalizedError, Sendable {
    case coreAIUnavailable
    case ioSurfaceUnavailable
    case modelNotFound(String)
    case incompatibleMPSGraphPackage(packageName: String, packageVersion: String, osVersion: String)
    case modelLoadFailed(String)
    case functionNotFound(name: String, available: [String])
    case unsupportedDescriptor(name: String)
    case invalidShape([Int])
    case invalidStrides(strides: [Int], shape: [Int])
    case ioSurfaceCreationFailed(width: Int, height: Int, bytesPerRow: Int)
    case ioSurfaceTooSmall(actual: Int, required: Int)
    case bindingMismatch(String)
    case bufferAliasing(function: String, inputName: String)
    case bufferCopyMismatch(String)
    case sessionUnloaded

    public var errorDescription: String? {
        switch self {
        case .coreAIUnavailable:
            return "Apple CoreAI framework is not available on this platform."
        case .ioSurfaceUnavailable:
            return "IOSurface framework is not available on this platform."
        case .modelNotFound(let path):
            return "Model package not found at \(path)."
        case .incompatibleMPSGraphPackage(let name, let pkgVer, let osVer):
            return "\(name) requires MPSGraph package \(pkgVer), which is newer than OS version \(osVer)."
        case .modelLoadFailed(let detail):
            return "Failed to load Core AI model: \(detail)"
        case .functionNotFound(let name, let available):
            return "Function '\(name)' not found. Available: \(available.joined(separator: ", "))."
        case .unsupportedDescriptor(let name):
            return "Unsupported non-NDArray descriptor for tensor '\(name)'."
        case .invalidShape(let shape):
            return "Invalid tensor shape \(shape)."
        case .invalidStrides(let strides, let shape):
            return "Invalid tensor strides \(strides) for shape \(shape)."
        case .ioSurfaceCreationFailed(let width, let height, let bytesPerRow):
            return "IOSurface allocation failed (width=\(width), height=\(height), bytesPerRow=\(bytesPerRow))."
        case .ioSurfaceTooSmall(let actual, let required):
            return "IOSurface allocation too small (\(actual) < \(required) bytes)."
        case .bindingMismatch(let detail):
            return "Core AI binding mismatch: \(detail)"
        case .bufferAliasing(let function, let inputName):
            return "Function '\(function)': input '\(inputName)' aliases an output or state buffer in the same call."
        case .bufferCopyMismatch(let detail):
            return "IOSurface buffer copy mismatch: \(detail)"
        case .sessionUnloaded:
            return "Core AI session has been unloaded."
        }
    }
}

/// Compute unit preference when specializing a `CoreAI` `AIModel`.
public enum CoreAIComputePreference: Sendable {
    case neuralEngine
    case gpu
    case cpuOnly
    case `default`
}

// MARK: - Environment & Cache Recovery

/// Shared process-level Core AI / ANE configuration and cache recovery utilities.
public enum ANEEnvironment {
    private static let bondedCompileConfigured: Bool = {
        setenv("MPSGRAPH_ANE_BONDED_COMPILE_MODE", "2", 1)
        return true
    }()

    /// Sets `MPSGRAPH_ANE_BONDED_COMPILE_MODE=2` once per process before compiling ANE models.
    public static func configureBondedCompileMode() {
        _ = bondedCompileConfigured
    }

    /// Removes stale `coreai-cache` metadata to recover from Core AI `nilError` load failures.
    ///
    /// On iOS, clears the app sandbox's `Caches/coreai-cache` and `Application Support/coreai-cache`.
    /// On macOS, clears the per-process cache directory under `~/Library/Caches/coreai-cache` and,
    /// when a model `main.hash` file exists, removes matching cached hash subdirectories as well.
    public static func clearCoreAICache(forModelAt modelURL: URL? = nil) throws {
        #if os(macOS)
        let fm = FileManager.default
        let processName = ProcessInfo.processInfo.processName
        let modelHashHex = modelURL.flatMap { readMainHashHex(modelURL: $0) }

        if let cachesRoot = fm.urls(for: .cachesDirectory, in: .userDomainMask).first {
            let coreAICache = cachesRoot.appendingPathComponent("coreai-cache", isDirectory: true)
            if fm.fileExists(atPath: coreAICache.path),
               let buildDirs = try? fm.contentsOfDirectory(at: coreAICache, includingPropertiesForKeys: nil) {
                for buildDir in buildDirs {
                    let procDir = buildDir.appendingPathComponent(processName, isDirectory: true)
                    if fm.fileExists(atPath: procDir.path) {
                        if let hashHex = modelHashHex,
                           let entries = try? fm.contentsOfDirectory(at: procDir, includingPropertiesForKeys: nil) {
                            var removedAny = false
                            for entry in entries where entry.lastPathComponent.lowercased().contains(hashHex) {
                                try? fm.removeItem(at: entry)
                                removedAny = true
                            }
                            if !removedAny {
                                try? fm.removeItem(at: procDir)
                            }
                        } else {
                            try? fm.removeItem(at: procDir)
                        }
                    }
                }
            }
        }
        if let appSupport = fm.urls(for: .applicationSupportDirectory, in: .userDomainMask).first {
            let cacheURL = appSupport.appendingPathComponent("coreai-cache", isDirectory: true)
            if fm.fileExists(atPath: cacheURL.path) {
                try? fm.removeItem(at: cacheURL)
            }
        }
        #else
        _ = modelURL
        try ModelDownloader.clearCoreAICache()
        #endif
    }

    /// Guards against loading a precompiled `.mpsgraphpackage` newer than the host macOS MPSGraph version.
    public static func checkMPSGraphVersionCompatibility(at url: URL) throws {
        #if os(macOS)
        guard let pkgVersion = highestMPSGraphPackageVersion(in: url),
              let osVersion = hostMPSGraphVersion(),
              !isVersion(pkgVersion, lessThanOrEqualTo: osVersion) else {
            return
        }
        throw CoreAIRuntimeError.incompatibleMPSGraphPackage(
            packageName: url.lastPathComponent,
            packageVersion: pkgVersion,
            osVersion: osVersion
        )
        #else
        _ = url
        #endif
    }

    private static func readMainHashHex(modelURL: URL) -> String? {
        let hashURL = modelURL.appendingPathComponent("main.hash")
        guard let data = try? Data(contentsOf: hashURL), !data.isEmpty else { return nil }
        return data.map { String(format: "%02x", $0) }.joined()
    }

    private static func hostMPSGraphVersion() -> String? {
        if let override = ProcessInfo.processInfo.environment["COREAI_MPSGRAPH_MAX"], !override.isEmpty {
            return override
        }
        let plistPath = "/System/Library/Frameworks/MetalPerformanceShadersGraph.framework/Versions/A/Resources/version.plist"
        return NSDictionary(contentsOfFile: plistPath)?["CFBundleShortVersionString"] as? String
    }

    private static func highestMPSGraphPackageVersion(in url: URL) -> String? {
        guard let enumerator = FileManager.default.enumerator(at: url, includingPropertiesForKeys: nil) else {
            return nil
        }
        var best: String?
        for case let candidate as URL in enumerator {
            guard candidate.lastPathComponent == "manifest.plist",
                  candidate.path.contains(".mpsgraphpackage"),
                  let dict = NSDictionary(contentsOf: candidate),
                  let versions = dict["Package Version"] as? [String: Any] else {
                continue
            }
            for key in versions.keys {
                if best == nil || !isVersion(key, lessThanOrEqualTo: best!) {
                    best = key
                }
            }
        }
        return best
    }

    static func isVersion(_ lhs: String, lessThanOrEqualTo rhs: String) -> Bool {
        let a = lhs.split(separator: ".").map { Int($0) ?? 0 }
        let b = rhs.split(separator: ".").map { Int($0) ?? 0 }
        for i in 0..<max(a.count, b.count) {
            let av = i < a.count ? a[i] : 0
            let bv = i < b.count ? b[i] : 0
            if av != bv {
                return av < bv
            }
        }
        return true
    }
}

// MARK: - Scalar Types & Tensor Descriptor

/// Platform-independent scalar type mirroring `CoreAI.NDArray.ScalarType`.
public enum TensorScalarType: String, Sendable, Equatable {
    case float16
    case float32
    case int32
    case int8
    case uint8
    case bfloat16
    case int16
    case uint16
    case int64
    case float64
    case bool

    public var byteSize: Int {
        switch self {
        case .int8, .uint8, .bool:
            return 1
        case .float16, .bfloat16, .int16, .uint16:
            return 2
        case .float32, .int32:
            return 4
        case .int64, .float64:
            return 8
        }
    }
}

/// Static descriptor of a Core AI tensor input, output, or state slot.
public struct TensorSpec: Sendable, Equatable {
    public let name: String
    public let scalarType: TensorScalarType
    public let shape: [Int]
    public let preferredStrides: [Int]
    public let minimumByteCount: Int
    public let hasDynamicShape: Bool

    public init(
        name: String,
        scalarType: TensorScalarType,
        shape: [Int],
        preferredStrides: [Int],
        minimumByteCount: Int,
        hasDynamicShape: Bool
    ) {
        self.name = name
        self.scalarType = scalarType
        self.shape = shape
        self.preferredStrides = preferredStrides
        self.minimumByteCount = minimumByteCount
        self.hasDynamicShape = hasDynamicShape
    }

    /// Returns a diagnostic message when a buffer's scalar type, shape, or strides do not match this spec.
    public func layoutMismatchDescription(
        context: String,
        scalarType: TensorScalarType,
        shape: [Int],
        strides: [Int]
    ) -> String? {
        guard self.scalarType == scalarType else {
            return "\(context) expects \(self.scalarType.rawValue), got \(scalarType.rawValue)."
        }
        if !self.hasDynamicShape, self.shape != shape {
            return "\(context) expects shape \(self.shape), got \(shape)."
        }
        if !self.preferredStrides.isEmpty, self.preferredStrides != strides {
            return "\(context) expects strides \(self.preferredStrides), got \(strides) (shape \(shape))."
        }
        return nil
    }
}

// MARK: - Float16 Bit Helpers

/// Portable IEEE-754 Float16 <-> Float32 conversion helpers.
public enum Float16Codec {
    public static let zeroBits: UInt16 = 0x0000
    public static let oneBits: UInt16 = 0x3C00
    /// `-10000.0` in IEEE-754 binary16 (exact).
    public static let neg10000Bits: UInt16 = 0xF0E2
    /// `-30000.0` in IEEE-754 binary16 (exact).
    public static let neg30000Bits: UInt16 = 0xF753

    @inline(__always)
    public static func encode(_ value: Float) -> UInt16 {
        #if arch(arm64)
        return Float16(value).bitPattern
        #else
        let bits = value.bitPattern
        let sign = UInt16((bits >> 16) & 0x8000)
        let exp = Int((bits >> 23) & 0xFF) - 127 + 15
        let mantissa = bits & 0x007F_FFFF
        if exp <= 0 {
            if exp < -10 { return sign }
            let m = mantissa | 0x0080_0000
            let shift = 14 - exp
            var halfM = m >> shift
            let roundBit = (m >> (shift - 1)) & 1
            if roundBit != 0 && ((halfM & 1) != 0 || (m & ((1 << (shift - 1)) - 1)) != 0) {
                halfM += 1
            }
            return sign | UInt16(halfM)
        } else if exp >= 31 {
            if exp == 143 && mantissa != 0 {
                return sign | 0x7E00
            }
            return sign | 0x7C00
        } else {
            var halfM = mantissa >> 13
            let roundBit = (mantissa >> 12) & 1
            if roundBit != 0 && ((halfM & 1) != 0 || (mantissa & 0x0FFF) != 0) {
                halfM += 1
            }
            return sign | (UInt16(exp << 10) + UInt16(halfM))
        }
        #endif
    }

    @inline(__always)
    public static func decode(_ bits: UInt16) -> Float {
        #if arch(arm64)
        return Float(Float16(bitPattern: bits))
        #else
        let sign = UInt32(bits & 0x8000) << 16
        let exp = Int((bits >> 10) & 0x1F)
        let mant = UInt32(bits & 0x03FF)
        if exp == 0 {
            if mant == 0 {
                return Float(bitPattern: sign)
            }
            var m = mant
            var e = -14
            while (m & 0x0400) == 0 {
                m <<= 1
                e -= 1
            }
            m &= 0x03FF
            let fExp = UInt32(e + 127) << 23
            return Float(bitPattern: sign | fExp | (m << 13))
        } else if exp == 31 {
            let fExp: UInt32 = 0x7F80_0000
            let fMant = mant << 13
            return Float(bitPattern: sign | fExp | fMant)
        } else {
            let fExp = UInt32(exp - 15 + 127) << 23
            return Float(bitPattern: sign | fExp | (mant << 13))
        }
        #endif
    }
}

// MARK: - IOSurface Tensor Buffer

#if canImport(IOSurface)
/// Zero-copy `IOSurface`-backed tensor storage honoring Core AI's `preferredStrides` layout rules.
///
/// A single `IOSurfaceBuffer` may be bound as an output of chunk `i` and an input of chunk `i + 1`
/// across sequential calls, but must never be both an input and an output/state within the same call.
public final class IOSurfaceBuffer: @unchecked Sendable {
    public let surface: IOSurface
    public let scalarType: TensorScalarType
    public let shape: [Int]
    /// Element strides (not byte strides).
    public let strides: [Int]
    /// Minimum contiguous byte span needed to address the final valid element.
    public let spanByteCount: Int
    public let allocationSize: Int

    public init(
        scalarType: TensorScalarType,
        shape: [Int],
        preferredStrides: [Int]? = nil
    ) throws {
        guard !shape.isEmpty, shape.allSatisfy({ $0 > 0 }) else {
            throw CoreAIRuntimeError.invalidShape(shape)
        }

        let elemBytes = scalarType.byteSize
        var resolvedStrides = preferredStrides ?? []
        if resolvedStrides.isEmpty {
            resolvedStrides = [Int](repeating: 1, count: shape.count)
            if shape.count >= 2 {
                for axis in stride(from: shape.count - 2, through: 0, by: -1) {
                    resolvedStrides[axis] = resolvedStrides[axis + 1] * shape[axis + 1]
                }
            }
        }

        guard resolvedStrides.count == shape.count,
              resolvedStrides.allSatisfy({ $0 > 0 }),
              resolvedStrides.last == 1 else {
            throw CoreAIRuntimeError.invalidStrides(strides: resolvedStrides, shape: shape)
        }

        let width = shape[shape.count - 1]
        let rowStride = shape.count >= 2 ? resolvedStrides[shape.count - 2] : width
        guard rowStride >= width else {
            throw CoreAIRuntimeError.invalidStrides(strides: resolvedStrides, shape: shape)
        }

        var maxElementOffset = 0
        for axis in 0..<shape.count {
            maxElementOffset += (shape[axis] - 1) * resolvedStrides[axis]
        }
        let spanElems = maxElementOffset + 1
        let spanBytes = spanElems * elemBytes
        let rowBytes = rowStride * elemBytes
        let leadingProduct = shape.dropLast().reduce(1, *)
        let minRowsForSpan = (spanBytes + rowBytes - 1) / rowBytes
        let height = max(1, leadingProduct, minRowsForSpan)
        let allocSize = max(rowBytes * height, spanBytes, 16)

        let props: [IOSurfacePropertyKey: Any] = [
            .width: width,
            .height: height,
            .bytesPerElement: elemBytes,
            .bytesPerRow: rowBytes,
            .allocSize: allocSize,
            .pixelFormat: 0
        ]
        guard let iosurface = IOSurface(properties: props) else {
            throw CoreAIRuntimeError.ioSurfaceCreationFailed(
                width: width,
                height: height,
                bytesPerRow: rowBytes
            )
        }
        guard iosurface.allocationSize >= spanBytes else {
            throw CoreAIRuntimeError.ioSurfaceTooSmall(
                actual: iosurface.allocationSize,
                required: spanBytes
            )
        }

        iosurface.lock(options: [], seed: nil)
        memset(iosurface.baseAddress, 0, iosurface.allocationSize)
        iosurface.unlock(options: [], seed: nil)

        self.surface = iosurface
        self.scalarType = scalarType
        self.shape = shape
        self.strides = resolvedStrides
        self.spanByteCount = spanBytes
        self.allocationSize = iosurface.allocationSize
    }

    public convenience init(spec: TensorSpec) throws {
        try self.init(
            scalarType: spec.scalarType,
            shape: spec.shape,
            preferredStrides: spec.preferredStrides
        )
    }

    /// Computes element offset for an N-dimensional index using this buffer's `strides`.
    @inline(__always)
    public func elementOffset(_ indices: [Int]) -> Int {
        var offset = 0
        for axis in 0..<indices.count {
            offset += indices[axis] * strides[axis]
        }
        return offset
    }

    /// Locks the surface for reading and writing, unlocking unconditionally when `body` exits.
    public func withUnsafeMutableBytes<R>(_ body: (UnsafeMutableRawBufferPointer) throws -> R) rethrows -> R {
        surface.lock(options: [], seed: nil)
        defer { surface.unlock(options: [], seed: nil) }
        let ptr = UnsafeMutableRawBufferPointer(start: surface.baseAddress, count: allocationSize)
        return try body(ptr)
    }

    /// Locks the surface for read-only access, unlocking unconditionally when `body` exits.
    public func withUnsafeBytes<R>(_ body: (UnsafeRawBufferPointer) throws -> R) rethrows -> R {
        surface.lock(options: .readOnly, seed: nil)
        defer { surface.unlock(options: .readOnly, seed: nil) }
        let ptr = UnsafeRawBufferPointer(start: surface.baseAddress, count: allocationSize)
        return try body(ptr)
    }

    /// Zeroes the entire allocated surface storage.
    public func zeroFill() {
        surface.lock(options: [], seed: nil)
        memset(surface.baseAddress, 0, allocationSize)
        surface.unlock(options: [], seed: nil)
    }

    /// Copies raw storage bytes from `source` when shape, scalar type, and strides match exactly.
    public func copyContents(from source: IOSurfaceBuffer) throws {
        guard ObjectIdentifier(self) != ObjectIdentifier(source) else { return }
        guard scalarType == source.scalarType,
              shape == source.shape,
              strides == source.strides,
              spanByteCount <= allocationSize,
              spanByteCount <= source.allocationSize else {
            throw CoreAIRuntimeError.bufferCopyMismatch(
                "Incompatible buffers: dst=(\(scalarType), \(shape), \(strides)) src=(\(source.scalarType), \(source.shape), \(source.strides))"
            )
        }
        let byteCount = spanByteCount
        source.surface.lock(options: .readOnly, seed: nil)
        surface.lock(options: [], seed: nil)
        defer {
            surface.unlock(options: [], seed: nil)
            source.surface.unlock(options: .readOnly, seed: nil)
        }
        memcpy(surface.baseAddress, source.surface.baseAddress, byteCount)
    }

    /// Captures a raw snapshot of `spanByteCount` bytes (used for DeltaNet prefix caching).
    public func snapshotData() -> Data {
        surface.lock(options: .readOnly, seed: nil)
        defer { surface.unlock(options: .readOnly, seed: nil) }
        return Data(bytes: surface.baseAddress, count: spanByteCount)
    }

    /// Restores bytes previously captured via `snapshotData()`.
    public func restore(from data: Data) throws {
        guard data.count == spanByteCount else {
            throw CoreAIRuntimeError.bufferCopyMismatch(
                "Snapshot byte count \(data.count) does not match buffer span \(spanByteCount)."
            )
        }
        surface.lock(options: [], seed: nil)
        defer { surface.unlock(options: [], seed: nil) }
        data.withUnsafeBytes { raw in
            guard let src = raw.baseAddress else { return }
            memcpy(surface.baseAddress, src, spanByteCount)
        }
    }

    /// Returns `true` when two buffers have identical layout suitable for zero-copy chaining.
    public func hasIdenticalLayout(to other: TensorSpec) -> Bool {
        scalarType == other.scalarType &&
        shape == other.shape &&
        (other.preferredStrides.isEmpty || strides == other.preferredStrides)
    }

    /// Returns `true` when `self` matches a target descriptor's type, shape, and preferred strides.
    public func matchesLayout(of spec: TensorSpec) -> Bool {
        scalarType == spec.scalarType &&
        shape == spec.shape &&
        (spec.preferredStrides.isEmpty || strides == spec.preferredStrides)
    }
}
#endif

// MARK: - CoreAI Session, Function & Binding

#if canImport(CoreAI) && canImport(IOSurface)
private func mapScalarType(_ coreAI: NDArray.ScalarType) -> TensorScalarType? {
    switch coreAI {
    case .float16: return .float16
    case .float32: return .float32
    case .int32: return .int32
    case .int8: return .int8
    case .uint8: return .uint8
    case .bfloat16: return .bfloat16
    case .int16: return .int16
    case .uint16: return .uint16
    case .int64: return .int64
    case .float64: return .float64
    case .bool: return .bool
    default: return nil
    }
}

private func toCoreAIScalarType(_ scalar: TensorScalarType) -> NDArray.ScalarType {
    switch scalar {
    case .float16: return .float16
    case .float32: return .float32
    case .int32: return .int32
    case .int8: return .int8
    case .uint8: return .uint8
    case .bfloat16: return .bfloat16
    case .int16: return .int16
    case .uint16: return .uint16
    case .int64: return .int64
    case .float64: return .float64
    case .bool: return .bool
    }
}

private func makeTensorSpec(name: String, descriptor: InferenceValue.Descriptor?) throws -> TensorSpec {
    guard let descriptor else {
        throw CoreAIRuntimeError.unsupportedDescriptor(name: name)
    }
    switch descriptor {
    case .ndArray(let arr):
        guard let scalar = mapScalarType(arr.scalarType) else {
            throw CoreAIRuntimeError.unsupportedDescriptor(name: name)
        }
        return TensorSpec(
            name: name,
            scalarType: scalar,
            shape: arr.shape,
            preferredStrides: arr.preferredStrides,
            minimumByteCount: arr.minimumByteCount,
            hasDynamicShape: arr.hasDynamicShape
        )
    case .image:
        throw CoreAIRuntimeError.unsupportedDescriptor(name: name)
    @unknown default:
        throw CoreAIRuntimeError.unsupportedDescriptor(name: name)
    }
}

/// Loaded `CoreAI` `InferenceFunction` with inspected tensor descriptors.
public final class CoreAIFunction {
    public let name: String
    fileprivate let fn: InferenceFunction
    public let inputOrder: [String]
    public let outputOrder: [String]
    public let stateOrder: [String]
    public let inputs: [String: TensorSpec]
    public let outputs: [String: TensorSpec]
    public let states: [String: TensorSpec]

    fileprivate init(name: String, fn: InferenceFunction) throws {
        self.name = name
        self.fn = fn
        let descriptor = fn.descriptor
        self.inputOrder = descriptor.inputNames
        self.outputOrder = descriptor.outputNames
        self.stateOrder = descriptor.stateNames

        var inMap: [String: TensorSpec] = [:]
        var outMap: [String: TensorSpec] = [:]
        var stateMap: [String: TensorSpec] = [:]

        for n in descriptor.inputNames {
            inMap[n] = try makeTensorSpec(name: n, descriptor: descriptor.inputDescriptor(of: n))
        }
        for n in descriptor.outputNames {
            outMap[n] = try makeTensorSpec(name: n, descriptor: descriptor.outputDescriptor(of: n))
        }
        for n in descriptor.stateNames {
            stateMap[n] = try makeTensorSpec(name: n, descriptor: descriptor.stateDescriptor(of: n))
        }

        self.inputs = inMap
        self.outputs = outMap
        self.states = stateMap
    }

    public func makeInputBuffer(named name: String) throws -> IOSurfaceBuffer {
        guard let spec = inputs[name] else {
            throw CoreAIRuntimeError.bindingMismatch("Function '\(self.name)' has no input '\(name)'.")
        }
        return try IOSurfaceBuffer(spec: spec)
    }

    public func makeOutputBuffer(named name: String) throws -> IOSurfaceBuffer {
        guard let spec = outputs[name] else {
            throw CoreAIRuntimeError.bindingMismatch("Function '\(self.name)' has no output '\(name)'.")
        }
        return try IOSurfaceBuffer(spec: spec)
    }

    public func makeStateBuffer(named name: String) throws -> IOSurfaceBuffer {
        guard let spec = states[name] else {
            throw CoreAIRuntimeError.bindingMismatch("Function '\(self.name)' has no state '\(name)'.")
        }
        return try IOSurfaceBuffer(spec: spec)
    }

    public func prepareBinding(
        inputs boundInputs: [String: IOSurfaceBuffer],
        outputs boundOutputs: [String: IOSurfaceBuffer],
        states boundStates: [String: IOSurfaceBuffer] = [:]
    ) throws -> CoreAIBinding {
        try CoreAIBinding(
            function: self,
            inputs: boundInputs,
            outputs: boundOutputs,
            states: boundStates
        )
    }
}

/// Validated, non-aliasing set of `IOSurfaceBuffer` bindings ready to execute against a `CoreAIFunction`.
public final class CoreAIBinding {
    public let function: CoreAIFunction
    private let inputPairs: [(name: String, buffer: IOSurfaceBuffer)]
    private let outputPairs: [(name: String, buffer: IOSurfaceBuffer)]
    private let statePairs: [(name: String, buffer: IOSurfaceBuffer)]

    fileprivate init(
        function: CoreAIFunction,
        inputs: [String: IOSurfaceBuffer],
        outputs: [String: IOSurfaceBuffer],
        states: [String: IOSurfaceBuffer]
    ) throws {
        func validate(
            kind: String,
            provided: [String: IOSurfaceBuffer],
            specs: [String: TensorSpec]
        ) throws {
            for (name, buf) in provided {
                guard let spec = specs[name] else {
                    throw CoreAIRuntimeError.bindingMismatch(
                        "\(function.name): unknown \(kind) '\(name)' (expected one of \(specs.keys.sorted()))."
                    )
                }
                if let mismatch = spec.layoutMismatchDescription(
                    context: "\(function.name): \(kind) '\(name)'",
                    scalarType: buf.scalarType,
                    shape: buf.shape,
                    strides: buf.strides
                ) {
                    DiagnosticsLog.shared.error("coreai", mismatch)
                    throw CoreAIRuntimeError.bindingMismatch(mismatch)
                }
                if !spec.hasDynamicShape, !buf.matchesLayout(of: spec) {
                    let detail = "\(function.name): \(kind) '\(name)' layout mismatch — expects scalar=\(spec.scalarType.rawValue) shape=\(spec.shape) strides=\(spec.preferredStrides), got scalar=\(buf.scalarType.rawValue) shape=\(buf.shape) strides=\(buf.strides)."
                    DiagnosticsLog.shared.error("coreai", detail)
                    throw CoreAIRuntimeError.bindingMismatch(detail)
                }
            }
        }

        try validate(kind: "input", provided: inputs, specs: function.inputs)
        try validate(kind: "output", provided: outputs, specs: function.outputs)
        try validate(kind: "state", provided: states, specs: function.states)

        let missingInputs = function.inputOrder.filter { inputs[$0] == nil }
        guard missingInputs.isEmpty else {
            throw CoreAIRuntimeError.bindingMismatch(
                "\(function.name): missing inputs \(missingInputs)."
            )
        }
        let missingStates = function.stateOrder.filter { states[$0] == nil }
        guard missingStates.isEmpty else {
            throw CoreAIRuntimeError.bindingMismatch(
                "\(function.name): missing states \(missingStates)."
            )
        }

        // Prevent aliasing any input surface with an output/state surface in the same call.
        var writtenIDs = Set<ObjectIdentifier>()
        writtenIDs.reserveCapacity(outputs.count + states.count)
        for (_, buf) in outputs {
            writtenIDs.insert(ObjectIdentifier(buf.surface))
        }
        for (_, buf) in states {
            writtenIDs.insert(ObjectIdentifier(buf.surface))
        }
        for (name, buf) in inputs where writtenIDs.contains(ObjectIdentifier(buf.surface)) {
            throw CoreAIRuntimeError.bufferAliasing(function: function.name, inputName: name)
        }

        self.function = function
        self.inputPairs = function.inputOrder.compactMap { name in
            inputs[name].map { (name: name, buffer: $0) }
        }
        self.outputPairs = function.outputOrder.compactMap { name in
            outputs[name].map { (name: name, buffer: $0) }
        }
        self.statePairs = function.stateOrder.compactMap { name in
            states[name].map { (name: name, buffer: $0) }
        }
    }

    /// Runs the bound Core AI function once. Callers must serialize overlapping runs touching shared buffers.
    public func run() async throws {
        var inViews = InferenceFunction.Inputs()
        for i in 0..<inputPairs.count {
            let b = inputPairs[i].buffer
            let s = b.surface
            let ty = toCoreAIScalarType(b.scalarType)
            inViews.insert(
                _overrideLifetime(
                    NDArray.RawView(ioSurface: s, scalarType: ty, shape: b.shape, strides: b.strides),
                    borrowing: self
                ),
                for: inputPairs[i].name
            )
        }

        var stViews = InferenceFunction.MutableViews()
        for i in 0..<statePairs.count {
            let b = statePairs[i].buffer
            let s = b.surface
            let ty = toCoreAIScalarType(b.scalarType)
            stViews.insert(
                _overrideLifetime(
                    NDArray.MutableRawView(ioSurface: s, scalarType: ty, shape: b.shape, strides: b.strides),
                    borrowing: self
                ),
                for: statePairs[i].name
            )
        }

        var outViews = InferenceFunction.MutableViews()
        for i in 0..<outputPairs.count {
            let b = outputPairs[i].buffer
            let s = b.surface
            let ty = toCoreAIScalarType(b.scalarType)
            outViews.insert(
                _overrideLifetime(
                    NDArray.MutableRawView(ioSurface: s, scalarType: ty, shape: b.shape, strides: b.strides),
                    borrowing: self
                ),
                for: outputPairs[i].name
            )
        }

        _ = try await function.fn.run(inputs: inViews, states: stViews, outputViews: outViews)
    }
}

/// Owns a specialized `AIModel` and its loaded `CoreAIFunction` instances, with retry-after-cache-clear
/// recovery for Core AI `nilError` and explicit memory release via `unload()`.
public final class CoreAISession {
    public let modelURL: URL
    public private(set) var model: AIModel?
    public private(set) var functions: [String: CoreAIFunction] = [:]

    private init(modelURL: URL, model: AIModel, functions: [String: CoreAIFunction]) {
        self.modelURL = modelURL
        self.model = model
        self.functions = functions
    }

    deinit {
        unload()
    }

    /// Loads and specializes an `.aimodel` / `.aimodelc` bundle on the requested compute unit.
    ///
    /// If loading fails (for example due to stale `coreai-cache` metadata throwing `nilError`),
    /// deletes `coreai-cache` and retries once when `clearCacheOnRetry` is `true`.
    public static func loadModel(
        at url: URL,
        functions requestedFunctions: [String]? = nil,
        compute: CoreAIComputePreference = .neuralEngine,
        clearCacheOnRetry: Bool = true
    ) async throws -> CoreAISession {
        ANEEnvironment.configureBondedCompileMode()
        guard FileManager.default.fileExists(atPath: url.path) else {
            DiagnosticsLog.shared.error("coreai", "Model bundle not found at \(url.path).")
            throw CoreAIRuntimeError.modelNotFound(url.path)
        }
        do {
            try ANEEnvironment.checkMPSGraphVersionCompatibility(at: url)
        } catch {
            DiagnosticsLog.shared.error("coreai", "MPSGraph version check failed for \(url.lastPathComponent): \(error)")
            throw error
        }

        let options: SpecializationOptions
        switch compute {
        case .neuralEngine:
            options = SpecializationOptions(preferredComputeUnitKind: .neuralEngine)
        case .gpu:
            options = SpecializationOptions(preferredComputeUnitKind: .gpu)
        case .cpuOnly:
            options = .cpuOnly
        case .default:
            options = .default
        }

        let loadStart = CFAbsoluteTimeGetCurrent()
        let modelName = url.lastPathComponent
        do {
            let session = try await attemptLoad(at: url, requestedFunctions: requestedFunctions, options: options)
            let elapsedMs = Int(((CFAbsoluteTimeGetCurrent() - loadStart) * 1000.0).rounded())
            let fnNames = session.functions.keys.sorted().joined(separator: ",")
            DiagnosticsLog.shared.info("coreai", "Loaded \(modelName) [\(fnNames)] in \(elapsedMs) ms.")
            return session
        } catch {
            let firstMs = Int(((CFAbsoluteTimeGetCurrent() - loadStart) * 1000.0).rounded())
            guard clearCacheOnRetry else {
                let detail = "\(modelName): \(error)"
                DiagnosticsLog.shared.error("coreai", "Load failed after \(firstMs) ms (no retry): \(detail)")
                throw CoreAIRuntimeError.modelLoadFailed(detail)
            }
            DiagnosticsLog.shared.warning(
                "coreai",
                "Load failed for \(modelName) after \(firstMs) ms (\(error)); clearing coreai-cache and retrying."
            )
            do {
                try ANEEnvironment.clearCoreAICache(forModelAt: url)
            } catch let clearError {
                DiagnosticsLog.shared.warning("coreai", "coreai-cache clear failed for \(modelName): \(clearError)")
            }
            do {
                let session = try await attemptLoad(at: url, requestedFunctions: requestedFunctions, options: options)
                let totalMs = Int(((CFAbsoluteTimeGetCurrent() - loadStart) * 1000.0).rounded())
                let fnNames = session.functions.keys.sorted().joined(separator: ",")
                DiagnosticsLog.shared.info(
                    "coreai",
                    "Loaded \(modelName) [\(fnNames)] on retry after cache clear in \(totalMs) ms."
                )
                return session
            } catch let retryError {
                let totalMs = Int(((CFAbsoluteTimeGetCurrent() - loadStart) * 1000.0).rounded())
                let detail = "\(modelName) failed after cache clear: \(retryError)"
                DiagnosticsLog.shared.error("coreai", "Load retry failed after \(totalMs) ms: \(detail)")
                throw CoreAIRuntimeError.modelLoadFailed(detail)
            }
        }
    }

    private static func attemptLoad(
        at url: URL,
        requestedFunctions: [String]?,
        options: SpecializationOptions
    ) async throws -> CoreAISession {
        let aiModel = try await AIModel(contentsOf: url, options: options)
        let available = aiModel.functionNames
        let targets = requestedFunctions ?? available

        var loadedFunctions: [String: CoreAIFunction] = [:]
        loadedFunctions.reserveCapacity(targets.count)
        for name in targets {
            guard let fn = try aiModel.loadFunction(named: name) else {
                throw CoreAIRuntimeError.functionNotFound(name: name, available: available)
            }
            loadedFunctions[name] = try CoreAIFunction(name: name, fn: fn)
        }
        return CoreAISession(modelURL: url, model: aiModel, functions: loadedFunctions)
    }

    public func function(named name: String) throws -> CoreAIFunction {
        guard model != nil else {
            throw CoreAIRuntimeError.sessionUnloaded
        }
        guard let fn = functions[name] else {
            throw CoreAIRuntimeError.functionNotFound(
                name: name,
                available: Array(functions.keys).sorted()
            )
        }
        return fn
    }

    /// Releases `AIModel` and all loaded `CoreAIFunction` instances immediately.
    public func unload() {
        functions.removeAll()
        model = nil
    }
}
#endif
