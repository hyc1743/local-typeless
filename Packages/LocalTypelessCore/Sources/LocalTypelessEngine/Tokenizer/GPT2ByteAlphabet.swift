import Foundation

/// Exact GPT-2 byte-to-Unicode and Unicode-to-byte bijection used by Qwen3-ASR and Qwen3.5 BPE tokenizers.
///
/// Printable bytes `33...126`, `161...172`, and `174...255` map to their identical Unicode scalar values.
/// The remaining 68 bytes (`0...32`, `127...160`, `173`) map sequentially starting at `U+0100`.
public enum GPT2ByteAlphabet {
    public static let byteToScalar: [UnicodeScalar] = {
        var isDirect = [Bool](repeating: false, count: 256)
        for b in 33...126 { isDirect[b] = true }
        for b in 161...172 { isDirect[b] = true }
        for b in 174...255 { isDirect[b] = true }

        var table: [UnicodeScalar] = []
        table.reserveCapacity(256)
        var nextExtra: UInt32 = 256
        for b in 0..<256 {
            if isDirect[b] {
                table.append(UnicodeScalar(UInt32(b))!)
            } else {
                table.append(UnicodeScalar(nextExtra)!)
                nextExtra += 1
            }
        }
        return table
    }()

    public static let byteToString: [String] = byteToScalar.map { String($0) }

    public static let byteToChar: [Character] = byteToScalar.map { Character($0) }

    public static let unicodeToByte: [UnicodeScalar: UInt8] = {
        var map: [UnicodeScalar: UInt8] = [:]
        map.reserveCapacity(256)
        for (index, scalar) in byteToScalar.enumerated() {
            map[scalar] = UInt8(index)
        }
        return map
    }()

    public static let charToByte: [Character: UInt8] = {
        var map: [Character: UInt8] = [:]
        map.reserveCapacity(256)
        for (index, ch) in byteToChar.enumerated() {
            map[ch] = UInt8(index)
        }
        return map
    }()

    /// Maps raw bytes to the GPT-2 byte-level Unicode string representation.
    public static func encode(_ bytes: [UInt8]) -> String {
        var scalars = String.UnicodeScalarView()
        scalars.reserveCapacity(bytes.count)
        for b in bytes {
            scalars.append(byteToScalar[Int(b)])
        }
        return String(scalars)
    }

    /// Maps raw `Data` bytes to the GPT-2 byte-level Unicode string representation.
    public static func encode(_ data: Data) -> String {
        var scalars = String.UnicodeScalarView()
        scalars.reserveCapacity(data.count)
        for b in data {
            scalars.append(byteToScalar[Int(b)])
        }
        return String(scalars)
    }

    /// Encodes a UTF-8 string into its GPT-2 byte-level Unicode representation.
    public static func encode(_ string: String) -> String {
        var scalars = String.UnicodeScalarView()
        scalars.reserveCapacity(string.utf8.count)
        for b in string.utf8 {
            scalars.append(byteToScalar[Int(b)])
        }
        return String(scalars)
    }

    /// Maps a GPT-2 byte-level Unicode string back to its exact raw bytes.
    public static func decode(_ tokenString: String) -> [UInt8] {
        var bytes: [UInt8] = []
        bytes.reserveCapacity(tokenString.unicodeScalars.count)
        for scalar in tokenString.unicodeScalars {
            if let byte = unicodeToByte[scalar] {
                bytes.append(byte)
            } else {
                bytes.append(contentsOf: String(scalar).utf8)
            }
        }
        return bytes
    }

    /// Maps a GPT-2 byte-level Unicode string back to raw `Data`.
    public static func decodeData(_ tokenString: String) -> Data {
        Data(decode(tokenString))
    }
}
