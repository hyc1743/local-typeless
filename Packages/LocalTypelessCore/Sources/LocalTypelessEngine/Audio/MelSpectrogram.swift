import Accelerate
import Foundation

/// Pure-Swift Whisper-compatible log-mel spectrogram extractor for Qwen3-ASR-1.7B.
///
/// Matches Hugging Face `WhisperFeatureExtractor` and `qwen3-asr-ane` (Apache-2.0):
/// - 16 kHz mono audio
/// - `n_fft = 400`, `hop_length = 160`, periodic Hann window
/// - Reflect padding of `n_fft / 2 = 200` samples on each side, dropping the final STFT frame
/// - 128-bin Slaney mel filterbank (`fmin = 0 Hz`, `fmax = 8000 Hz`, area-normalized)
/// - `log10(max(power, 1e-10))`, clamped to `globalMax - 8.0`, normalized via `(x + 4.0) / 4.0`
///
/// Thread-safe and immutable after initialization.
public final class MelSpectrogram: @unchecked Sendable {
    public static let sampleRate: Int = 16_000
    public static let nFFT: Int = 400
    public static let hopLength: Int = 160
    public static let nMels: Int = 128
    public static let nFreqs: Int = nFFT / 2 + 1 // 201
    public static let defaultWindowFrames: Int = 800
    public static let tokensPerWindow: Int = 104

    /// Windowed cosine DFT basis transposed to `[nFFT, nFreqs]` (`[400, 201]`) for contiguous `vDSP_mmul`.
    private let cosBasisT: [Float]
    /// Windowed sine DFT basis transposed to `[nFFT, nFreqs]` (`[400, 201]`) for contiguous `vDSP_mmul`.
    private let sinBasisT: [Float]
    /// Slaney mel filterbank transposed to `[nFreqs, nMels]` (`[201, 128]`) for contiguous `vDSP_mmul`.
    private let melFiltersT: [Float]

    public init() {
        let nFFT = Self.nFFT
        let nFreqs = Self.nFreqs
        let nMels = Self.nMels

        // Periodic Hann window matching torch.hann_window(400, periodic=True) / np.hanning(401)[:-1].
        var window = [Double](repeating: 0, count: nFFT)
        let twoPiOverN = 2.0 * Double.pi / Double(nFFT)
        for n in 0..<nFFT {
            window[n] = 0.5 - 0.5 * cos(twoPiOverN * Double(n))
        }

        // Precompute real/imag DFT bases with window folded in, stored as [nFFT, nFreqs].
        var cosT = [Float](repeating: 0, count: nFFT * nFreqs)
        var sinT = [Float](repeating: 0, count: nFFT * nFreqs)
        for n in 0..<nFFT {
            let w = window[n]
            let rowBase = n * nFreqs
            for k in 0..<nFreqs {
                let angle = twoPiOverN * Double(k * n)
                cosT[rowBase + k] = Float(cos(angle) * w)
                sinT[rowBase + k] = Float(-sin(angle) * w)
            }
        }
        self.cosBasisT = cosT
        self.sinBasisT = sinT

        // Build exact 128-bin Slaney mel filterbank with area normalization, stored as [nFreqs, nMels].
        self.melFiltersT = Self.buildSlaneyFilterbankTransposed(
            sampleRate: Self.sampleRate,
            nFFT: nFFT,
            nMels: nMels,
            fMin: 0.0,
            fMax: Double(Self.sampleRate) / 2.0
        )
    }

    /// Computes valid audio-encoder token count for a given number of mel frames.
    ///
    /// Every 100 frames (1 s) produces 13 tokens; any remainder passes through three stride-2 convolutions
    /// (`L = (L - 1) / 2 + 1`), matching `(n / 100) * 13 + (rest == 0 ? 0 : (((rest - 1) / 2) / 2) / 2 + 1)`.
    public static func validEncoderTokenCount(forFrameCount n: Int) -> Int {
        guard n > 0 else { return 0 }
        let fullChunks = n / 100
        let rest = n % 100
        let remainderTokens: Int
        if rest == 0 {
            remainderTokens = 0
        } else {
            remainderTokens = (((rest - 1) / 2) / 2) / 2 + 1
        }
        return fullChunks * 13 + remainderTokens
    }

    /// Computes a single `[nMels, maxFrames]` zero-padded log-mel spectrogram in row-major order.
    public func compute(samples: [Float], maxFrames: Int = defaultWindowFrames) -> (mel: [Float], validFrames: Int) {
        let clampedMax = max(0, maxFrames)
        guard clampedMax > 0 else { return ([], 0) }

        let (fullMelT, totalFrames) = computeFullLogMelTransposed(samples: samples)
        guard totalFrames > 0 else {
            return ([Float](repeating: 0, count: Self.nMels * clampedMax), 0)
        }

        let validFrames = min(totalFrames, clampedMax)
        let windowMel = extractWindow(fromTransposed: fullMelT, totalFrames: totalFrames, startFrame: 0, frameCount: validFrames, paddedFrames: clampedMax)
        return (windowMel, validFrames)
    }

    /// Computes the full utterance log-mel spectrogram (global max normalization across the whole clip)
    /// and slices it into non-overlapping `[nMels, windowFrames]` zero-padded windows for the Core ML encoder.
    public func computeWindowed(samples: [Float], windowFrames: Int = defaultWindowFrames) -> [(mel: [Float], validFrames: Int, validTokens: Int)] {
        let winFrames = max(1, windowFrames)
        let (fullMelT, totalFrames) = computeFullLogMelTransposed(samples: samples)
        guard totalFrames > 0 else { return [] }

        var windows: [(mel: [Float], validFrames: Int, validTokens: Int)] = []
        windows.reserveCapacity((totalFrames + winFrames - 1) / winFrames)

        var start = 0
        while start < totalFrames {
            let count = min(winFrames, totalFrames - start)
            let mel = extractWindow(fromTransposed: fullMelT, totalFrames: totalFrames, startFrame: start, frameCount: count, paddedFrames: winFrames)
            let validTokens = Self.validEncoderTokenCount(forFrameCount: count)
            windows.append((mel: mel, validFrames: count, validTokens: validTokens))
            start += winFrames
        }
        return windows
    }

    /// Converts IEEE-754 Float32 values to Float16 raw bit patterns (`UInt16`).
    public static func samplesToFloat16(_ values: [Float]) -> [UInt16] {
        guard !values.isEmpty else { return [] }
        #if arch(arm64)
        var output = [UInt16](repeating: 0, count: values.count)
        for i in 0..<values.count {
            output[i] = Float16(values[i]).bitPattern
        }
        return output
        #else
        return values.map(float32ToFloat16Bits)
        #endif
    }

    // MARK: - Private

    /// Returns normalized log-mel in `[totalFrames, nMels]` layout (row = frame, col = mel bin).
    private func computeFullLogMelTransposed(samples: [Float]) -> ([Float], Int) {
        let nFFT = Self.nFFT
        let hop = Self.hopLength
        let nFreqs = Self.nFreqs
        let nMels = Self.nMels
        let pad = nFFT / 2

        let frameCount = samples.count / hop
        guard frameCount > 0, !samples.isEmpty else { return ([], 0) }

        // Sanitize non-finite samples before reflect-padding and DFT so NaN/Inf cannot poison the spectrogram.
        var hasNonFinite = false
        for s in samples where !s.isFinite {
            hasNonFinite = true
            break
        }
        let cleanSamples: [Float] = hasNonFinite ? samples.map { $0.isFinite ? $0 : 0 } : samples

        // Reflect-pad by `pad` samples on each side (safe even for very short arrays).
        let paddedCount = cleanSamples.count + 2 * pad
        var padded = [Float](repeating: 0, count: paddedCount)
        cleanSamples.withUnsafeBufferPointer { src in
            guard let srcBase = src.baseAddress else { return }
            let count = src.count
            for i in 0..<pad {
                padded[i] = srcBase[Self.reflectIndex(pad - i, count: count)]
            }
            padded.withUnsafeMutableBufferPointer { dst in
                guard let dstBase = dst.baseAddress else { return }
                dstBase.advanced(by: pad).update(from: srcBase, count: count)
            }
            for i in 0..<pad {
                padded[pad + count + i] = srcBase[Self.reflectIndex(count + i, count: count)]
            }
        }

        // Pack frames into contiguous [frameCount, nFFT] matrix.
        var frames = [Float](repeating: 0, count: frameCount * nFFT)
        padded.withUnsafeBufferPointer { src in
            guard let srcBase = src.baseAddress else { return }
            frames.withUnsafeMutableBufferPointer { dst in
                guard let dstBase = dst.baseAddress else { return }
                for f in 0..<frameCount {
                    let offset = f * hop
                    dstBase.advanced(by: f * nFFT).update(from: srcBase.advanced(by: offset), count: nFFT)
                }
            }
        }

        // Compute DFT real & imag: [frameCount, nFFT] * [nFFT, nFreqs] -> [frameCount, nFreqs].
        let specCount = frameCount * nFreqs
        var realPart = [Float](repeating: 0, count: specCount)
        var imagPart = [Float](repeating: 0, count: specCount)
        vDSP_mmul(
            frames, 1,
            cosBasisT, 1,
            &realPart, 1,
            vDSP_Length(frameCount),
            vDSP_Length(nFreqs),
            vDSP_Length(nFFT)
        )
        vDSP_mmul(
            frames, 1,
            sinBasisT, 1,
            &imagPart, 1,
            vDSP_Length(frameCount),
            vDSP_Length(nFreqs),
            vDSP_Length(nFFT)
        )

        // Power spectrum: re^2 + im^2.
        var power = [Float](repeating: 0, count: specCount)
        realPart.withUnsafeMutableBufferPointer { rePtr in
            imagPart.withUnsafeMutableBufferPointer { imPtr in
                var split = DSPSplitComplex(realp: rePtr.baseAddress!, imagp: imPtr.baseAddress!)
                vDSP_zvmags(&split, 1, &power, 1, vDSP_Length(specCount))
            }
        }

        // Apply Slaney mel filterbank: [frameCount, nFreqs] * [nFreqs, nMels] -> [frameCount, nMels].
        let melCount = frameCount * nMels
        var melT = [Float](repeating: 0, count: melCount)
        vDSP_mmul(
            power, 1,
            melFiltersT, 1,
            &melT, 1,
            vDSP_Length(frameCount),
            vDSP_Length(nMels),
            vDSP_Length(nFreqs)
        )

        // Clamp floor to 1e-10 (sanitizing non-finite entries), apply log10, track global maximum.
        let floorVal: Float = 1e-10
        let floorLog: Float = log10f(floorVal)
        var globalMax: Float = floorLog
        for i in 0..<melCount {
            let raw = melT[i]
            let clamped = raw.isFinite ? max(raw, floorVal) : floorVal
            let logged = log10f(clamped)
            melT[i] = logged
            if logged > globalMax {
                globalMax = logged
            }
        }

        // Whisper normalization: clamp to [globalMax - 8.0, globalMax], then (x + 4.0) / 4.0.
        let minAllowed = globalMax - 8.0
        for i in 0..<melCount {
            let v = melT[i].isFinite ? max(melT[i], minAllowed) : minAllowed
            melT[i] = (v + 4.0) * 0.25
        }

        return (melT, frameCount)
    }

    /// Transposes a slice `[startFrame..<startFrame+frameCount, nMels]` into `[nMels, paddedFrames]`.
    private func extractWindow(
        fromTransposed fullMelT: [Float],
        totalFrames: Int,
        startFrame: Int,
        frameCount: Int,
        paddedFrames: Int
    ) -> [Float] {
        let nMels = Self.nMels
        var out = [Float](repeating: 0, count: nMels * paddedFrames)
        let validCount = min(frameCount, max(0, totalFrames - startFrame))
        guard validCount > 0 else { return out }

        for f in 0..<validCount {
            let srcRowBase = (startFrame + f) * nMels
            for m in 0..<nMels {
                out[m * paddedFrames + f] = fullMelT[srcRowBase + m]
            }
        }
        return out
    }

    /// Reflect-padding index folded cleanly into `0..<count` (matches `np.pad(..., mode="reflect")`).
    private static func reflectIndex(_ index: Int, count: Int) -> Int {
        guard count > 1 else { return 0 }
        let period = 2 * (count - 1)
        var r = index % period
        if r < 0 { r += period }
        return r < count ? r : period - r
    }

    /// Slaney Hz -> Mel scale matching `transformers.audio_utils.hertz_to_mel(..., mel_scale="slaney")`.
    private static func hzToMelSlaney(_ hz: Double) -> Double {
        let fMin = 0.0
        let fSp = 200.0 / 3.0
        var mel = (hz - fMin) / fSp

        let minLogHz = 1000.0
        let minLogMel = (minLogHz - fMin) / fSp // 15.0
        let logStep = log(6.4) / 27.0
        if hz >= minLogHz {
            mel = minLogMel + log(hz / minLogHz) / logStep
        }
        return mel
    }

    /// Slaney Mel -> Hz scale matching `transformers.audio_utils.mel_to_hertz(..., mel_scale="slaney")`.
    private static func melToHzSlaney(_ mel: Double) -> Double {
        let fMin = 0.0
        let fSp = 200.0 / 3.0
        var hz = fMin + fSp * mel

        let minLogHz = 1000.0
        let minLogMel = (minLogHz - fMin) / fSp // 15.0
        let logStep = log(6.4) / 27.0
        if mel >= minLogMel {
            hz = minLogHz * exp(logStep * (mel - minLogMel))
        }
        return hz
    }

    private static func buildSlaneyFilterbankTransposed(
        sampleRate: Int,
        nFFT: Int,
        nMels: Int,
        fMin: Double,
        fMax: Double
    ) -> [Float] {
        let nFreqs = nFFT / 2 + 1
        let nyquist = Double(sampleRate) / 2.0

        var fftFreqs = [Double](repeating: 0, count: nFreqs)
        for k in 0..<nFreqs {
            fftFreqs[k] = nyquist * Double(k) / Double(nFreqs - 1)
        }

        let melMin = hzToMelSlaney(fMin)
        let melMax = hzToMelSlaney(fMax)
        let numFilterPoints = nMels + 2
        var filterFreqs = [Double](repeating: 0, count: numFilterPoints)
        for m in 0..<numFilterPoints {
            let mel = melMin + (melMax - melMin) * Double(m) / Double(numFilterPoints - 1)
            filterFreqs[m] = melToHzSlaney(mel)
        }

        var fDiff = [Double](repeating: 0, count: numFilterPoints - 1)
        for m in 0..<(numFilterPoints - 1) {
            fDiff[m] = filterFreqs[m + 1] - filterFreqs[m]
        }

        // Stored transposed as [nFreqs, nMels].
        var bankT = [Float](repeating: 0, count: nFreqs * nMels)
        for m in 0..<nMels {
            let left = filterFreqs[m]
            let right = filterFreqs[m + 2]
            let denomDown = fDiff[m]
            let denomUp = fDiff[m + 1]
            let enorm = 2.0 / (right - left)
            guard denomDown > 0, denomUp > 0, right > left else { continue }

            for k in 0..<nFreqs {
                let f = fftFreqs[k]
                let down = (f - left) / denomDown
                let up = (right - f) / denomUp
                let weight = max(0.0, min(down, up))
                bankT[k * nMels + m] = Float(weight * enorm)
            }
        }
        return bankT
    }

    /// Software IEEE-754 Float32 -> Float16 round-to-nearest-even fallback for non-arm64 targets.
    private static func float32ToFloat16Bits(_ value: Float) -> UInt16 {
        let bits = value.bitPattern
        let sign = UInt16((bits >> 16) & 0x8000)
        let exp = Int((bits >> 23) & 0xFF) - 127 + 15
        let mantissa = bits & 0x007FFFFF

        if exp <= 0 {
            if exp < -10 { return sign }
            let m = mantissa | 0x00800000
            let shift = 14 - exp
            var halfM = m >> shift
            let roundBit = (m >> (shift - 1)) & 1
            if roundBit != 0 && ((halfM & 1) != 0 || (m & ((1 << (shift - 1)) - 1)) != 0) {
                halfM += 1
            }
            return sign | UInt16(halfM)
        } else if exp >= 31 {
            if exp == 143 && mantissa != 0 {
                // NaN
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
    }
}
