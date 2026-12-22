import AVFoundation
import Foundation

/// Errors thrown by `AudioCaptureService`.
public enum AudioCaptureError: Error, LocalizedError, Sendable {
    case permissionDenied
    case invalidInputFormat
    case converterCreationFailed
    case engineStartFailed(String)

    public var errorDescription: String? {
        switch self {
        case .permissionDenied:
            return "Microphone permission was denied."
        case .invalidInputFormat:
            return "Audio input format has zero sample rate or channel count."
        case .converterCreationFailed:
            return "Unable to create 16 kHz mono audio resampler."
        case .engineStartFailed(let message):
            return "Audio engine failed to start: \(message)"
        }
    }
}

/// Manages 16 kHz mono PCM capture, resampling, RMS metering, silence gating,
/// and a zero-amplitude keep-alive loop for background ANE dictation (`UIBackgroundModes: audio`).
public final class AudioCaptureService: @unchecked Sendable {
    public static let targetSampleRate: Double = 16_000
    public static let hardMaxSeconds: Double = 30.0
    public static let defaultMaxClipSeconds: Double = 18.0

    private let lock = NSLock()
    private let engine = AVAudioEngine()
    private let silentPlayerNode = AVAudioPlayerNode()
    private let targetFormat: AVAudioFormat
    private var converter: AVAudioConverter?
    private var converterInputFormat: AVAudioFormat?
    private var isSilentNodeAttached = false
    private var isTapInstalled = false
    private var isKeepAliveActive = false
    private var isRecordingActive = false
    private var didFireMaxClipCallback = false
    private var maxClipSamples: Int = Int(defaultMaxClipSeconds * targetSampleRate)
    private let hardMaxSamples: Int = Int(hardMaxSeconds * targetSampleRate)
    private var sampleBuffer: [Float] = []
    private var smoothedLevel: Float = 0.0
    private var idleTimerWorkItem: DispatchWorkItem?
    private var idleTimeoutMinutes: Int = 15
    private var observerTokens: [NSObjectProtocol] = []

    /// Fired with smoothed RMS level normalized to `[0, 1]`.
    public var onLevelUpdate: (@Sendable (Float) -> Void)?
    /// Fired when newly resampled 16 kHz mono samples arrive.
    public var onSamplesAppended: (@Sendable ([Float]) -> Void)?
    /// Fired once when the active clip reaches `maxClipSeconds`.
    public var onMaxClipDurationReached: (@Sendable () -> Void)?
    /// Fired when audio session interruption begins (`true`) or ends (`false`).
    public var onInterruption: (@Sendable (Bool) -> Void)?
    /// Fired when the warm keep-alive session auto-stops after idling.
    public var onIdleTimeout: (@Sendable () -> Void)?
    /// Fired when audio route changes (e.g., Bluetooth headset connected/disconnected).
    public var onRouteChange: (@Sendable () -> Void)?

    public init() {
        self.targetFormat = AVAudioFormat(
            commonFormat: .pcmFormatFloat32,
            sampleRate: Self.targetSampleRate,
            channels: 1,
            interleaved: false
        )!
        self.sampleBuffer.reserveCapacity(Int(Self.defaultMaxClipSeconds * Self.targetSampleRate))
        registerNotifications()
    }

    deinit {
        _ = stopRecordingInternal()
        stopWarmKeepAlive()
        let center = NotificationCenter.default
        for token in observerTokens {
            center.removeObserver(token)
        }
    }

    // MARK: - Static Audio Utilities

    /// Computes RMS amplitude for a slice of normalized Float32 PCM samples.
    public static func computeRMS(_ samples: [Float]) -> Float {
        guard !samples.isEmpty else { return 0 }
        var sumSquares: Double = 0
        for s in samples {
            let d = Double(s)
            sumSquares += d * d
        }
        return Float(sqrt(sumSquares / Double(samples.count)))
    }

    /// Returns `true` when the signal RMS falls below `threshold` (helps gate hallucinations on silence).
    public static func isSilent(_ samples: [Float], threshold: Float = 0.008) -> Bool {
        guard !samples.isEmpty else { return true }
        return computeRMS(samples) < threshold
    }

    /// Requests microphone permission safely on iOS 27 and macOS 27.
    public static func requestMicrophonePermission() async -> Bool {
        #if os(iOS)
        return await AVAudioApplication.requestRecordPermission()
        #else
        return await AVCaptureDevice.requestAccess(for: .audio)
        #endif
    }

    // MARK: - State Accessors

    public var isRecording: Bool {
        lock.lock()
        defer { lock.unlock() }
        return isRecordingActive
    }

    public var isWarmKeepAliveRunning: Bool {
        lock.lock()
        defer { lock.unlock() }
        return isKeepAliveActive
    }

    public var currentLevel: Float {
        lock.lock()
        defer { lock.unlock() }
        return smoothedLevel
    }

    /// Returns a snapshot copy of currently captured 16 kHz mono samples.
    public func rollingSamples() -> [Float] {
        lock.lock()
        defer { lock.unlock() }
        return sampleBuffer
    }

    public func recordedDurationSeconds() -> Double {
        lock.lock()
        defer { lock.unlock() }
        return Double(sampleBuffer.count) / Self.targetSampleRate
    }

    public func clearBuffer() {
        lock.lock()
        sampleBuffer.removeAll(keepingCapacity: true)
        didFireMaxClipCallback = false
        smoothedLevel = 0.0
        lock.unlock()
    }

    // MARK: - Silent Keep-Alive Warm Session

    /// Activates the audio session and starts a zero-amplitude looping player node so `UIBackgroundModes: audio`
    /// keeps the host app alive on ANE while the screen is locked or user is in another app.
    public func startWarmKeepAlive(idleTimeoutMinutes: Int = 15) throws {
        try configureAndActivateSessionIfNeeded()
        attachSilentNodeIfNeeded()

        lock.lock()
        self.idleTimeoutMinutes = max(0, idleTimeoutMinutes)
        let shouldStartEngine = !engine.isRunning
        lock.unlock()

        if shouldStartEngine {
            engine.prepare()
            do {
                try engine.start()
            } catch {
                throw AudioCaptureError.engineStartFailed(error.localizedDescription)
            }
        }

        if let silentBuffer = makeOneSecondSilentBuffer() {
            silentPlayerNode.stop()
            silentPlayerNode.volume = 0.0
            silentPlayerNode.scheduleBuffer(silentBuffer, at: nil, options: .loops, completionHandler: nil)
            if !silentPlayerNode.isPlaying {
                silentPlayerNode.play()
            }
        }

        lock.lock()
        isKeepAliveActive = true
        let recordingNow = isRecordingActive
        let minutes = self.idleTimeoutMinutes
        lock.unlock()

        if !recordingNow {
            scheduleIdleTimer(minutes: minutes)
        } else {
            cancelIdleTimer()
        }
    }

    /// Stops the silent keep-alive loop and deactivates the audio session if not actively recording.
    public func stopWarmKeepAlive() {
        cancelIdleTimer()
        silentPlayerNode.stop()

        lock.lock()
        isKeepAliveActive = false
        let shouldStopEngine = !isRecordingActive
        lock.unlock()

        if shouldStopEngine {
            if engine.isRunning {
                engine.stop()
            }
            deactivateSessionIfNeeded()
        }
    }

    /// Refreshes the idle warm-session shutdown countdown.
    public func touchActivity() {
        lock.lock()
        let active = isKeepAliveActive && !isRecordingActive
        let minutes = idleTimeoutMinutes
        lock.unlock()
        if active {
            scheduleIdleTimer(minutes: minutes)
        }
    }

    // MARK: - Capture Lifecycle

    /// Begins capturing and resampling microphone audio to 16 kHz mono Float32.
    public func startRecording(maxClipSeconds: Double = defaultMaxClipSeconds) throws {
        let clampedSeconds = min(max(1.0, maxClipSeconds), Self.hardMaxSeconds)
        try configureAndActivateSessionIfNeeded()
        cancelIdleTimer()

        let inputNode = engine.inputNode
        let inputFormat = inputNode.outputFormat(forBus: 0)
        guard inputFormat.sampleRate > 0, inputFormat.channelCount > 0 else {
            throw AudioCaptureError.invalidInputFormat
        }

        lock.lock()
        maxClipSamples = min(hardMaxSamples, Int(clampedSeconds * Self.targetSampleRate))
        sampleBuffer.removeAll(keepingCapacity: true)
        didFireMaxClipCallback = false
        smoothedLevel = 0.0

        if converter == nil || converterInputFormat != inputFormat {
            guard let newConverter = AVAudioConverter(from: inputFormat, to: targetFormat) else {
                lock.unlock()
                throw AudioCaptureError.converterCreationFailed
            }
            converter = newConverter
            converterInputFormat = inputFormat
        }
        let needInstallTap = !isTapInstalled
        lock.unlock()

        if needInstallTap {
            inputNode.removeTap(onBus: 0)
            inputNode.installTap(onBus: 0, bufferSize: 1024, format: inputFormat) { [weak self] buffer, _ in
                self?.handleIncomingAudio(buffer)
            }
            lock.lock()
            isTapInstalled = true
            lock.unlock()
        }

        if !engine.isRunning {
            engine.prepare()
            do {
                try engine.start()
            } catch {
                removeTapIfInstalled()
                throw AudioCaptureError.engineStartFailed(error.localizedDescription)
            }
        }

        lock.lock()
        isRecordingActive = true
        lock.unlock()
    }

    /// Stops microphone capture and returns the captured 16 kHz mono Float32 PCM samples.
    @discardableResult
    public func stopRecording() -> [Float] {
        let samples = stopRecordingInternal()
        lock.lock()
        let keepAlive = isKeepAliveActive
        let minutes = idleTimeoutMinutes
        lock.unlock()

        if keepAlive {
            scheduleIdleTimer(minutes: minutes)
        } else {
            if engine.isRunning {
                engine.stop()
            }
            deactivateSessionIfNeeded()
        }
        return samples
    }

    /// Stops recording and clears the buffer immediately.
    public func cancelRecording() {
        _ = stopRecording()
        clearBuffer()
    }

    // MARK: - Private Audio Pipeline

    private func stopRecordingInternal() -> [Float] {
        removeTapIfInstalled()
        lock.lock()
        isRecordingActive = false
        smoothedLevel = 0.0
        let captured = sampleBuffer
        lock.unlock()
        return captured
    }

    private func removeTapIfInstalled() {
        lock.lock()
        let installed = isTapInstalled
        isTapInstalled = false
        lock.unlock()
        if installed {
            engine.inputNode.removeTap(onBus: 0)
        }
    }

    private func attachSilentNodeIfNeeded() {
        lock.lock()
        if isSilentNodeAttached {
            lock.unlock()
            return
        }
        isSilentNodeAttached = true
        lock.unlock()

        engine.attach(silentPlayerNode)
        engine.connect(silentPlayerNode, to: engine.mainMixerNode, format: targetFormat)
    }

    private func makeOneSecondSilentBuffer() -> AVAudioPCMBuffer? {
        let frameCount = AVAudioFrameCount(Self.targetSampleRate)
        guard let buffer = AVAudioPCMBuffer(pcmFormat: targetFormat, frameCapacity: frameCount) else {
            return nil
        }
        buffer.frameLength = frameCount
        if let channelData = buffer.floatChannelData?[0] {
            channelData.initialize(repeating: 0.0, count: Int(frameCount))
        }
        return buffer
    }

    private func handleIncomingAudio(_ inputBuffer: AVAudioPCMBuffer) {
        lock.lock()
        guard isRecordingActive, let converter else {
            lock.unlock()
            return
        }
        let maxSamples = maxClipSamples
        let hardCap = hardMaxSamples
        lock.unlock()

        let ratio = Self.targetSampleRate / inputBuffer.format.sampleRate
        let expectedFrames = AVAudioFrameCount(ceil(Double(inputBuffer.frameLength) * ratio)) + 16
        guard let outputBuffer = AVAudioPCMBuffer(pcmFormat: targetFormat, frameCapacity: expectedFrames) else {
            return
        }

        var didSupply = false
        var conversionError: NSError?
        let status = converter.convert(to: outputBuffer, error: &conversionError) { _, outStatus in
            if didSupply {
                outStatus.pointee = .noDataNow
                return nil
            }
            didSupply = true
            outStatus.pointee = .haveData
            return inputBuffer
        }

        guard status != .error, conversionError == nil else { return }
        let produced = Int(outputBuffer.frameLength)
        guard produced > 0, let channelPtr = outputBuffer.floatChannelData?[0] else { return }

        let chunk = Array(UnsafeBufferPointer(start: channelPtr, count: produced))
        let rms = Self.computeRMS(chunk)
        // Map RMS (~0.001..0.25) to responsive 0...1 UI meter scale.
        let normalized = min(1.0, max(0.0, rms * 6.0))

        var shouldNotifyMax = false
        var levelCallback: (@Sendable (Float) -> Void)?
        var samplesCallback: (@Sendable ([Float]) -> Void)?
        var maxCallback: (@Sendable () -> Void)?
        var currentSmoothed: Float = 0

        lock.lock()
        if sampleBuffer.count < hardCap {
            let remaining = hardCap - sampleBuffer.count
            if chunk.count <= remaining {
                sampleBuffer.append(contentsOf: chunk)
            } else {
                sampleBuffer.append(contentsOf: chunk.prefix(remaining))
            }
        }
        smoothedLevel = smoothedLevel * 0.65 + normalized * 0.35
        currentSmoothed = smoothedLevel

        if !didFireMaxClipCallback && sampleBuffer.count >= maxSamples {
            didFireMaxClipCallback = true
            shouldNotifyMax = true
            maxCallback = onMaxClipDurationReached
        }
        levelCallback = onLevelUpdate
        samplesCallback = onSamplesAppended
        lock.unlock()

        levelCallback?(currentSmoothed)
        samplesCallback?(chunk)
        if shouldNotifyMax {
            maxCallback?()
        }
    }

    // MARK: - Idle Timer

    private func scheduleIdleTimer(minutes: Int) {
        cancelIdleTimer()
        guard minutes > 0 else { return }
        let workItem = DispatchWorkItem { [weak self] in
            guard let self else { return }
            self.lock.lock()
            let shouldExpire = self.isKeepAliveActive && !self.isRecordingActive
            let cb = self.onIdleTimeout
            self.lock.unlock()
            guard shouldExpire else { return }
            self.stopWarmKeepAlive()
            cb?()
        }
        lock.lock()
        idleTimerWorkItem = workItem
        lock.unlock()
        DispatchQueue.global(qos: .utility).asyncAfter(deadline: .now() + .seconds(minutes * 60), execute: workItem)
    }

    private func cancelIdleTimer() {
        lock.lock()
        let item = idleTimerWorkItem
        idleTimerWorkItem = nil
        lock.unlock()
        item?.cancel()
    }

    // MARK: - Session & Notifications

    private func configureAndActivateSessionIfNeeded() throws {
        #if os(iOS)
        let session = AVAudioSession.sharedInstance()
        let options: AVAudioSession.CategoryOptions = [
            .defaultToSpeaker,
            .allowBluetoothHFP,
            .mixWithOthers
        ]
        try session.setCategory(.playAndRecord, mode: .default, options: options)
        try session.setPreferredSampleRate(Self.targetSampleRate)
        try session.setActive(true)
        #endif
    }

    private func deactivateSessionIfNeeded() {
        #if os(iOS)
        let session = AVAudioSession.sharedInstance()
        try? session.setActive(false, options: .notifyOthersOnDeactivation)
        #endif
    }

    private func registerNotifications() {
        #if os(iOS)
        let center = NotificationCenter.default
        let interruptionToken = center.addObserver(
            forName: AVAudioSession.interruptionNotification,
            object: nil,
            queue: nil
        ) { [weak self] notification in
            guard let self,
                  let userInfo = notification.userInfo,
                  let typeValue = userInfo[AVAudioSessionInterruptionTypeKey] as? UInt,
                  let type = AVAudioSession.InterruptionType(rawValue: typeValue) else {
                return
            }
            switch type {
            case .began:
                self.lock.lock()
                let cb = self.onInterruption
                self.lock.unlock()
                cb?(true)
            case .ended:
                let optionsValue = userInfo[AVAudioSessionInterruptionOptionKey] as? UInt ?? 0
                let options = AVAudioSession.InterruptionOptions(rawValue: optionsValue)
                if options.contains(.shouldResume) {
                    try? self.configureAndActivateSessionIfNeeded()
                }
                self.lock.lock()
                let cb = self.onInterruption
                self.lock.unlock()
                cb?(false)
            @unknown default:
                break
            }
        }

        let routeToken = center.addObserver(
            forName: AVAudioSession.routeChangeNotification,
            object: nil,
            queue: nil
        ) { [weak self] _ in
            guard let self else { return }
            self.lock.lock()
            let wasRecording = self.isRecordingActive
            let cb = self.onRouteChange
            if wasRecording {
                // Invalidate converter so the next recording rebuilds for the new hardware route format.
                self.converter = nil
                self.converterInputFormat = nil
            }
            self.lock.unlock()
            cb?()
        }

        observerTokens = [interruptionToken, routeToken]
        #endif
    }
}
