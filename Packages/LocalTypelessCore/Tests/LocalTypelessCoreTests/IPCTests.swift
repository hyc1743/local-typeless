// SPDX-License-Identifier: Apache-2.0

import Foundation
import LocalTypelessIPC
import XCTest

final class IPCTests: XCTestCase {

    // MARK: - SharedConstants

    func testSharedConstantsURLsAndIdentifiers() {
        XCTAssertEqual(SharedConstants.appName, "Local Typeless")
        XCTAssertEqual(SharedConstants.urlScheme, "localtypeless")
        XCTAssertEqual(SharedConstants.dictateURL.scheme, "localtypeless")
        XCTAssertEqual(SharedConstants.dictateURL.host, "dictate")
        XCTAssertEqual(SharedConstants.stopURL.absoluteString, "localtypeless://stop")
        XCTAssertEqual(SharedConstants.settingsURL.absoluteString, "localtypeless://settings")

        let returnURL = SharedConstants.dictateURL(returnScheme: "shortcuts")
        XCTAssertEqual(returnURL.scheme, "localtypeless")
        XCTAssertEqual(returnURL.host, "dictate")
        XCTAssertTrue(returnURL.query?.contains("return=shortcuts") == true)
        XCTAssertEqual(SharedConstants.dictateURL(returnScheme: nil), SharedConstants.dictateURL)
        XCTAssertEqual(SharedConstants.dictateURL(returnScheme: ""), SharedConstants.dictateURL)

        XCTAssertEqual(SharedConstants.defaultAppGroupFallback, "group.com.localtypeless.shared")
        XCTAssertEqual(SharedConstants.commandNotificationName, "com.localtypeless.command")
        XCTAssertEqual(SharedConstants.stateNotificationName, "com.localtypeless.state")
        XCTAssertEqual(SharedConstants.asrModelRepoID, "luokelabs/Qwen3-ASR-1.7B-CoreAI-ANE")
        XCTAssertEqual(SharedConstants.tidyModelRepoID, "luokelabs/Qwen3.5-0.8B-Base-CoreAI-ANE")
        XCTAssertEqual(
            SharedConstants.huggingFaceBaseURLPresets,
            ["https://huggingface.co", "https://hf-mirror.com"]
        )
        XCTAssertEqual(SharedConstants.stateFileName, "state.json")
        XCTAssertEqual(SharedConstants.commandFileName, "command.json")
        XCTAssertEqual(SharedConstants.historyFileName, "history.json")
        XCTAssertEqual(SharedConstants.settingsFileName, "settings.json")
        XCTAssertEqual(SharedConstants.keyboardHeartbeatFileName, "keyboard.json")
        XCTAssertEqual(SharedConstants.lastCommittedSessionFileName, "last_committed_session.json")
        XCTAssertEqual(SharedConstants.lastCommittedSessionKey, "localtypeless.keyboard.lastCommittedSessionID")
    }

    // MARK: - AppGroupResolver

    func testAppGroupResolverExtractsMobileProvisionPlist() {
        let xml = """
        <?xml version="1.0" encoding="UTF-8"?>
        <!DOCTYPE plist PUBLIC "-//Apple//DTD PLIST 1.0//EN" "http://www.apple.com/DTDs/PropertyList-1.0.dtd">
        <plist version="1.0">
        <dict>
            <key>Name</key>
            <string>LocalTypeless Test Profile</string>
            <key>Entitlements</key>
            <dict>
                <key>com.apple.security.application-groups</key>
                <array>
                    <string>  group.TEAM123.com.localtypeless.shared  </string>
                    <string>group.TEAM123.com.localtypeless.shared</string>
                    <string></string>
                    <string>group.TEAM123.com.localtypeless.secondary</string>
                </array>
            </dict>
        </dict>
        </plist>
        """
        var blob = Data([0x30, 0x82, 0x01, 0x23, 0x00, 0xFF])
        blob.append(Data(xml.utf8))
        blob.append(Data([0xDE, 0xAD, 0xBE, 0xEF]))

        let extractedGroups = AppGroupResolver.extractAppGroups(fromMobileProvision: blob)
        XCTAssertEqual(
            extractedGroups,
            [
                "group.TEAM123.com.localtypeless.shared",
                "group.TEAM123.com.localtypeless.secondary"
            ]
        )

        let mobileProvisionData = blob
        let expectedURL = URL(fileURLWithPath: "/tmp/mock-secondary-container")
        let resolver = AppGroupResolver(
            mobileProvisionDataProvider: { mobileProvisionData },
            infoPlistGroupProvider: { "group.info.unused" },
            fallbackGroupID: "group.fallback.unused",
            containerURLProvider: { id in
                id == "group.TEAM123.com.localtypeless.secondary" ? expectedURL : nil
            }
        )

        let status = resolver.resolve()
        XCTAssertTrue(status.isAvailable)
        XCTAssertEqual(status.source, .provisioningProfile)
        XCTAssertEqual(status.resolvedGroupID, "group.TEAM123.com.localtypeless.secondary")
        XCTAssertEqual(status.containerURL, expectedURL)
    }

    func testAppGroupResolverFallbackChain() {
        let infoURL = URL(fileURLWithPath: "/tmp/mock-info")
        let infoResolver = AppGroupResolver(
            mobileProvisionDataProvider: { nil },
            infoPlistGroupProvider: { "group.info.active" },
            fallbackGroupID: "group.fallback.active",
            containerURLProvider: { id in
                id == "group.info.active" ? infoURL : nil
            }
        )
        let infoStatus = infoResolver.resolve()
        XCTAssertEqual(infoStatus.source, .infoPlist)
        XCTAssertEqual(infoStatus.resolvedGroupID, "group.info.active")
        XCTAssertEqual(infoStatus.containerURL, infoURL)

        let fallbackURL = URL(fileURLWithPath: "/tmp/mock-fallback")
        let fallbackResolver = AppGroupResolver(
            mobileProvisionDataProvider: { nil },
            infoPlistGroupProvider: { "group.info.denied" },
            fallbackGroupID: "group.fallback.active",
            containerURLProvider: { id in
                id == "group.fallback.active" ? fallbackURL : nil
            }
        )
        let fallbackStatus = fallbackResolver.resolve()
        XCTAssertEqual(fallbackStatus.source, .fallback)
        XCTAssertEqual(fallbackStatus.resolvedGroupID, "group.fallback.active")
        XCTAssertEqual(fallbackStatus.containerURL, fallbackURL)

        let unavailableResolver = AppGroupResolver(
            mobileProvisionDataProvider: { nil },
            infoPlistGroupProvider: { nil },
            fallbackGroupID: "group.fallback.denied",
            containerURLProvider: { _ in nil }
        )
        let unavailableStatus = unavailableResolver.resolve()
        XCTAssertFalse(unavailableStatus.isAvailable)
        XCTAssertEqual(unavailableStatus.source, .unavailable)
        XCTAssertNil(unavailableStatus.resolvedGroupID)
        XCTAssertNil(unavailableStatus.containerURL)
    }

    func testAppGroupResolverHandlesMalformedProvisionData() {
        XCTAssertNil(AppGroupResolver.extractPlistData(fromMobileProvision: Data("not a plist".utf8)))
        XCTAssertEqual(AppGroupResolver.extractAppGroups(fromMobileProvision: Data("<?xml broken".utf8)), [])

        let missingEntitlements = Data("<?xml version=\"1.0\"?><plist version=\"1.0\"><dict/></plist>".utf8)
        XCTAssertEqual(AppGroupResolver.extractAppGroups(fromMobileProvision: missingEntitlements), [])
    }

    // MARK: - PromptPresets & Punctuation Normalization

    func testNormalizeFullWidthPunctuationIfNoCJK() {
        let englishFullWidth = "Hello，world。Can you hear me？Yes！（test）；“ok”　‘fine’：done、yes［1］～－"
        XCTAssertEqual(
            PromptPreset.normalizeFullWidthPunctuationIfNoCJK(englishFullWidth),
            "Hello,world.Can you hear me?Yes!(test);\"ok\" 'fine':done,yes[1]~-"
        )

        let plainEnglish = "The total is $25, and it's due on March 3."
        XCTAssertEqual(PromptPreset.normalizeFullWidthPunctuationIfNoCJK(plainEnglish), plainEnglish)

        let chinese = "你好，世界！请问现在几点了？"
        XCTAssertEqual(PromptPreset.normalizeFullWidthPunctuationIfNoCJK(chinese), chinese)

        let mixed = "明天上午10点跟 Mike sync 一下，ok？"
        XCTAssertEqual(PromptPreset.normalizeFullWidthPunctuationIfNoCJK(mixed), mixed)

        let japanese = "こんにちは、世界。"
        XCTAssertEqual(PromptPreset.normalizeFullWidthPunctuationIfNoCJK(japanese), japanese)

        let korean = "안녕하세요，반갑습니다。"
        XCTAssertEqual(PromptPreset.normalizeFullWidthPunctuationIfNoCJK(korean), korean)
    }

    func testPromptPresetsStructureAndBuildPrompt() {
        XCTAssertEqual(
            PromptPreset.builtIn.map(\.id),
            ["en_clean", "bilingual_clean", "zh_clean", "zh_concise", "off"]
        )
        for preset in PromptPreset.builtIn {
            XCTAssertFalse(preset.localizedSubtitle.isEmpty)
            XCTAssertLessThanOrEqual(preset.localizedSubtitle.count, 20)
        }

        for preset in PromptPreset.builtIn where preset.enabled {
            XCTAssertTrue(
                preset.prefixText.hasSuffix("\n"),
                "Preset \(preset.id) prefixText must end with newline for prefix caching"
            )
            let built = preset.buildPrompt(for: "Hello，world。")
            XCTAssertTrue(built.hasPrefix(preset.prefixText))
            XCTAssertTrue(built.hasSuffix("\nSpoken: Hello,world.\nClean:"))
        }

        XCTAssertTrue(PromptPreset.englishClean.prefixText.hasPrefix(
            "Spoken text is cleaned up: self-corrections, fillers and repeats are removed, numbers become digits.\n\n"
        ))
        XCTAssertTrue(PromptPreset.englishClean.prefixText.hasSuffix(
            "Spoken: Where is the nearest bank?\nClean: Where is the nearest bank?\n\n"
        ))

        let multiline = "First line\nSecond line\r\nThird"
        let enPrompt = PromptPreset.englishClean.buildPrompt(for: multiline)
        XCTAssertTrue(enPrompt.hasSuffix("\nSpoken: First line Second line Third\nClean:"))

        let zhPrompt = PromptPreset.chineseClean.buildPrompt(for: "嗯，明天见。")
        XCTAssertTrue(zhPrompt.hasSuffix("\nSpoken: 嗯，明天见。\nClean:"))

        XCTAssertFalse(PromptPreset.off.enabled)
        XCTAssertEqual(PromptPreset.off.buildPrompt(for: "Hello，world。"), "Hello，world。")

        let customNoTrailingNewline = PromptPreset(
            id: "custom",
            name: "Custom",
            prefixText: "Spoken: hi\nClean: Hello.",
            isBuiltIn: false,
            enabled: true
        )
        XCTAssertEqual(
            customNoTrailingNewline.buildPrompt(for: "um hi"),
            "Spoken: hi\nClean: Hello.\nSpoken: um hi\nClean:"
        )
    }

    // MARK: - Models JSON Round-Trip

    func testDictationStateJSONRoundTripAndBackwardCompat() throws {
        let now = Date(timeIntervalSince1970: 1_797_918_083.5)
        let outcome = DictationOutcome(
            kind: .tooQuiet,
            message: "Audio too quiet",
            detail: "peak=0.004 rms=0.001",
            timestamp: now
        )
        let state = DictationState(
            phase: .ready,
            sessionID: "sess-1",
            isWarm: true,
            audioLevel: 0.42,
            rawTranscript: "Can we move to Tuesday? No, Wednesday.",
            tidiedTranscript: "Can we move to Wednesday?",
            finalText: "Can we move to Wednesday?",
            detectedLanguage: "English",
            latencyASRMs: 201,
            latencyTidyMs: 64,
            durationSeconds: 3.5,
            errorMessage: nil,
            selectedPresetID: "en_clean",
            alternatives: [
                [
                    WordAlternative(token: "Wednesday", probability: 0.91),
                    WordAlternative(token: "Tuesday", probability: 0.06)
                ]
            ],
            updatedAt: now,
            memoryAvailableMB: 1420,
            asrOnlyMode: false,
            lastOutcome: outcome,
            keyboardLastSeenAt: now.addingTimeInterval(-1.25)
        )

        let encoder = DictationBridge.makeEncoder()
        let decoder = DictationBridge.makeDecoder()
        let data = try encoder.encode(state)
        let decoded = try decoder.decode(DictationState.self, from: data)
        XCTAssertEqual(decoded, state)
        XCTAssertEqual(decoded.lastOutcome, outcome)
        XCTAssertEqual(decoded.keyboardLastSeenAt, now.addingTimeInterval(-1.25))
        XCTAssertTrue(decoded.isHeartbeatFresh(referenceDate: now.addingTimeInterval(2.0)))
        XCTAssertFalse(decoded.isHeartbeatFresh(referenceDate: now.addingTimeInterval(6.0)))

        // All outcome kinds round-trip cleanly.
        for kind in DictationOutcomeKind.allCases {
            let sample = DictationOutcome(kind: kind, message: kind.rawValue, detail: nil, timestamp: now)
            let roundTripped = try decoder.decode(DictationOutcome.self, from: encoder.encode(sample))
            XCTAssertEqual(roundTripped, sample)
        }

        // Minimal legacy payload defaults gracefully.
        let minimal = Data("{\"phase\":\"listening\"}".utf8)
        let legacyDecoded = try decoder.decode(DictationState.self, from: minimal)
        XCTAssertEqual(legacyDecoded.phase, .listening)
        XCTAssertEqual(legacyDecoded.selectedPresetID, PromptPreset.defaultID)
        XCTAssertFalse(legacyDecoded.asrOnlyMode)
        XCTAssertNil(legacyDecoded.lastOutcome)
        XCTAssertNil(legacyDecoded.keyboardLastSeenAt)
    }

    func testDictationCommandHistoryAndSettingsRoundTrip() throws {
        let encoder = DictationBridge.makeEncoder()
        let decoder = DictationBridge.makeDecoder()

        let command = DictationCommand(
            id: "cmd-42",
            action: .setPreset,
            presetID: "zh_clean",
            timestamp: Date(timeIntervalSince1970: 1_797_918_100.25)
        )
        let decodedCommand = try decoder.decode(DictationCommand.self, from: encoder.encode(command))
        XCTAssertEqual(decodedCommand, command)

        let item = DictationHistoryItem(
            createdAt: Date(timeIntervalSince1970: 1_797_918_105.125),
            rawText: "嗯，三点开会",
            finalText: "3点开会",
            language: "Chinese",
            presetID: "zh_clean",
            asrMs: 195,
            tidyMs: 62,
            durationSeconds: 2.1
        )
        let decodedItem = try decoder.decode(DictationHistoryItem.self, from: encoder.encode(item))
        XCTAssertEqual(decodedItem, item)

        let custom = PromptPreset(
            id: "email",
            name: "Email",
            localizedSubtitle: "Polite email",
            prefixText: "Spoken: tell bob thx\nClean: Hi Bob, thank you.\n\n"
        )
        let settings = SharedSettings(
            selectedPresetID: "email",
            preferredLanguage: "Chinese",
            autoTidyEnabled: true,
            asrOnlyMode: true,
            warmSessionIdleMinutes: 30,
            hfMirrorBaseURL: SharedConstants.huggingFaceMirrorBaseURL,
            hotwords: ["CoreAI", "ANE"],
            customPrompts: [custom],
            autoCopyInApp: false,
            showRawComparison: true
        )
        let decodedSettings = try decoder.decode(SharedSettings.self, from: encoder.encode(settings))
        XCTAssertEqual(decodedSettings, settings)
        XCTAssertEqual(decodedSettings.activePreset, custom)
        XCTAssertEqual(decodedSettings.allPresets.count, PromptPreset.builtIn.count + 1)
    }

    // MARK: - DictationBridge

    func testDictationBridgeAtomicFileIPC() throws {
        let tempDir = FileManager.default.temporaryDirectory
            .appendingPathComponent("LocalTypelessIPCTests-\(UUID().uuidString)", isDirectory: true)
        defer { try? FileManager.default.removeItem(at: tempDir) }

        let resolver = AppGroupResolver(
            mobileProvisionDataProvider: { nil },
            infoPlistGroupProvider: { "group.test.localtypeless" },
            fallbackGroupID: "group.test.fallback",
            containerURLProvider: { id in
                id == "group.test.localtypeless" ? tempDir : nil
            }
        )
        let bridge = DictationBridge(resolver: resolver, fallbackDefaults: nil)
        XCTAssertTrue(bridge.isSharedContainerAvailable)
        XCTAssertEqual(bridge.appGroupStatus.source, .infoPlist)

        let state = DictationState(phase: .listening, sessionID: "s-1", isWarm: true, rawTranscript: "hi")
        XCTAssertTrue(bridge.writeState(state, notify: false))
        let readState = try XCTUnwrap(bridge.readState())
        XCTAssertEqual(readState.phase, state.phase)
        XCTAssertEqual(readState.sessionID, state.sessionID)
        XCTAssertEqual(readState.isWarm, state.isWarm)
        XCTAssertEqual(readState.rawTranscript, state.rawTranscript)
        XCTAssertEqual(readState.updatedAt.timeIntervalSince1970, state.updatedAt.timeIntervalSince1970, accuracy: 0.002)

        let cmd = DictationCommand(action: .toggle)
        XCTAssertTrue(bridge.writeCommand(cmd, notify: false))
        let readCmd = try XCTUnwrap(bridge.readCommand())
        XCTAssertEqual(readCmd.id, cmd.id)
        XCTAssertEqual(readCmd.action, cmd.action)
        XCTAssertEqual(readCmd.presetID, cmd.presetID)
        XCTAssertEqual(readCmd.timestamp.timeIntervalSince1970, cmd.timestamp.timeIntervalSince1970, accuracy: 0.002)
        bridge.clearCommand()
        XCTAssertNil(bridge.readCommand())

        let settings = SharedSettings(selectedPresetID: "zh_clean", hotwords: ["Typeless"])
        XCTAssertTrue(bridge.writeSettings(settings))
        XCTAssertEqual(bridge.readSettings(), settings)

        let item1 = DictationHistoryItem(rawText: "one", finalText: "1")
        let item2 = DictationHistoryItem(rawText: "two", finalText: "2")
        let item3 = DictationHistoryItem(rawText: "three", finalText: "3")
        _ = bridge.appendHistoryItem(item1, maxCount: 2)
        _ = bridge.appendHistoryItem(item2, maxCount: 2)
        let capped = bridge.appendHistoryItem(item3, maxCount: 2)
        XCTAssertEqual(capped.map(\.rawText), ["three", "two"])
        XCTAssertEqual(bridge.readHistory().map(\.rawText), ["three", "two"])
    }

    func testDictationBridgeGracefulUnavailableAndDefaultsFallback() {
        let unavailableResolver = AppGroupResolver(
            mobileProvisionDataProvider: { nil },
            infoPlistGroupProvider: { nil },
            fallbackGroupID: "group.unavailable",
            containerURLProvider: { _ in nil }
        )

        let noOpBridge = DictationBridge(resolver: unavailableResolver, fallbackDefaults: nil)
        XCTAssertFalse(noOpBridge.isSharedContainerAvailable)
        XCTAssertFalse(noOpBridge.writeState(DictationState(phase: .listening), notify: false))
        XCTAssertNil(noOpBridge.readState())
        XCTAssertEqual(noOpBridge.readHistory(), [])

        let suiteName = "LocalTypelessIPCTests.\(UUID().uuidString)"
        let defaults = UserDefaults(suiteName: suiteName)!
        defer { defaults.removePersistentDomain(forName: suiteName) }

        let fallbackBridge = DictationBridge(resolver: unavailableResolver, fallbackDefaults: defaults)
        XCTAssertFalse(fallbackBridge.isSharedContainerAvailable)
        let savedSettings = SharedSettings(selectedPresetID: "en_clean")
        XCTAssertTrue(fallbackBridge.writeSettings(savedSettings))
        XCTAssertEqual(fallbackBridge.readSettings(), savedSettings)

        XCTAssertNil(noOpBridge.readKeyboardHeartbeat())
        XCTAssertFalse(noOpBridge.writeKeyboardHeartbeat(KeyboardHeartbeat(hasFullAccess: true)))
        XCTAssertNil(noOpBridge.readLastCommittedSessionID())
        XCTAssertFalse(noOpBridge.writeLastCommittedSessionID("sess-noop"))

        XCTAssertTrue(fallbackBridge.writeLastCommittedSessionID("sess-defaults"))
        XCTAssertEqual(fallbackBridge.readLastCommittedSessionID(), "sess-defaults")
        XCTAssertNotNil(defaults.data(forKey: SharedConstants.lastCommittedSessionKey))
    }

    func testKeyboardHeartbeatAndLastCommittedSessionRoundTrip() throws {
        let tempDir = FileManager.default.temporaryDirectory
            .appendingPathComponent("LocalTypelessKeyboardIPCTests-\(UUID().uuidString)", isDirectory: true)
        defer { try? FileManager.default.removeItem(at: tempDir) }

        let resolver = AppGroupResolver(
            mobileProvisionDataProvider: { nil },
            infoPlistGroupProvider: { "group.test.localtypeless" },
            fallbackGroupID: "group.test.fallback",
            containerURLProvider: { id in
                id == "group.test.localtypeless" ? tempDir : nil
            }
        )
        let bridge = DictationBridge(resolver: resolver, fallbackDefaults: nil)

        XCTAssertNil(bridge.readKeyboardHeartbeat())
        XCTAssertNil(bridge.readLastCommittedSessionID())

        let seenAt = Date(timeIntervalSince1970: 1_797_918_200.25)
        let heartbeat = KeyboardHeartbeat(
            lastSeenAt: seenAt,
            hasFullAccess: true,
            lastCommittedSessionID: "sess-hb-1"
        )
        XCTAssertTrue(bridge.writeKeyboardHeartbeat(heartbeat))
        let decodedHeartbeat = try XCTUnwrap(bridge.readKeyboardHeartbeat())
        XCTAssertEqual(decodedHeartbeat, heartbeat)

        // Falls back to heartbeat's lastCommittedSessionID until explicit persistence overrides it.
        XCTAssertEqual(bridge.readLastCommittedSessionID(), "sess-hb-1")

        XCTAssertTrue(bridge.writeLastCommittedSessionID("sess-explicit-2"))
        XCTAssertEqual(bridge.readLastCommittedSessionID(), "sess-explicit-2")

        // Writing a heartbeat without session ID does not clobber explicit persistence.
        let laterHeartbeat = KeyboardHeartbeat(lastSeenAt: seenAt.addingTimeInterval(5), hasFullAccess: true)
        XCTAssertTrue(bridge.writeKeyboardHeartbeat(laterHeartbeat))
        XCTAssertEqual(bridge.readLastCommittedSessionID(), "sess-explicit-2")

        // Explicit empty string clears instead of resurrecting an older heartbeat value.
        XCTAssertTrue(bridge.writeKeyboardHeartbeat(heartbeat))
        XCTAssertTrue(bridge.writeLastCommittedSessionID(""))
        XCTAssertNil(bridge.readLastCommittedSessionID())
    }

    func testRefreshAppGroupStatusAndConcurrentHistoryAppend() throws {
        let tempDir = FileManager.default.temporaryDirectory
            .appendingPathComponent("LocalTypelessRefreshIPCTests-\(UUID().uuidString)", isDirectory: true)
        defer { try? FileManager.default.removeItem(at: tempDir) }

        final class ContainerBox: @unchecked Sendable {
            private let lock = NSLock()
            private var url: URL?

            func get() -> URL? { lock.withLock { url } }
            func set(_ newValue: URL?) { lock.withLock { url = newValue } }
        }

        let box = ContainerBox()
        let resolver = AppGroupResolver(
            mobileProvisionDataProvider: { nil },
            infoPlistGroupProvider: { "group.test.dynamic" },
            fallbackGroupID: "group.test.fallback",
            containerURLProvider: { id in
                id == "group.test.dynamic" ? box.get() : nil
            }
        )
        let bridge = DictationBridge(resolver: resolver, fallbackDefaults: nil)
        XCTAssertFalse(bridge.isSharedContainerAvailable)
        XCTAssertEqual(bridge.appGroupStatus.source, .unavailable)

        box.set(tempDir)
        let refreshed = bridge.refreshAppGroupStatus()
        XCTAssertTrue(refreshed.isAvailable)
        XCTAssertEqual(refreshed.source, .infoPlist)
        XCTAssertEqual(refreshed.resolvedGroupID, "group.test.dynamic")
        XCTAssertEqual(refreshed.containerURL, tempDir)
        XCTAssertEqual(bridge.appGroupStatus, refreshed)
        XCTAssertTrue(bridge.isSharedContainerAvailable)

        let total = 24
        DispatchQueue.concurrentPerform(iterations: total) { idx in
            let item = DictationHistoryItem(rawText: "raw-\(idx)", finalText: "final-\(idx)")
            _ = bridge.appendHistoryItem(item, maxCount: 50)
        }
        let saved = bridge.readHistory()
        XCTAssertEqual(saved.count, total)
        XCTAssertEqual(Set(saved.map(\.rawText)).count, total)
    }

    // MARK: - DiagnosticsLog

    func testDiagnosticsLogRingBufferFormattingClearAndNotification() throws {
        let center = NotificationCenter()
        let log = DiagnosticsLog(maxEntries: 250, mirrorToOSLog: false, notificationCenter: center)
        XCTAssertEqual(DiagnosticsLog.defaultMaxEntries, 250)

        final class CounterBox: @unchecked Sendable {
            private let lock = NSLock()
            private var value = 0
            func increment() { lock.withLock { value += 1 } }
            func get() -> Int { lock.withLock { value } }
        }
        let notifications = CounterBox()
        let observer = center.addObserver(
            forName: DiagnosticsLog.didAppendNotification,
            object: log,
            queue: nil
        ) { _ in
            notifications.increment()
        }
        defer { center.removeObserver(observer) }

        XCTAssertEqual(log.formattedReport(), "")
        XCTAssertTrue(log.formattedReport(header: "Device: iPhone").contains("(empty)"))

        let fixedDate = Date(timeIntervalSince1970: 1_797_918_123.456)
        let sampleEntry = DiagnosticEntry(
            timestamp: fixedDate,
            level: .warning,
            category: "audio",
            message: "quiet clip"
        )
        let pattern = #"^\d{2}:\d{2}:\d{2}\.\d{3} \| WRN \| audio \| quiet clip$"#
        XCTAssertNotNil(sampleEntry.formattedLine.range(of: pattern, options: .regularExpression))
        XCTAssertEqual(DiagnosticLevel.debug.shortTag, "DBG")
        XCTAssertEqual(DiagnosticLevel.info.shortTag, "INF")
        XCTAssertEqual(DiagnosticLevel.warning.shortTag, "WRN")
        XCTAssertEqual(DiagnosticLevel.error.shortTag, "ERR")

        for i in 0..<260 {
            log.info("cat", "msg-\(i)")
        }
        let snap = log.snapshot()
        XCTAssertEqual(snap.count, 250)
        XCTAssertEqual(snap.first?.message, "msg-10")
        XCTAssertEqual(snap.last?.message, "msg-259")
        XCTAssertEqual(log.count, 250)
        XCTAssertEqual(notifications.get(), 260)

        let report = log.formattedReport(header: "Build: 0.1.1")
        XCTAssertTrue(report.hasPrefix("Build: 0.1.1\n\n--- Diagnostics Log (250 entries) ---\n"))
        XCTAssertTrue(report.contains(" | INF | cat | msg-259"))

        log.debug("d", "dbg")
        log.warning("w", "wrn")
        log.error("e", "err")
        XCTAssertEqual(log.snapshot().suffix(3).map(\.level), [.debug, .warning, .error])

        log.clear()
        XCTAssertEqual(log.count, 0)
        XCTAssertEqual(log.snapshot(), [])
        XCTAssertEqual(log.formattedReport(), "")
        XCTAssertEqual(notifications.get(), 264)
    }

    func testDiagnosticsLogThreadSafety() {
        let log = DiagnosticsLog(maxEntries: 250, mirrorToOSLog: false, notificationCenter: NotificationCenter())
        DispatchQueue.concurrentPerform(iterations: 400) { idx in
            switch idx % 4 {
            case 0:
                log.debug("t", "d-\(idx)")
            case 1:
                log.info("t", "i-\(idx)")
            case 2:
                log.warning("t", "w-\(idx)")
            default:
                log.error("t", "e-\(idx)")
            }
            if idx % 20 == 0 {
                _ = log.snapshot()
            }
            if idx % 50 == 0 {
                _ = log.formattedReport(header: "hdr")
            }
        }
        XCTAssertEqual(log.count, 250)
        XCTAssertEqual(log.snapshot().count, 250)
    }
}
