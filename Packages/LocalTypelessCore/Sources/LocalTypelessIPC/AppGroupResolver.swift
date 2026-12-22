// SPDX-License-Identifier: Apache-2.0

import Foundation

/// Diagnostics describing how the active App Group container was resolved at runtime.
public struct AppGroupStatus: Sendable, Equatable {
    public enum Source: String, Codable, Sendable, Equatable {
        case provisioningProfile
        case infoPlist
        case fallback
        case unavailable
    }

    public let resolvedGroupID: String?
    public let containerURL: URL?
    public let source: Source

    public var isAvailable: Bool {
        resolvedGroupID != nil && containerURL != nil
    }

    public init(
        resolvedGroupID: String?,
        containerURL: URL?,
        source: Source
    ) {
        self.resolvedGroupID = resolvedGroupID
        self.containerURL = containerURL
        self.source = source
    }
}

/// Dynamically discovers the active App Group identifier at runtime so re-signed IPAs
/// (SideStore, AltStore, Xcode Personal Team, TrollStore) keep working even when the
/// group prefix is rewritten or entitlements are stripped.
public struct AppGroupResolver: Sendable {
    public typealias MobileProvisionDataProvider = @Sendable () -> Data?
    public typealias InfoPlistGroupProvider = @Sendable () -> String?
    public typealias ContainerURLProvider = @Sendable (String) -> URL?

    private static let applicationGroupsEntitlementKey = "com.apple.security.application-groups"
    private static let entitlementsKey = "Entitlements"
    private static let xmlMarker = Data("<?xml".utf8)
    private static let plistEndMarker = Data("</plist>".utf8)

    public static let shared = AppGroupResolver()

    private let mobileProvisionDataProvider: MobileProvisionDataProvider
    private let infoPlistGroupProvider: InfoPlistGroupProvider
    private let fallbackGroupID: String
    private let containerURLProvider: ContainerURLProvider

    public init(
        mobileProvisionDataProvider: @escaping MobileProvisionDataProvider = {
            guard let url = Bundle.main.url(forResource: "embedded", withExtension: "mobileprovision") else {
                return nil
            }
            return try? Data(contentsOf: url)
        },
        infoPlistGroupProvider: @escaping InfoPlistGroupProvider = {
            Bundle.main.object(forInfoDictionaryKey: SharedConstants.appGroupInfoPlistKey) as? String
        },
        fallbackGroupID: String = SharedConstants.defaultAppGroupFallback,
        containerURLProvider: @escaping ContainerURLProvider = { groupID in
            FileManager.default.containerURL(forSecurityApplicationGroupIdentifier: groupID)
        }
    ) {
        self.mobileProvisionDataProvider = mobileProvisionDataProvider
        self.infoPlistGroupProvider = infoPlistGroupProvider
        self.fallbackGroupID = fallbackGroupID
        self.containerURLProvider = containerURLProvider
    }

    /// Resolves the first usable App Group in priority order:
    /// 1. `embedded.mobileprovision` `Entitlements["com.apple.security.application-groups"]`
    /// 2. `Info.plist` key `AppGroupIdentifier`
    /// 3. `SharedConstants.defaultAppGroupFallback`
    /// 4. `.unavailable` when no container is accessible
    public func resolve() -> AppGroupStatus {
        if let profileData = mobileProvisionDataProvider() {
            for candidate in Self.extractAppGroups(fromMobileProvision: profileData) {
                if let url = containerURLProvider(candidate) {
                    return AppGroupStatus(
                        resolvedGroupID: candidate,
                        containerURL: url,
                        source: .provisioningProfile
                    )
                }
            }
        }

        if let rawInfoGroup = infoPlistGroupProvider()?.trimmingCharacters(in: .whitespacesAndNewlines),
           !rawInfoGroup.isEmpty,
           let url = containerURLProvider(rawInfoGroup) {
            return AppGroupStatus(
                resolvedGroupID: rawInfoGroup,
                containerURL: url,
                source: .infoPlist
            )
        }

        let trimmedFallback = fallbackGroupID.trimmingCharacters(in: .whitespacesAndNewlines)
        if !trimmedFallback.isEmpty, let url = containerURLProvider(trimmedFallback) {
            return AppGroupStatus(
                resolvedGroupID: trimmedFallback,
                containerURL: url,
                source: .fallback
            )
        }

        return AppGroupStatus(
            resolvedGroupID: nil,
            containerURL: nil,
            source: .unavailable
        )
    }

    /// Extracts the XML plist payload located between `<?xml` and `</plist>` inside a CMS-signed
    /// `.mobileprovision` blob using pure public Foundation APIs.
    public static func extractPlistData(fromMobileProvision data: Data) -> Data? {
        guard let startRange = data.range(of: xmlMarker),
              let endRange = data.range(of: plistEndMarker, options: [], in: startRange.lowerBound..<data.endIndex) else {
            return nil
        }
        return data.subdata(in: startRange.lowerBound..<endRange.upperBound)
    }

    /// Extracts ordered, non-empty, deduplicated App Group identifiers from a provisioning XML plist.
    public static func extractAppGroups(fromPlistData plistData: Data) -> [String] {
        guard let object = try? PropertyListSerialization.propertyList(
            from: plistData,
            options: [],
            format: nil
        ),
        let root = object as? [String: Any],
        let entitlements = root[entitlementsKey] as? [String: Any],
        let rawGroups = entitlements[applicationGroupsEntitlementKey] as? [String] else {
            return []
        }

        var seen = Set<String>()
        var result: [String] = []
        for group in rawGroups {
            let trimmed = group.trimmingCharacters(in: .whitespacesAndNewlines)
            if !trimmed.isEmpty && seen.insert(trimmed).inserted {
                result.append(trimmed)
            }
        }
        return result
    }

    /// Convenience helper combining XML extraction and entitlement parsing on raw `.mobileprovision` bytes.
    public static func extractAppGroups(fromMobileProvision data: Data) -> [String] {
        guard let plistData = extractPlistData(fromMobileProvision: data) else {
            return []
        }
        return extractAppGroups(fromPlistData: plistData)
    }
}
