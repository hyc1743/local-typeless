// SPDX-License-Identifier: Apache-2.0

import Foundation

#if canImport(Darwin)
import Darwin
#endif

#if canImport(os)
import os
#endif

/// Lightweight process memory and storage checks using public OS APIs only.
public enum MemoryMonitor {
    private static let bytesPerMiB = 1_048_576

    /// Approximate memory headroom available to this process before Jetsam / pressure (in MiB).
    public static func availableMemoryMB() -> Int {
        #if os(iOS) || os(tvOS) || os(watchOS) || os(visionOS)
        let bytes = os_proc_available_memory()
        guard bytes > 0 else { return 0 }
        return Int(bytes / UInt64(bytesPerMiB))
        #elseif os(macOS)
        var vmStats = vm_statistics64()
        var count = mach_msg_type_number_t(MemoryLayout<vm_statistics64_data_t>.stride / MemoryLayout<integer_t>.stride)
        let result = withUnsafeMutablePointer(to: &vmStats) { statsPtr -> kern_return_t in
            statsPtr.withMemoryRebound(to: integer_t.self, capacity: Int(count)) { intPtr in
                host_statistics64(mach_host_self(), HOST_VM_INFO64, intPtr, &count)
            }
        }
        guard result == KERN_SUCCESS else { return 0 }
        let pageSize = UInt64(max(1, sysconf(_SC_PAGESIZE)))
        let reclaimablePages =
            UInt64(vmStats.free_count) +
            UInt64(vmStats.inactive_count) +
            UInt64(vmStats.purgeable_count)
        let bytes = reclaimablePages &* pageSize
        return Int(bytes / UInt64(bytesPerMiB))
        #else
        return 0
        #endif
    }

    /// Current process physical memory footprint (`task_vm_info.phys_footprint`) in MiB, if available.
    public static func physFootprintMB() -> Int? {
        #if canImport(Darwin)
        var vmInfo = task_vm_info_data_t()
        var vmCount = mach_msg_type_number_t(MemoryLayout<task_vm_info_data_t>.size / MemoryLayout<natural_t>.size)
        let vmResult = withUnsafeMutablePointer(to: &vmInfo) { ptr -> kern_return_t in
            ptr.withMemoryRebound(to: integer_t.self, capacity: Int(vmCount)) { intPtr in
                task_info(mach_task_self_, task_flavor_t(TASK_VM_INFO), intPtr, &vmCount)
            }
        }
        if vmResult == KERN_SUCCESS {
            return Int(vmInfo.phys_footprint / UInt64(bytesPerMiB))
        }

        var basicInfo = mach_task_basic_info()
        var basicCount = mach_msg_type_number_t(MemoryLayout<mach_task_basic_info_data_t>.size / MemoryLayout<natural_t>.size)
        let basicResult = withUnsafeMutablePointer(to: &basicInfo) { ptr -> kern_return_t in
            ptr.withMemoryRebound(to: integer_t.self, capacity: Int(basicCount)) { intPtr in
                task_info(mach_task_self_, task_flavor_t(MACH_TASK_BASIC_INFO), intPtr, &basicCount)
            }
        }
        guard basicResult == KERN_SUCCESS else { return nil }
        return Int(basicInfo.resident_size / UInt64(bytesPerMiB))
        #else
        return nil
        #endif
    }

    /// Free disk bytes available for important usage (falls back to standard volume free capacity).
    public static func availableDiskBytes(at url: URL? = nil) -> Int64 {
        let target = url ?? URL(fileURLWithPath: NSHomeDirectory(), isDirectory: true)
        if let values = try? target.resourceValues(forKeys: [.volumeAvailableCapacityForImportantUsageKey]),
           let capacity = values.volumeAvailableCapacityForImportantUsage,
           capacity > 0 {
            return capacity
        }
        if let values = try? target.resourceValues(forKeys: [.volumeAvailableCapacityKey]),
           let capacity = values.volumeAvailableCapacity,
           capacity > 0 {
            return Int64(capacity)
        }
        return 0
    }

    /// Returns `true` when free disk space meets the recommended 15 GiB ANE compilation floor.
    public static func hasRecommendedCompileDiskSpace(at url: URL? = nil) -> Bool {
        availableDiskBytes(at: url) >= ModelDownloader.recommendedFreeDiskBytes
    }
}
