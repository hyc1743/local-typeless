// SPDX-License-Identifier: Apache-2.0
//
// `PromptPreset.englishClean` reproduces the Apache-2.0 few-shot prompt template from
// luokelabs/qwen3.5-0.8b-ane (`examples/prompt.txt`).

import Foundation

/// Few-shot completion preset for `Qwen3.5-0.8B-Base`.
///
/// Because the model is a completion base model (not chat-instruct), every enabled preset uses a
/// fixed prefix ending in `\n` followed by `Spoken: {transcript}\nClean:`, enabling KV and
/// DeltaNet prefix caching identically across all presets.
public struct PromptPreset: Codable, Sendable, Equatable, Identifiable {
    public var id: String
    public var name: String
    public var localizedSubtitle: String
    public var prefixText: String
    public var isBuiltIn: Bool
    public var enabled: Bool

    public static let defaultID = "bilingual_clean"

    public init(
        id: String,
        name: String,
        localizedSubtitle: String = "",
        prefixText: String,
        isBuiltIn: Bool = false,
        enabled: Bool = true
    ) {
        self.id = id
        self.name = name
        self.localizedSubtitle = localizedSubtitle
        self.prefixText = prefixText
        self.isBuiltIn = isBuiltIn
        self.enabled = enabled
    }

    /// Ensures non-empty prefixes always terminate with `\n` so the `Spoken: ` seam stays aligned.
    public var normalizedPrefixText: String {
        guard !prefixText.isEmpty else { return "" }
        return prefixText.hasSuffix("\n") ? prefixText : (prefixText + "\n")
    }

    /// Builds the full completion prompt for a spoken transcript.
    ///
    /// When `enabled` is `false` (passthrough mode), returns `transcript` unchanged.
    /// Otherwise normalizes full-width punctuation to ASCII if no CJK/Kana/Hangul characters are
    /// present, collapses internal newlines to spaces, and appends `Spoken: <text>\nClean:`.
    public func buildPrompt(for transcript: String) -> String {
        guard enabled else { return transcript }
        let singleLine = transcript
            .replacingOccurrences(of: "\r\n", with: " ")
            .replacingOccurrences(of: "\n", with: " ")
            .replacingOccurrences(of: "\r", with: " ")
            .trimmingCharacters(in: .whitespacesAndNewlines)
        let normalized = Self.normalizeFullWidthPunctuationIfNoCJK(singleLine)
        return "\(normalizedPrefixText)Spoken: \(normalized)\nClean:"
    }

    /// Normalizes full-width CJK punctuation to ASCII when the transcript contains no CJK/Kana/Hangul.
    ///
    /// Under 4-bit LUT quantization, stray full-width punctuation inside English transcripts can
    /// shift borderline `?`/`.` probabilities. Applying this only for non-CJK text prevents drift
    /// at zero runtime latency cost while leaving Chinese, Japanese, and Korean text untouched.
    public static func normalizeFullWidthPunctuationIfNoCJK(_ text: String) -> String {
        guard !containsCJK(text) else { return text }

        var result = String()
        result.reserveCapacity(text.count)

        for scalar in text.unicodeScalars {
            switch scalar.value {
            case 0xFF0C: result.append(",")  // ，
            case 0x3002: result.append(".")  // 。
            case 0xFF1F: result.append("?")  // ？
            case 0xFF01: result.append("!")  // ！
            case 0xFF1A: result.append(":")  // ：
            case 0xFF1B: result.append(";")  // ；
            case 0x3001: result.append(",")  // 、
            case 0xFF08: result.append("(")  // （
            case 0xFF09: result.append(")")  // ）
            case 0xFF3B, 0x3010: result.append("[")  // ［ 【
            case 0xFF3D, 0x3011: result.append("]")  // ］ 】
            case 0x201C, 0x201D: result.append("\"") // “ ”
            case 0x2018, 0x2019: result.append("'")  // ‘ ’
            case 0xFF5E: result.append("~")  // ～
            case 0xFF0D: result.append("-")  // －
            case 0x3000: result.append(" ")  // Ideographic space
            default:
                result.unicodeScalars.append(scalar)
            }
        }
        return result
    }

    /// Returns `true` if `text` contains any CJK ideograph, Kana, or Hangul scalar.
    public static func containsCJK(_ text: String) -> Bool {
        for scalar in text.unicodeScalars {
            switch scalar.value {
            case 0x1100...0x11FF,   // Hangul Jamo
                 0x3040...0x309F,   // Hiragana
                 0x30A0...0x30FF,   // Katakana
                 0x31F0...0x31FF,   // Katakana Phonetic Extensions
                 0x3400...0x4DBF,   // CJK Unified Ideographs Extension A
                 0x4E00...0x9FFF,   // CJK Unified Ideographs
                 0xAC00...0xD7AF,   // Hangul Syllables
                 0xF900...0xFAFF,   // CJK Compatibility Ideographs
                 0x20000...0x2A6DF, // CJK Extension B
                 0x2A700...0x2B73F, // CJK Extension C
                 0x2B740...0x2B81F, // CJK Extension D
                 0x2B820...0x2CEAF, // CJK Extension E
                 0x2CEB0...0x2EBEF, // CJK Extension F
                 0x30000...0x3134F: // CJK Extension G
                return true
            default:
                continue
            }
        }
        return false
    }

    // MARK: - Built-in Presets

    /// Verbatim Apache-2.0 English prompt from `luokelabs/qwen3.5-0.8b-ane/examples/prompt.txt`.
    public static let englishClean = PromptPreset(
        id: "en_clean",
        name: "English",
        localizedSubtitle: "Clean fillers, repeats & numbers",
        prefixText: """
        Spoken text is cleaned up: self-corrections, fillers and repeats are removed, numbers become digits.

        Spoken: Let's have dinner on Thursday. No, sorry, Friday night.
        Clean: Let's have dinner on Friday night.

        Spoken: Um, so she was like saying, you know, perhaps the the room is just too small.
        Clean: She was saying perhaps the room is just too small.

        Spoken: The ticket costs forty dollars and the show is on May second.
        Clean: The ticket costs $40 and the show is on May 2.

        Spoken: The laptop was twelve hundred dollars.
        Clean: The laptop was $1,200.

        Spoken: Give the keys to Anna, sorry, I mean Peter, before you leave.
        Clean: Give the keys to Peter before you leave.

        Spoken: Send the report to Mark. No. Wait. Send it to Lisa.
        Clean: Send the report to Lisa.

        Spoken: Can you call me at three? No. Wait. At four.
        Clean: Can you call me at four?

        Spoken: It's very, very cold outside today.
        Clean: It's very, very cold outside today.

        Spoken: So, basically, uh, the printer is, like, broken again.
        Clean: The printer is broken again.

        Spoken: I ordered two, no, three pizzas for tonight.
        Clean: I ordered three pizzas for tonight.

        Spoken: Summarize this page and email it to me.
        Clean: Summarize this page and email it to me.

        Spoken: Can you, can you open the the window?
        Clean: Can you open the window?

        Spoken: Where is the nearest bank?
        Clean: Where is the nearest bank?

        """ + "\n",
        isBuiltIn: true,
        enabled: true
    )

    /// Concise bilingual English + Chinese spoken cleanup preset.
    public static let bilingualClean = PromptPreset(
        id: "bilingual_clean",
        name: "中英",
        localizedSubtitle: "Bilingual EN/ZH spoken cleanup",
        prefixText: """
        Spoken text is cleaned up in its original language: self-corrections, fillers and repeats are removed, numbers become digits.

        Spoken: 嗯，我觉得这个方案就是那个，呃，可以先上线测试一下。
        Clean: 我觉得这个方案可以先上线测试一下。

        Spoken: 把会议改到周三，不对，周四下午三点。
        Clean: 把会议改到周四下午3点。

        Spoken: 这个耳机花了两百五十块钱，然后是五月三号买的。
        Clean: 这个耳机花了250元，是5月3日买的。

        Spoken: 我我我刚刚把文件发发发给你了，你帮我看一下。
        Clean: 我刚刚把文件发给你了，你帮我看一下。

        Spoken: 嗯，这个 API 的 latency，不对，我是说 throughput 提升了不少。
        Clean: 这个 API 的 throughput 提升了不少。

        Spoken: 今天真的非常非常冷，记得多穿点。
        Clean: 今天真的非常非常冷，记得多穿点。

        Spoken: Um, so we should ship the PR on Tuesday. No, wait, Wednesday morning.
        Clean: We should ship the PR on Wednesday morning.

        Spoken: Basically, uh, the ticket costs twenty-five dollars and it's due on May second.
        Clean: The ticket costs $25 and it's due on May 2.

        Spoken: Can you, can you send the the build link to Lisa?
        Clean: Can you send the build link to Lisa?

        Spoken: 明天上午十点跟 Mike sync 一下进度吧？
        Clean: 明天上午10点跟 Mike sync 一下进度吧？

        """ + "\n",
        isBuiltIn: true,
        enabled: true
    )

    /// Chinese spoken cleanup preset.
    public static let chineseClean = PromptPreset(
        id: "zh_clean",
        name: "中文",
        localizedSubtitle: "去口头禅、去重复、改口更正、数字规范",
        prefixText: """
        把口语转写整理成自然流畅的书面句子：去除口头禅、重复词和改口前的错误内容，保留原意，数字转为阿拉伯数字。

        Spoken: 嗯，那个，我们明天早上九点半在会议室见面吧。
        Clean: 我们明天早上9点半在会议室见面吧。

        Spoken: 帮我把邮件发给张三，不对，发给李四，谢谢。
        Clean: 帮我把邮件发给李四，谢谢。

        Spoken: 呃，这个这个价格是三千五百块，然后，就是说还能便宜一点吗？
        Clean: 这个价格是3500元，还能便宜一点吗？

        Spoken: 我买了两个，哦不，三个苹果，一共花了十五块钱。
        Clean: 我买了3个苹果，一共花了15元。

        Spoken: 他他他刚才说，好像是周二，不对，周三截止。
        Clean: 他刚才说周三截止。

        Spoken: 今天外面真的特别特别热。
        Clean: 今天外面真的特别特别热。

        Spoken: 那个，能不能帮我查一下最近的地铁站在哪儿？
        Clean: 能不能帮我查一下最近的地铁站在哪儿？

        Spoken: 这份报告一共十二页，你下午两点之前发给我。
        Clean: 这份报告一共12页，你下午2点之前发给我。

        Spoken: 总结一下这个网页，然后发到我邮箱。
        Clean: 总结一下这个网页，然后发到我邮箱。

        """ + "\n",
        isBuiltIn: true,
        enabled: true
    )

    /// Concise Chinese written-style cleanup preset.
    public static let chineseConcise = PromptPreset(
        id: "zh_concise",
        name: "简洁",
        localizedSubtitle: "书面精炼、去冗余表达",
        prefixText: """
        把口语精简为干练清晰的书面表达：去掉寒暄废话、口头禅、重复和改口内容，保留关键信息与准确数字。

        Spoken: 嗯，不好意思麻烦你一下，我想问问咱们这个需求能不能改到下周二，不对，下周三再上。
        Clean: 麻烦确认下这个需求能否改到下周三上线。

        Spoken: 我觉得就是说这个页面的加载速度好像有点慢，可能得优化一下。
        Clean: 这个页面加载偏慢，需要优化。

        Spoken: 呃，我刚看了一下账单，一共是两千四百块钱，预计三月五号付款。
        Clean: 账单总额2400元，预计3月5日付款。

        Spoken: 你方便的话能不能把刚才开会记录的那几个待办事项整理好发群里。
        Clean: 请把会议待办整理发到群里。

        Spoken: 那个，我昨天说的那个方案二其实不太合适，还是用方案一吧。
        Clean: 昨天提到的方案二不太合适，改用方案一。

        Spoken: Um, just checking in, could you please review the PR before five pm?
        Clean: Could you review the PR before 5 PM?

        Spoken: 我们今天下午三点到四点开个短会过一下发布清单。
        Clean: 今天15:00-16:00开短会过发布清单。

        """ + "\n",
        isBuiltIn: true,
        enabled: true
    )

    /// Passthrough preset (skips Qwen3.5-0.8B cleanup and keeps raw ASR output).
    public static let off = PromptPreset(
        id: "off",
        name: "原文",
        localizedSubtitle: "Skip cleanup (ASR only)",
        prefixText: "",
        isBuiltIn: true,
        enabled: false
    )

    public static let builtIn: [PromptPreset] = [
        .englishClean,
        .bilingualClean,
        .chineseClean,
        .chineseConcise,
        .off
    ]
}
