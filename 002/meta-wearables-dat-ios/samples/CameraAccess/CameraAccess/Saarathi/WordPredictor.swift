/*
 * WordPredictor.swift
 *
 * Predictive word completion for fingerspelled letters.
 * Combines instant local dictionary lookup with optional cloud LLM
 * for context-aware prediction.
 *
 * Architecture:
 *   Letter emitted → WordPredictor.onLetterAdded()
 *       ├── Local: CommonWords prefix match (instant, <5ms)
 *       └── Cloud: LLM contextual prediction (async, 200-500ms)
 *       ↓
 *   Predictions updated → UI shows candidates
 *       ↓
 *   Auto-announce when confident (TTS)
 *
 * The predictor never blocks the main pipeline. Cloud predictions
 * arrive asynchronously and upgrade local predictions when available.
 */

import Foundation

// MARK: - Prediction Source

enum PredictionSource: String {
    case none = "—"
    case local = "local"
    case llm = "LLM"
}

// MARK: - Word Prediction

struct WordPrediction: Identifiable, Equatable {
    let id = UUID()
    let word: String
    let source: PredictionSource
    /// How confident we are (0-1). For local: based on prefix coverage. For LLM: always 0.9+
    let confidence: Float
}

// MARK: - Configuration

struct PredictorConfig {
    /// Minimum letters before showing predictions
    var minPrefixLength: Int = 2
    /// Minimum letters before querying cloud LLM
    var minPrefixForLLM: Int = 3
    /// Maximum number of predictions to show
    var maxPredictions: Int = 3
    /// Minimum letters before auto-announcing a predicted word via TTS
    var autoAnnounceMinLetters: Int = 3
    /// Enable cloud LLM predictions
    var enableLLM: Bool = false
    /// LLM configuration (required if enableLLM is true)
    var llmConfig: LLMConfig?
}

// MARK: - Word Predictor

@MainActor
class WordPredictor: ObservableObject {

    // Published state for UI
    @Published private(set) var predictions: [WordPrediction] = []
    @Published private(set) var topPrediction: WordPrediction?
    @Published private(set) var autoAnnouncedWord: String?

    // Internal state
    private let config: PredictorConfig
    private var llmService: LLMService?
    private var currentPrefix: String = ""
    private var conversationContext: [String] = []
    private var llmPrediction: String?
    private var lastAutoAnnounced: String?

    init(config: PredictorConfig = PredictorConfig()) {
        self.config = config
        if config.enableLLM, let llmConfig = config.llmConfig {
            self.llmService = LLMService(config: llmConfig)
        }
    }

    // MARK: - Public API

    /// Called when a new letter is emitted by the stabilizer.
    ///
    /// - Parameters:
    ///   - prefix: The current partial word (all confirmed letters so far)
    ///   - context: Previously completed words in the conversation
    func onLetterAdded(prefix: String, context: [String]) {
        currentPrefix = prefix.uppercased()
        conversationContext = context

        // Reset auto-announce for new prefix
        autoAnnouncedWord = nil

        // 1. Instant local prediction
        updateLocalPredictions()

        // 2. Async cloud LLM (if enabled & prefix long enough)
        if config.enableLLM, prefix.count >= config.minPrefixForLLM {
            requestLLMPrediction()
        }
    }

    /// Called when the current word is completed (space detected).
    func onWordCompleted(word: String) {
        conversationContext.append(word)
        currentPrefix = ""
        predictions = []
        topPrediction = nil
        autoAnnouncedWord = nil
        llmPrediction = nil
        lastAutoAnnounced = nil
    }

    /// Called when the buffer is cleared.
    func onClear() {
        currentPrefix = ""
        predictions = []
        topPrediction = nil
        autoAnnouncedWord = nil
        llmPrediction = nil
        lastAutoAnnounced = nil
    }

    /// Called when all text is cleared.
    func onClearAll() {
        onClear()
        conversationContext = []
    }

    /// Check if a predicted word should be auto-announced.
    /// Returns the word to announce, or nil.
    func checkAutoAnnounce() -> String? {
        guard currentPrefix.count >= config.autoAnnounceMinLetters,
              let top = topPrediction,
              top.word != lastAutoAnnounced else {
            return nil
        }

        let matchCount = CommonWords.matchCount(prefix: currentPrefix)

        // Auto-announce in these cases:
        let shouldAnnounce: Bool
        if matchCount == 1 {
            // Only one word matches this prefix — very confident
            shouldAnnounce = true
        } else if matchCount <= 3 && currentPrefix.count >= 4 {
            // Very few candidates left with 4+ letters — announce the top one
            shouldAnnounce = true
        } else if top.source == .llm {
            // LLM gave us a contextual prediction — trust it
            shouldAnnounce = true
        } else if matchCount <= 5 && currentPrefix.count >= 5 {
            // 5+ letters with few matches — go ahead
            shouldAnnounce = true
        } else {
            shouldAnnounce = false
        }

        if shouldAnnounce {
            lastAutoAnnounced = top.word
            autoAnnouncedWord = top.word
            print("[Predictor] Auto-announce: \(top.word) (source: \(top.source.rawValue), matches: \(matchCount), prefix: \(currentPrefix.count) chars)")
            return top.word
        }

        return nil
    }

    // MARK: - Local Dictionary Prediction

    private func updateLocalPredictions() {
        guard currentPrefix.count >= config.minPrefixLength else {
            predictions = []
            topPrediction = nil
            return
        }

        let matches = CommonWords.matches(prefix: currentPrefix, limit: config.maxPredictions + 2)

        // Calculate confidence based on how many matches remain
        let totalMatches = CommonWords.matchCount(prefix: currentPrefix)

        var preds: [WordPrediction] = []
        for (i, word) in matches.prefix(config.maxPredictions).enumerated() {
            // Confidence decreases for lower-ranked matches
            let baseConfidence: Float = totalMatches == 1 ? 0.95 : 0.7
            let rankPenalty = Float(i) * 0.15
            let prefixBonus = Float(currentPrefix.count) * 0.05
            let confidence = min(baseConfidence - rankPenalty + prefixBonus, 0.99)

            preds.append(WordPrediction(
                word: word,
                source: .local,
                confidence: max(confidence, 0.1)
            ))
        }

        // If we have an LLM prediction that matches, promote it to the top
        if let llmWord = llmPrediction, llmWord.hasPrefix(currentPrefix) {
            // Remove it from local results if it's there
            preds.removeAll { $0.word == llmWord }
            // Insert at top with high confidence
            preds.insert(WordPrediction(
                word: llmWord,
                source: .llm,
                confidence: 0.92
            ), at: 0)
            // Trim to max
            if preds.count > config.maxPredictions {
                preds = Array(preds.prefix(config.maxPredictions))
            }
        }

        predictions = preds
        topPrediction = preds.first

        if !preds.isEmpty {
            print("[Predictor] '\(currentPrefix)' → \(preds.map { "\($0.word)(\($0.source.rawValue))" }.joined(separator: ", ")) [\(totalMatches) total matches]")
        }
    }

    // MARK: - Cloud LLM Prediction

    private func requestLLMPrediction() {
        guard let llm = llmService else { return }

        let prefix = currentPrefix
        let context = conversationContext

        Task {
            if let predicted = await llm.predictWord(prefix: prefix, context: context) {
                // Only update if we're still on the same or longer prefix
                if self.currentPrefix.hasPrefix(prefix) || self.currentPrefix == prefix {
                    self.llmPrediction = predicted
                    // Re-run local predictions to merge in the LLM result
                    self.updateLocalPredictions()
                }
            }
        }
    }
}
