/*
 * SentenceInterpreter.swift
 *
 * Streams fingerspelled letters to Azure OpenAI for real-time sentence
 * interpretation with eager TTS.
 *
 * Two modes controlled by `gestureControlled`:
 *
 * gestureControlled = false (default):
 *   - Eager TTS: speak completed words as soon as the LLM identifies them.
 *   - Auto sentence-end after ~2.5s of no hand.
 *
 * gestureControlled = true (when gesture detection is active):
 *   - LLM still runs on every letter (for the live interpretation UI).
 *   - TTS is SUPPRESSED until an explicit word boundary or sentence end
 *     is triggered by a thumbs-up gesture.
 *   - Auto sentence-end on idle is DISABLED.
 */

import AVFoundation
import Foundation

// MARK: - Speech Language

/// A language the interpreter can translate + speak into.
struct SpeechLanguage: Identifiable, Hashable {
    let id: String           // BCP 47 code (e.g., "en-US")
    let name: String         // Display name (e.g., "English")
    let flag: String         // Emoji flag
    let promptName: String   // Name used in LLM prompt (e.g., "Spanish")

    /// All supported languages. English is first (default / no translation).
    static let supported: [SpeechLanguage] = [
        SpeechLanguage(id: "en-US", name: "English",    flag: "🇺🇸", promptName: "English"),
        SpeechLanguage(id: "es-ES", name: "Spanish",    flag: "🇪🇸", promptName: "Spanish"),
        SpeechLanguage(id: "fr-FR", name: "French",     flag: "🇫🇷", promptName: "French"),
        SpeechLanguage(id: "de-DE", name: "German",     flag: "🇩🇪", promptName: "German"),
        SpeechLanguage(id: "hi-IN", name: "Hindi",      flag: "🇮🇳", promptName: "Hindi"),
        SpeechLanguage(id: "zh-CN", name: "Chinese",    flag: "🇨🇳", promptName: "Mandarin Chinese"),
        SpeechLanguage(id: "ja-JP", name: "Japanese",   flag: "🇯🇵", promptName: "Japanese"),
        SpeechLanguage(id: "ko-KR", name: "Korean",     flag: "🇰🇷", promptName: "Korean"),
        SpeechLanguage(id: "pt-BR", name: "Portuguese",  flag: "🇧🇷", promptName: "Brazilian Portuguese"),
        SpeechLanguage(id: "ar-SA", name: "Arabic",     flag: "🇸🇦", promptName: "Arabic"),
        SpeechLanguage(id: "it-IT", name: "Italian",    flag: "🇮🇹", promptName: "Italian"),
        SpeechLanguage(id: "ru-RU", name: "Russian",    flag: "🇷🇺", promptName: "Russian"),
    ]

    /// The default (English — no translation needed).
    static let english = supported[0]

    /// Whether this is the default English (no translation).
    var isEnglish: Bool { id == "en-US" }
}

// MARK: - Sentence Interpreter

@MainActor
class SentenceInterpreter: ObservableObject {

    // MARK: Published State (for UI)

    /// The full letter stream as raw characters (e.g., "H E L L O | H O W")
    @Published private(set) var letterStream: String = ""

    /// The LLM's latest interpretation (e.g., "Hello, how are you")
    @Published private(set) var interpretation: String = ""

    /// What has already been spoken aloud
    @Published private(set) var spokenText: String = ""

    /// Whether an LLM request is currently in flight
    @Published private(set) var isProcessing: Bool = false

    /// Completed sentences from this conversation
    @Published private(set) var completedSentences: [String] = []

    /// The target language for translation + TTS. Changing this resets spoken state.
    @Published var targetLanguage: SpeechLanguage = .english {
        didSet {
            if oldValue.id != targetLanguage.id {
                // Reset spoken word tracking since language changed mid-sentence
                spokenWordCount = 0
                spokenText = ""
                speaker.stopSpeaking(at: .immediate)
                print("[Interpreter] Language changed to \(targetLanguage.name) (\(targetLanguage.id))")
            }
        }
    }

    // MARK: Internal State

    /// Letters in the current word being spelled
    private var currentWordLetters: [String] = []

    /// Completed words (as raw letter groups) in the current sentence
    private var completedWordLetters: [[String]] = []

    /// Debounce timer — reset on each new letter
    private var debounceTask: Task<Void, Never>?

    /// The debounce interval in seconds (lower = more responsive, higher = fewer API calls)
    private let debounceInterval: TimeInterval = 0.2

    /// Long pause detection — frames with no activity
    private var idleFrameCount: Int = 0

    /// Frames before we consider a sentence complete (~2.5s at 24fps)
    private let sentenceEndFrames: Int = 60

    /// Whether we've already flushed on this idle stretch
    private var hasFlushedSentence: Bool = false

    /// Number of words already spoken (index into interpretation words)
    private var spokenWordCount: Int = 0

    // MARK: Gesture Control

    /// When true, TTS is only triggered on explicit word boundary / sentence end
    /// gestures. The LLM still runs for live interpretation display, but no
    /// speech fires mid-typing and auto-sentence-end on idle is disabled.
    var gestureControlled: Bool = false

    // MARK: Components

    private let azureClient: AzureOpenAIClient
    private let speaker: AVSpeechSynthesizer

    // MARK: Init

    init(azureConfig: AzureOpenAIConfig) {
        self.azureClient = AzureOpenAIClient(config: azureConfig)
        self.speaker = AVSpeechSynthesizer()
        print("[Interpreter] Ready — streaming to Azure OpenAI (eager TTS)")
    }

    // MARK: - Public API (called by SaarathiPipeline)

    /// A new confirmed letter has been emitted by the stabilizer.
    func onLetter(_ letter: String) {
        currentWordLetters.append(letter.uppercased())
        idleFrameCount = 0
        hasFlushedSentence = false
        updateLetterStream()
        // LLM call — will eagerly speak completed words
        scheduleLLMCall(isWordBoundary: false)
    }

    /// A word boundary was detected (hand dropped briefly).
    func onWordBoundary() {
        guard !currentWordLetters.isEmpty else { return }
        completedWordLetters.append(currentWordLetters)
        currentWordLetters = []
        idleFrameCount = 0
        hasFlushedSentence = false
        updateLetterStream()
        // Word boundary → fire LLM AND speak everything including last word
        fireLLMCall(isWordBoundary: true, isSentenceEnd: false)
    }

    /// Called on every frame to track idle time for sentence-end detection.
    /// When `gestureControlled` is true, auto-sentence-end is disabled —
    /// the user must explicitly signal sentence end via thumbs-up.
    func onFrame(handDetected: Bool) {
        if !handDetected {
            idleFrameCount += 1
            if !gestureControlled
                && idleFrameCount >= sentenceEndFrames
                && !hasFlushedSentence
            {
                onSentenceEnd()
            }
        } else {
            idleFrameCount = 0
            hasFlushedSentence = false
        }
    }

    /// Long pause detected — flush the current sentence.
    func onSentenceEnd() {
        guard !letterStream.isEmpty else { return }
        hasFlushedSentence = true

        // Commit any in-progress word
        if !currentWordLetters.isEmpty {
            completedWordLetters.append(currentWordLetters)
            currentWordLetters = []
            updateLetterStream()
        }

        // Fire a final LLM call, speak everything, and archive
        fireLLMCall(isWordBoundary: true, isSentenceEnd: true)
    }

    /// Clear the current sentence.
    func clear() {
        currentWordLetters = []
        completedWordLetters = []
        letterStream = ""
        interpretation = ""
        spokenText = ""
        spokenWordCount = 0
        idleFrameCount = 0
        hasFlushedSentence = false
        debounceTask?.cancel()
        DispatchQueue.main.async { [weak self] in
            self?.speaker.stopSpeaking(at: .immediate)
        }
    }

    /// Clear everything including conversation history.
    func clearAll() {
        clear()
        completedSentences = []
    }

    // MARK: - Letter Stream Formatting

    private func updateLetterStream() {
        var parts: [String] = []
        for wordLetters in completedWordLetters {
            parts.append(wordLetters.joined(separator: " "))
        }
        if !currentWordLetters.isEmpty {
            parts.append(currentWordLetters.joined(separator: " "))
        }
        letterStream = parts.joined(separator: " | ")
    }

    // MARK: - Debounced LLM Calls

    private func scheduleLLMCall(isWordBoundary: Bool) {
        debounceTask?.cancel()
        debounceTask = Task { [weak self] in
            try? await Task.sleep(nanoseconds: UInt64(200_000_000)) // 200ms
            guard !Task.isCancelled else { return }
            self?.fireLLMCall(isWordBoundary: isWordBoundary, isSentenceEnd: false)
        }
    }

    private func fireLLMCall(isWordBoundary: Bool, isSentenceEnd: Bool) {
        debounceTask?.cancel()

        let stream = letterStream
        guard !stream.isEmpty else { return }

        isProcessing = true

        // Capture language at call time (it could change between await points)
        let language = targetLanguage

        Task { [weak self] in
            guard let self else { return }

            let result = await self.azureClient.interpret(
                letterStream: stream,
                previousSentences: self.completedSentences,
                targetLanguage: language.isEnglish ? nil : language.promptName
            )

            self.isProcessing = false

            if let interpreted = result {
                self.interpretation = interpreted
                self.speakEagerly(interpretation: interpreted, isWordBoundary: isWordBoundary)
            }

            // If this was a sentence end, archive and reset
            if isSentenceEnd && !self.interpretation.isEmpty {
                // Make sure everything is spoken
                self.speakRemaining()

                self.completedSentences.append(self.interpretation)
                if self.completedSentences.count > 10 {
                    self.completedSentences.removeFirst()
                }
                // Reset for next sentence
                self.completedWordLetters = []
                self.currentWordLetters = []
                self.letterStream = ""
                self.spokenText = ""
                self.spokenWordCount = 0
            }
        }
    }

    // MARK: - Eager TTS

    /// Speak completed words eagerly.
    ///
    /// - If `isWordBoundary` is true: speak ALL words in the interpretation.
    /// - If `isWordBoundary` is false: speak all words EXCEPT the last one
    ///   (which the user is still spelling and might change).
    ///
    /// When `gestureControlled` is true, mid-typing TTS is completely
    /// suppressed — speech only fires on explicit word/sentence gestures.
    ///
    /// Tracks how many words have been spoken to avoid repeating them.
    private func speakEagerly(interpretation: String, isWordBoundary: Bool) {
        // When gesture-controlled, ONLY speak on explicit word boundary / sentence end.
        // LLM still ran (for interpretation UI) but we skip TTS mid-typing.
        if gestureControlled && !isWordBoundary {
            return
        }

        let words = interpretation.split(separator: " ").map(String.init)
        guard !words.isEmpty else { return }

        // How many words are safe to speak?
        let safeWordCount: Int
        if isWordBoundary {
            // Word boundary or sentence end — speak everything
            safeWordCount = words.count
        } else {
            // Mid-typing — hold back the last word (it might change)
            safeWordCount = max(words.count - 1, 0)
        }

        // Only speak words we haven't spoken yet
        guard safeWordCount > spokenWordCount else { return }

        let newWords = words[spokenWordCount..<safeWordCount]
        let toSpeak = newWords.joined(separator: " ")

        guard !toSpeak.isEmpty else { return }

        print("[Interpreter] Speaking (\(targetLanguage.id)): \"\(toSpeak)\" (words \(spokenWordCount + 1)-\(safeWordCount) of \(words.count))")

        let utterance = AVSpeechUtterance(string: toSpeak)
        utterance.voice = AVSpeechSynthesisVoice(language: targetLanguage.id)
        utterance.rate = AVSpeechUtteranceDefaultSpeechRate
        utterance.volume = 1.0
        DispatchQueue.main.async { [weak self] in
            self?.speaker.speak(utterance)
        }

        spokenWordCount = safeWordCount
        spokenText = words[0..<safeWordCount].joined(separator: " ")
    }

    /// Speak any remaining unspoken words (used at sentence end).
    private func speakRemaining() {
        let words = interpretation.split(separator: " ").map(String.init)
        guard words.count > spokenWordCount else { return }

        let remaining = words[spokenWordCount...].joined(separator: " ")
        guard !remaining.isEmpty else { return }

        print("[Interpreter] Speaking remaining (\(targetLanguage.id)): \"\(remaining)\"")

        let utterance = AVSpeechUtterance(string: remaining)
        utterance.voice = AVSpeechSynthesisVoice(language: targetLanguage.id)
        utterance.rate = AVSpeechUtteranceDefaultSpeechRate
        utterance.volume = 1.0
        DispatchQueue.main.async { [weak self] in
            self?.speaker.speak(utterance)
        }

        spokenWordCount = words.count
        spokenText = interpretation
    }
}
