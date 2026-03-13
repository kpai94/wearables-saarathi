/*
 * LetterStabilizer.swift
 *
 * Swift port of stabilizer.py + word_buffer.py
 * Prevents flickering output by requiring letters to be held for
 * a minimum number of frames before emitting.
 */

import Foundation

// MARK: - Letter Stabilizer

enum LetterState {
    case idle
    case candidate
    case confirmed
    case transitioning
}

struct StabilizerResult {
    let emittedLetter: String?
    let emitSpace: Bool
}

class LetterStabilizer {
    let confidenceThreshold: Float
    let holdFrames: Int
    let transitionThreshold: Int
    let wordPauseFrames: Int

    private(set) var state: LetterState = .idle
    private var candidateLetter: String?
    private var holdCount: Int = 0
    private var lowConfCount: Int = 0
    private var noHandCount: Int = 0

    init(
        confidenceThreshold: Float = 0.80,
        holdFrames: Int = 12,
        transitionThreshold: Int = 5,
        wordPauseFrames: Int = 45
    ) {
        self.confidenceThreshold = confidenceThreshold
        self.holdFrames = holdFrames
        self.transitionThreshold = transitionThreshold
        self.wordPauseFrames = wordPauseFrames
    }

    func update(predictedLetter: String?, confidence: Float, handDetected: Bool) -> StabilizerResult {
        var emittedLetter: String? = nil
        var emitSpace = false

        // Track no-hand frames.
        // Use gradual decrement instead of hard reset so that brief phantom
        // detections (common with glasses camera noise) don't fully reset the counter.
        if !handDetected {
            noHandCount += 1
        } else if confidence >= 0.5 {
            // Confident hand detection — fully reset
            noHandCount = 0
        } else {
            // Low-confidence hand detection — only partially reduce the counter.
            // This prevents noisy frames from blocking word boundaries.
            noHandCount = max(noHandCount - 2, 0)
        }

        switch state {
        case .idle:
            if handDetected && confidence >= confidenceThreshold {
                candidateLetter = predictedLetter
                holdCount = 1
                state = .candidate
            } else if noHandCount >= wordPauseFrames {
                emitSpace = true
                noHandCount = 0
            }

        case .candidate:
            if predictedLetter == candidateLetter && confidence >= confidenceThreshold {
                holdCount += 1
                if holdCount >= holdFrames {
                    emittedLetter = candidateLetter
                    state = .confirmed
                    lowConfCount = 0
                }
            } else {
                state = .idle
                candidateLetter = nil
                holdCount = 0
            }

        case .confirmed:
            if confidence < confidenceThreshold || !handDetected {
                lowConfCount += 1
                if lowConfCount >= transitionThreshold {
                    state = .transitioning
                    lowConfCount = 0
                }
            } else if predictedLetter != candidateLetter {
                state = .transitioning
                lowConfCount = 0
            }

        case .transitioning:
            if handDetected && confidence >= confidenceThreshold {
                candidateLetter = predictedLetter
                holdCount = 1
                state = .candidate
            } else if noHandCount >= wordPauseFrames {
                emitSpace = true
                noHandCount = 0
                state = .idle
            }
        }

        return StabilizerResult(emittedLetter: emittedLetter, emitSpace: emitSpace)
    }

    func reset() {
        state = .idle
        candidateLetter = nil
        holdCount = 0
        lowConfCount = 0
        noHandCount = 0
    }
}

// MARK: - Word Buffer

class WordBuffer: ObservableObject {
    @Published private(set) var currentWord: String = ""
    @Published private(set) var completedWords: [String] = []
    @Published private(set) var fullText: String = ""

    private var currentLetters: [String] = []
    private let maxHistory: Int

    init(maxHistory: Int = 20) {
        self.maxHistory = maxHistory
    }

    func addLetter(_ letter: String) {
        currentLetters.append(letter)
        updatePublished()
    }

    func addSpace() {
        guard !currentLetters.isEmpty else { return }
        let word = currentLetters.joined()
        completedWords.append(word)
        if completedWords.count > maxHistory {
            completedWords.removeFirst()
        }
        currentLetters.removeAll()
        updatePublished()
    }

    func backspace() {
        guard !currentLetters.isEmpty else { return }
        currentLetters.removeLast()
        updatePublished()
    }

    func clear() {
        currentLetters.removeAll()
        updatePublished()
    }

    func clearAll() {
        currentLetters.removeAll()
        completedWords.removeAll()
        updatePublished()
    }

    private func updatePublished() {
        currentWord = currentLetters.joined()
        var parts = completedWords
        if !currentLetters.isEmpty {
            parts.append(currentLetters.joined())
        }
        fullText = parts.joined(separator: " ")
    }
}
