/*
 * GestureDetector.swift
 *
 * Detects command gestures (e.g., thumbs-up) from normalized hand landmarks.
 * These gestures are NOT ASL letters — they serve as interaction controls.
 *
 * Currently supported:
 *   - THUMBS_UP: All fingers curled, thumb extended upward.
 *     Quick hold → word boundary (commit current word)
 *     Long hold  → sentence end (commit + announce full sentence)
 *
 * Runs on the same normalized landmarks used for letter classification,
 * adding negligible compute cost.
 */

import Foundation

// MARK: - Gesture Types

enum GestureType: String {
    case none = "none"
    case thumbsUp = "thumbs_up"
}

enum GestureCommand: String {
    case none = "none"
    case wordBoundary = "word_boundary"
    case sentenceEnd = "sentence_end"
}

// MARK: - Single-Frame Gesture Detector

/// Classifies a single frame's normalized landmarks as a gesture or not.
class GestureDetector {
    /// Minimum curl ratio for thumb to count as "extended"
    let thumbCurlMin: Float
    /// Maximum curl ratio for other fingers to count as "curled"
    let fingerCurlMax: Float
    /// How far thumb tip must be above (lower y) index MCP in normalized coords
    let thumbAboveOffset: Float

    /// Finger joint chains (same order as HandFeatureExtractor)
    private let fingerJoints: [[HandLandmark]] = [
        [.thumbCMC, .thumbMCP, .thumbIP, .thumbTip],
        [.indexMCP, .indexPIP, .indexDIP, .indexTip],
        [.middleMCP, .middlePIP, .middleDIP, .middleTip],
        [.ringMCP, .ringPIP, .ringDIP, .ringTip],
        [.pinkyMCP, .pinkyPIP, .pinkyDIP, .pinkyTip],
    ]

    init(
        thumbCurlMin: Float = 0.65,
        fingerCurlMax: Float = 0.50,
        thumbAboveOffset: Float = 0.2
    ) {
        self.thumbCurlMin = thumbCurlMin
        self.fingerCurlMax = fingerCurlMax
        self.thumbAboveOffset = thumbAboveOffset
    }

    /// Detect gesture from normalized landmarks (wrist-centered, scale-normalized).
    func detect(normalizedLandmarks lm: [Point3D]) -> GestureType {
        guard lm.count == 21 else { return .none }

        if isThumbsUp(lm) {
            return .thumbsUp
        }
        return .none
    }

    // MARK: - Thumbs-Up Detection

    private func isThumbsUp(_ lm: [Point3D]) -> Bool {
        // Compute curl ratios for all 5 fingers
        let curls = fingerJoints.map { curlRatio(lm: lm, joints: $0) }

        // 1. Thumb must be extended
        guard curls[0] >= thumbCurlMin else { return false }

        // 2. All other fingers must be curled
        for i in 1...4 {
            guard curls[i] <= fingerCurlMax else { return false }
        }

        // 3. Thumb tip must be above (lower y) the index MCP
        //    In normalized coords (wrist = origin), "up" = lower y value
        let thumbTipY = lm[HandLandmark.thumbTip.rawValue].y
        let indexMcpY = lm[HandLandmark.indexMCP.rawValue].y
        guard thumbTipY < indexMcpY - thumbAboveOffset else { return false }

        return true
    }

    private func curlRatio(lm: [Point3D], joints: [HandLandmark]) -> Float {
        let tipToBase = lm[joints.last!.rawValue].distance(to: lm[joints.first!.rawValue])
        var segmentSum: Float = 0
        for i in 0..<(joints.count - 1) {
            segmentSum += lm[joints[i].rawValue].distance(to: lm[joints[i + 1].rawValue])
        }
        return segmentSum < 1e-6 ? 0.0 : tipToBase / segmentSum
    }
}

// MARK: - Gesture Hold Tracker (Temporal)

/// Tracks how long a gesture is held and emits commands at thresholds.
///
/// - Quick thumbs-up (held for `wordBoundaryFrames`) → `.wordBoundary`
/// - Long thumbs-up (held for `sentenceEndFrames`) → `.sentenceEnd`
///
/// Each command fires exactly once per hold. Resets when gesture is released.
class GestureTracker: ObservableObject {

    let wordBoundaryFrames: Int
    let sentenceEndFrames: Int

    // Published state for UI
    @Published private(set) var currentGesture: GestureType = .none
    @Published private(set) var holdCount: Int = 0
    @Published private(set) var wordBoundaryEmitted: Bool = false
    @Published private(set) var sentenceEndEmitted: Bool = false

    init(wordBoundaryFrames: Int = 10, sentenceEndFrames: Int = 36) {
        self.wordBoundaryFrames = wordBoundaryFrames
        self.sentenceEndFrames = sentenceEndFrames
    }

    /// Process a new frame's gesture detection. Returns the command to emit.
    func update(gesture: GestureType) -> GestureCommand {
        if gesture == .thumbsUp {
            if currentGesture == .thumbsUp {
                holdCount += 1
            } else {
                // New gesture started
                currentGesture = .thumbsUp
                holdCount = 1
                wordBoundaryEmitted = false
                sentenceEndEmitted = false
            }

            // Check sentence end first (longer hold)
            if holdCount >= sentenceEndFrames && !sentenceEndEmitted {
                sentenceEndEmitted = true
                print("[Gesture] Thumbs-up → SENTENCE_END (\(holdCount) frames)")
                return .sentenceEnd
            }

            // Check word boundary (shorter hold)
            if holdCount >= wordBoundaryFrames && !wordBoundaryEmitted {
                wordBoundaryEmitted = true
                print("[Gesture] Thumbs-up → WORD_BOUNDARY (\(holdCount) frames)")
                return .wordBoundary
            }
        } else {
            // Gesture released — reset
            currentGesture = .none
            holdCount = 0
            wordBoundaryEmitted = false
            sentenceEndEmitted = false
        }

        return .none
    }

    func reset() {
        currentGesture = .none
        holdCount = 0
        wordBoundaryEmitted = false
        sentenceEndEmitted = false
    }

    /// Progress toward word boundary (0.0 to 1.0)
    var wordProgress: Float {
        guard wordBoundaryFrames > 0 else { return 0 }
        return min(Float(holdCount) / Float(wordBoundaryFrames), 1.0)
    }

    /// Progress toward sentence end (0.0 to 1.0)
    var sentenceProgress: Float {
        guard sentenceEndFrames > 0 else { return 0 }
        return min(Float(holdCount) / Float(sentenceEndFrames), 1.0)
    }
}
