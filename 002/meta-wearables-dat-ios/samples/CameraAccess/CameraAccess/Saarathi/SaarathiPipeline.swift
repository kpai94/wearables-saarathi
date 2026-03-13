/*
 * SaarathiPipeline.swift
 *
 * The full on-device fingerspelling recognition pipeline.
 *
 * Glasses Camera Frame (UIImage)
 *   → Apple Vision Hand Pose (21 landmarks, x/y)
 *   → Normalize + Feature Extraction (103-dim vector)
 *   → CoreML MLP Inference (26 class probabilities)
 *   → Letter Stabilization (state machine)
 *   → Word Buffer (visual) + SentenceInterpreter (Azure OpenAI → TTS)
 *
 * Uses Apple Vision (built-in, no extra dependencies).
 * Model is trained with --flatten-z to match Vision's 2D output.
 *
 * TTS is handled entirely by SentenceInterpreter, which streams
 * letters to Azure OpenAI for natural sentence interpretation.
 */

import AVFoundation
import CoreML
import SwiftUI
import Vision

// MARK: - Pipeline Configuration

struct SaarathiConfig {
    var confidenceThreshold: Float = 0.55
    var holdFrames: Int = 8
    var transitionThreshold: Int = 4
    var wordPauseFrames: Int = 20
    /// Process every Nth frame (1 = every frame, 2 = every other, etc.)
    var frameSkip: Int = 1
    /// Enable verbose debug logging
    var debugLogging: Bool = true
    /// Word prediction configuration (for visual overlay predictions)
    var predictorConfig: PredictorConfig = PredictorConfig()
    /// Azure OpenAI configuration for sentence interpretation (nil = disabled)
    var azureConfig: AzureOpenAIConfig? = nil

    /// Higher-quality config for direct webcam / face-to-face input
    static let webcam = SaarathiConfig(
        confidenceThreshold: 0.80,
        holdFrames: 12,
        transitionThreshold: 5,
        wordPauseFrames: 45,
        frameSkip: 2,
        debugLogging: false,
        predictorConfig: PredictorConfig()
    )

    /// Optimized config for Meta Ray-Ban glasses (lower quality, noisier frames)
    static let glasses = SaarathiConfig(
        confidenceThreshold: 0.70,
        holdFrames: 10,
        transitionThreshold: 4,
        wordPauseFrames: 20,
        frameSkip: 1,
        debugLogging: true,
        predictorConfig: PredictorConfig()
    )

    /// Glasses + Azure OpenAI for real-time sentence interpretation via LLM.
    /// All TTS is handled by the SentenceInterpreter — no per-letter or per-word speech.
    static func glassesWithAzure(azureConfig: AzureOpenAIConfig) -> SaarathiConfig {
        var config = SaarathiConfig.glasses
        config.azureConfig = azureConfig
        return config
    }
}

// MARK: - Pipeline

@MainActor
class SaarathiPipeline: ObservableObject {
    // Published state for UI
    @Published var predictedLetter: String?
    @Published var confidence: Float = 0
    @Published var currentWord: String = ""
    @Published var fullText: String = ""
    @Published var handDetected: Bool = false
    @Published var isReady: Bool = false
    @Published var lastEmittedLetter: String?

    // Gesture state for UI
    @Published var gestureDetected: GestureType = .none
    @Published var lastGestureCommand: GestureCommand = .none
    @Published var lastAnnouncedSentence: String = ""
    @Published var gestureDisplayCountdown: Int = 0

    // Components
    private let featureExtractor = HandFeatureExtractor()
    private var mlModel: MLModel?
    private let stabilizer: LetterStabilizer
    private let wordBuffer = WordBuffer()

    /// Gesture detection
    let gestureDetector = GestureDetector()
    let gestureTracker = GestureTracker(wordBoundaryFrames: Int.max, sentenceEndFrames: 19)

    /// Word predictor — local dictionary + optional cloud LLM (for visual overlay)
    let wordPredictor: WordPredictor

    /// Sentence interpreter — streams letters to Azure OpenAI, handles all TTS.
    /// nil when Azure is not configured (falls back to no TTS).
    let sentenceInterpreter: SentenceInterpreter?

    // Config
    private let config: SaarathiConfig
    private let classLabels: [String] = (0..<26).map { String(UnicodeScalar(65 + $0)!) }
    private var frameCount: Int = 0

    // Apple Vision joint names mapped to MediaPipe landmark order (0-20)
    private let jointKeys: [VNHumanHandPoseObservation.JointName] = [
        .wrist,           // 0
        .thumbCMC,        // 1
        .thumbMP,         // 2
        .thumbIP,         // 3
        .thumbTip,        // 4
        .indexMCP,        // 5
        .indexPIP,        // 6
        .indexDIP,        // 7
        .indexTip,        // 8
        .middleMCP,       // 9
        .middlePIP,       // 10
        .middleDIP,       // 11
        .middleTip,       // 12
        .ringMCP,         // 13
        .ringPIP,         // 14
        .ringDIP,         // 15
        .ringTip,         // 16
        .littleMCP,       // 17
        .littlePIP,       // 18
        .littleDIP,       // 19
        .littleTip,       // 20
    ]

    init(config: SaarathiConfig = SaarathiConfig()) {
        self.config = config
        self.stabilizer = LetterStabilizer(
            confidenceThreshold: config.confidenceThreshold,
            holdFrames: config.holdFrames,
            transitionThreshold: config.transitionThreshold,
            wordPauseFrames: config.wordPauseFrames
        )
        self.wordPredictor = WordPredictor(config: config.predictorConfig)

        // Initialize sentence interpreter if Azure is configured
        if let azureConfig = config.azureConfig {
            let interpreter = SentenceInterpreter(azureConfig: azureConfig)
            // When gesture detection is active, suppress eager TTS and auto-sentence-end.
            // Speech will only fire on explicit thumbs-up word/sentence gestures.
            interpreter.gestureControlled = true
            self.sentenceInterpreter = interpreter
            print("[Saarathi] Azure sentence interpreter enabled (gesture-controlled TTS)")
        } else {
            self.sentenceInterpreter = nil
            print("[Saarathi] No Azure config — sentence interpreter disabled")
        }

        loadModel()
    }

    // MARK: - Setup

    private func loadModel() {
        if let modelURL = Bundle.main.url(forResource: "FingerspellingMLP", withExtension: "mlmodelc") {
            do {
                mlModel = try MLModel(contentsOf: modelURL)
                isReady = true
                print("[Saarathi] Pipeline ready — Vision + CoreML loaded")
            } catch {
                print("[Saarathi] CoreML load error: \(error)")
            }
        } else if let packageURL = Bundle.main.url(forResource: "FingerspellingMLP", withExtension: "mlpackage") {
            do {
                let compiledURL = try MLModel.compileModel(at: packageURL)
                mlModel = try MLModel(contentsOf: compiledURL)
                isReady = true
                print("[Saarathi] Pipeline ready — Vision + CoreML loaded (compiled)")
            } catch {
                print("[Saarathi] CoreML compile error: \(error)")
            }
        } else {
            print("[Saarathi] ERROR: FingerspellingMLP model not found in bundle")
            print("[Saarathi] Run: python scripts/export_coreml.py")
        }
    }

    // MARK: - Frame Processing

    func processFrame(_ image: UIImage) {
        guard isReady else { return }

        frameCount += 1
        guard frameCount % config.frameSkip == 0 else { return }

        Task.detached { [weak self] in
            guard let self else { return }
            await self.runPipeline(image)
        }
    }

    private func runPipeline(_ image: UIImage) async {
        guard let cgImage = image.cgImage else { return }

        // 1. Apple Vision hand pose detection
        let request = VNDetectHumanHandPoseRequest()
        request.maximumHandCount = 1
        let handler = VNImageRequestHandler(cgImage: cgImage, options: [:])

        do {
            try handler.perform([request])
        } catch {
            await MainActor.run { self.updateNoHand() }
            return
        }

        guard let observation = request.results?.first else {
            if config.debugLogging && frameCount % 30 == 0 {
                print("[Saarathi] No hand detected in frame \(frameCount)")
            }
            await MainActor.run { self.updateNoHand() }
            return
        }

        // 2. Extract 21 landmarks
        guard let landmarks = extractLandmarks(from: observation) else {
            if config.debugLogging && frameCount % 30 == 0 {
                print("[Saarathi] Landmarks too low confidence in frame \(frameCount)")
            }
            await MainActor.run { self.updateNoHand() }
            return
        }

        let isLeftHand = observation.chirality == .left

        // 3. Normalize landmarks (shared between gesture + letter detection)
        let normalized = featureExtractor.normalizeOnly(landmarks: landmarks, isLeftHand: isLeftHand)

        // 3a. Check for gestures BEFORE running the letter classifier
        let gesture = gestureDetector.detect(normalizedLandmarks: normalized)

        await MainActor.run {
            self.gestureDetected = gesture
        }

        if gesture == .thumbsUp {
            // Gesture detected — handle it, skip letter classification
            await MainActor.run {
                let command = self.gestureTracker.update(gesture: gesture)
                self.handleGestureCommand(command)
            }
            return
        } else {
            // No gesture — reset tracker
            await MainActor.run {
                _ = self.gestureTracker.update(gesture: .none)
            }
        }

        // 3b. Feature extraction + CoreML inference (only when no gesture)
        let features = featureExtractor.extractFromNormalized(normalized: normalized)

        // 4. CoreML inference
        guard let (letter, conf) = predict(features: features) else { return }

        if config.debugLogging && frameCount % 15 == 0 {
            print("[Saarathi] Frame \(frameCount): \(letter) @ \(String(format: "%.1f%%", conf * 100)) | chirality: \(isLeftHand ? "L" : "R")")
        }

        // 5. Stabilize + update UI
        // Treat very low-confidence predictions as "no hand" — prevents phantom
        // detections from the glasses camera from resetting the word-pause counter.
        let effectiveHandDetected = conf >= 0.25

        let stabResult = stabilizer.update(
            predictedLetter: letter, confidence: conf, handDetected: effectiveHandDetected
        )

        await MainActor.run {
            self.handleResult(stabResult, predictedLetter: letter, confidence: conf, handDetected: effectiveHandDetected)
        }
    }

    // MARK: - Landmark Extraction

    private func extractLandmarks(from observation: VNHumanHandPoseObservation) -> [Point3D]? {
        var points: [Point3D] = []
        points.reserveCapacity(21)

        var lowConfCount = 0
        for jointName in jointKeys {
            guard let point = try? observation.recognizedPoint(jointName) else {
                return nil
            }
            if point.confidence < 0.1 {
                lowConfCount += 1
                // Allow up to 4 low-confidence joints (glasses frames are noisier)
                if lowConfCount > 4 { return nil }
            }
            // CRITICAL: Apple Vision has y=0 at bottom, y=1 at top.
            // MediaPipe (training data) has y=0 at top, y=1 at bottom.
            // Flip y to match the coordinate system the model was trained on.
            points.append(Point3D(x: Float(point.location.x),
                                  y: Float(1.0 - point.location.y),
                                  z: 0))
        }

        return points
    }

    // MARK: - CoreML Inference

    private func predict(features: [Float]) -> (String, Float)? {
        guard let model = mlModel else { return nil }

        do {
            let inputArray = try MLMultiArray(shape: [1, 103], dataType: .float32)
            for (i, value) in features.enumerated() {
                inputArray[i] = NSNumber(value: value)
            }

            let inputProvider = try MLDictionaryFeatureProvider(
                dictionary: ["features": MLFeatureValue(multiArray: inputArray)]
            )

            let prediction = try model.prediction(from: inputProvider)

            guard let logitsValue = prediction.featureValue(for: "logits"),
                  let logitsArray = logitsValue.multiArrayValue else { return nil }

            var maxLogit: Float = -Float.infinity
            var maxIdx = 0
            for i in 0..<26 {
                let logit = logitsArray[i].floatValue
                if logit > maxLogit {
                    maxLogit = logit
                    maxIdx = i
                }
            }

            var expSum: Float = 0
            for i in 0..<26 {
                expSum += exp(logitsArray[i].floatValue - maxLogit)
            }
            let confidence = 1.0 / expSum

            return (classLabels[maxIdx], confidence)
        } catch {
            print("[Saarathi] Inference error: \(error)")
            return nil
        }
    }

    // MARK: - State Updates

    private func updateNoHand() {
        _ = stabilizer.update(predictedLetter: nil, confidence: 0, handDetected: false)
        handDetected = false
        predictedLetter = nil
        confidence = 0
        gestureDetected = .none
        _ = gestureTracker.update(gesture: .none)

        // Notify sentence interpreter of frame (for idle/sentence-end tracking)
        sentenceInterpreter?.onFrame(handDetected: false)

        // When gesture detection is active, IGNORE auto-spaces from the
        // stabilizer's word_pause timeout. Word boundaries are controlled
        // exclusively by the thumbs-up gesture.
        // (Gesture detection is always active in this build.)
        // To fall back to auto-space, remove or comment out the condition below.

        // Auto-space suppressed — word/sentence boundaries via gesture only.
        // if result.emitSpace { ... }

        // Decay gesture display countdown
        if gestureDisplayCountdown > 0 {
            gestureDisplayCountdown -= 1
        }

        currentWord = wordBuffer.currentWord
        fullText = wordBuffer.fullText
    }

    private func handleResult(
        _ result: StabilizerResult,
        predictedLetter: String?,
        confidence: Float,
        handDetected: Bool
    ) {
        self.predictedLetter = predictedLetter
        self.confidence = confidence
        self.handDetected = handDetected

        // Notify sentence interpreter of frame (for idle/sentence-end tracking)
        sentenceInterpreter?.onFrame(handDetected: handDetected)

        if let letter = result.emittedLetter {
            wordBuffer.addLetter(letter)
            lastEmittedLetter = letter
            let partial = wordBuffer.currentWord
            print("[Saarathi] Letter: \(letter) → \(partial)")

            // Feed the partial word to the visual predictor (overlay chips)
            wordPredictor.onLetterAdded(
                prefix: partial,
                context: wordBuffer.completedWords
            )

            // Stream the letter to the sentence interpreter (Azure OpenAI → TTS)
            sentenceInterpreter?.onLetter(letter)
        }

        // Auto-space suppressed — word/sentence boundaries via gesture only.
        // The stabilizer's word_pause_frames timeout is ignored; the user
        // controls boundaries with thumbs-up.

        // Decay gesture display countdown
        if gestureDisplayCountdown > 0 {
            gestureDisplayCountdown -= 1
        }

        currentWord = wordBuffer.currentWord
        fullText = wordBuffer.fullText
    }

    // MARK: - Gesture Handling

    private func handleGestureCommand(_ command: GestureCommand) {
        guard command != .none else { return }

        lastGestureCommand = command

        switch command {
        case .wordBoundary:
            // Commit current word immediately
            let completedWord = wordBuffer.currentWord
            wordBuffer.addSpace()
            stabilizer.reset()
            if !completedWord.isEmpty {
                wordPredictor.onWordCompleted(word: completedWord)
                sentenceInterpreter?.onWordBoundary()
                print("[Saarathi] GESTURE word boundary: \(completedWord)")
            }
            gestureDisplayCountdown = 30  // ~1s

        case .sentenceEnd:
            // Commit everything and announce the full sentence
            let completedWord = wordBuffer.currentWord
            if !completedWord.isEmpty {
                wordBuffer.addSpace()
            }
            let sentence = wordBuffer.fullText
            stabilizer.reset()
            if !sentence.isEmpty {
                lastAnnouncedSentence = sentence
                // Trigger sentence interpreter to finalize + speak
                sentenceInterpreter?.onSentenceEnd()
                print("[Saarathi] GESTURE sentence end: \(sentence)")
            }
            wordBuffer.clearAll()
            wordPredictor.onClearAll()
            gestureDisplayCountdown = 60  // ~2s

        case .none:
            break
        }

        currentWord = wordBuffer.currentWord
        fullText = wordBuffer.fullText
    }

    // MARK: - Controls

    func clearCurrentWord() {
        wordBuffer.clear()
        wordPredictor.onClear()
        sentenceInterpreter?.clear()
        currentWord = wordBuffer.currentWord
        fullText = wordBuffer.fullText
    }

    func clearAll() {
        wordBuffer.clearAll()
        stabilizer.reset()
        wordPredictor.onClearAll()
        sentenceInterpreter?.clearAll()
        currentWord = ""
        fullText = ""
        lastEmittedLetter = nil
    }
}
