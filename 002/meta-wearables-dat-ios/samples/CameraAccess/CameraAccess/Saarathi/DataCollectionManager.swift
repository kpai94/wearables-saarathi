/*
 * DataCollectionManager.swift
 *
 * Captures hand landmark data from Meta glasses camera frames for training.
 * Saves data in the exact JSON format expected by train_mlp.py:
 *
 *   { "letter": "A",
 *     "frames": [
 *       { "landmarks": [[x,y,z], ...],   // 21 × 3 (z=0)
 *         "handedness": "Right"
 *       }, ...
 *     ],
 *     "num_frames": 30,
 *     "timestamp": "20260207_120000_000000",
 *     "source": "glasses"
 *   }
 *
 * Uses the same Apple Vision hand pose + Y-axis flip as SaarathiPipeline
 * so the training data matches the inference coordinate system exactly.
 */

import Foundation
import UIKit
import Vision

// MARK: - Data Collection Manager

@MainActor
class DataCollectionManager: ObservableObject {

    // MARK: Published State

    /// All 26 letters in order
    let allLetters: [String] = (0..<26).map { String(UnicodeScalar(65 + $0)!) }

    /// Current letter index being collected
    @Published var currentLetterIndex: Int = 0

    /// How many samples have been completed for the current letter
    @Published var samplesCompleted: Int = 0

    /// Target samples per letter
    @Published var samplesPerLetter: Int = 15

    /// Whether we're actively recording a sample
    @Published var isRecording: Bool = false

    /// Frames captured so far in the current recording
    @Published var framesInCurrentSample: Int = 0

    /// Total samples collected across all letters
    @Published var totalSamplesCollected: Int = 0

    /// Status message for the user
    @Published var statusMessage: String = "Tap Record when ready"

    /// Whether collection is complete
    @Published var isComplete: Bool = false

    /// Letters that have been fully collected (for progress display)
    @Published var completedLetters: Set<String> = []

    // MARK: Configuration

    /// Frames to capture per sample (~1 second at 24fps)
    let framesPerSample: Int = 24

    /// Minimum joint confidence for a valid frame
    let minJointConfidence: Float = 0.1

    /// Maximum low-confidence joints allowed
    let maxLowConfJoints: Int = 4

    // MARK: Internal State

    private var currentSampleFrames: [[String: Any]] = []
    private var collectedCountPerLetter: [String: Int] = [:]

    /// Apple Vision joint names in MediaPipe order (same as SaarathiPipeline)
    private let jointKeys: [VNHumanHandPoseObservation.JointName] = [
        .wrist, .thumbCMC, .thumbMP, .thumbIP, .thumbTip,
        .indexMCP, .indexPIP, .indexDIP, .indexTip,
        .middleMCP, .middlePIP, .middleDIP, .middleTip,
        .ringMCP, .ringPIP, .ringDIP, .ringTip,
        .littleMCP, .littlePIP, .littleDIP, .littleTip,
    ]

    // MARK: Computed Properties

    var currentLetter: String {
        guard currentLetterIndex < allLetters.count else { return "?" }
        return allLetters[currentLetterIndex]
    }

    var overallProgress: Float {
        let total = Float(allLetters.count * samplesPerLetter)
        return total > 0 ? Float(totalSamplesCollected) / total : 0
    }

    // MARK: - Public API

    /// Start recording a new sample for the current letter.
    func startRecording() {
        guard !isRecording else { return }
        currentSampleFrames = []
        framesInCurrentSample = 0
        isRecording = true
        statusMessage = "Recording... hold the sign for \(currentLetter)"
        print("[DataCollect] Recording started for letter \(currentLetter)")
    }

    /// Stop recording early (cancel).
    func cancelRecording() {
        isRecording = false
        currentSampleFrames = []
        framesInCurrentSample = 0
        statusMessage = "Cancelled. Tap Record to try again."
        print("[DataCollect] Recording cancelled")
    }

    /// Process a frame from the glasses camera while recording.
    /// Call this from the video frame handler.
    func processFrame(_ image: UIImage) {
        guard isRecording else { return }
        guard framesInCurrentSample < framesPerSample else { return }

        Task.detached { [weak self] in
            guard let self else { return }
            guard let cgImage = image.cgImage else { return }

            // Run Apple Vision hand pose detection
            let request = VNDetectHumanHandPoseRequest()
            request.maximumHandCount = 1
            let handler = VNImageRequestHandler(cgImage: cgImage, options: [:])

            do {
                try handler.perform([request])
            } catch {
                return
            }

            guard let observation = request.results?.first else { return }

            // Extract landmarks (same logic as SaarathiPipeline)
            guard let frameData = await self.extractFrameData(from: observation) else { return }

            await MainActor.run {
                self.currentSampleFrames.append(frameData)
                self.framesInCurrentSample = self.currentSampleFrames.count

                // Check if we've collected enough frames
                if self.currentSampleFrames.count >= self.framesPerSample {
                    self.finishSample()
                }
            }
        }
    }

    /// Skip the current letter.
    func skipLetter() {
        guard !isRecording else { return }
        moveToNextLetter()
    }

    /// Jump to a specific letter.
    func jumpToLetter(_ letter: String) {
        guard !isRecording else { return }
        if let idx = allLetters.firstIndex(of: letter.uppercased()) {
            currentLetterIndex = idx
            samplesCompleted = collectedCountPerLetter[currentLetter] ?? 0
            statusMessage = "Tap Record for \(currentLetter)"
        }
    }

    /// Get all saved file URLs for sharing/export.
    func getSavedFileURLs() -> [URL] {
        guard let docsDir = getDocumentsDirectory() else { return [] }
        let collectDir = docsDir.appendingPathComponent("glasses_training_data")

        guard let enumerator = FileManager.default.enumerator(
            at: collectDir,
            includingPropertiesForKeys: nil
        ) else { return [] }

        var urls: [URL] = []
        while let url = enumerator.nextObject() as? URL {
            if url.pathExtension == "json" {
                urls.append(url)
            }
        }
        return urls.sorted { $0.lastPathComponent < $1.lastPathComponent }
    }

    /// Delete all collected data.
    func deleteAllData() {
        guard let docsDir = getDocumentsDirectory() else { return }
        let collectDir = docsDir.appendingPathComponent("glasses_training_data")
        try? FileManager.default.removeItem(at: collectDir)
        collectedCountPerLetter = [:]
        completedLetters = []
        totalSamplesCollected = 0
        samplesCompleted = 0
        statusMessage = "All data cleared"
        print("[DataCollect] All data deleted")
    }

    // MARK: - Private Helpers

    /// Extract landmark data from a Vision observation in the training JSON format.
    private func extractFrameData(from observation: VNHumanHandPoseObservation) -> [String: Any]? {
        var landmarks: [[Float]] = []
        var lowConfCount = 0

        for jointName in jointKeys {
            guard let point = try? observation.recognizedPoint(jointName) else {
                return nil
            }
            if point.confidence < minJointConfidence {
                lowConfCount += 1
                if lowConfCount > maxLowConfJoints { return nil }
            }
            // CRITICAL: Apply the same Y-axis flip as SaarathiPipeline.
            // Apple Vision: y=0 at bottom. MediaPipe training data: y=0 at top.
            landmarks.append([
                Float(point.location.x),
                Float(1.0 - point.location.y),
                0.0  // z=0 for Apple Vision (2D only)
            ])
        }

        let handedness = observation.chirality == .left ? "Left" : "Right"

        return [
            "landmarks": landmarks,
            "handedness": handedness,
        ]
    }

    /// Finish the current sample — save to disk.
    private func finishSample() {
        isRecording = false
        let letter = currentLetter
        let frames = currentSampleFrames

        guard !frames.isEmpty else {
            statusMessage = "No valid frames captured. Try again."
            return
        }

        // Save to documents directory
        saveSample(letter: letter, frames: frames)

        samplesCompleted += 1
        totalSamplesCollected += 1
        collectedCountPerLetter[letter] = samplesCompleted

        let remaining = samplesPerLetter - samplesCompleted
        if remaining > 0 {
            statusMessage = "\(letter) sample saved! \(remaining) more to go."
        } else {
            completedLetters.insert(letter)
            statusMessage = "\(letter) complete! Moving to next letter..."

            // Auto-advance after a short delay
            Task {
                try? await Task.sleep(nanoseconds: 500_000_000) // 0.5s
                moveToNextLetter()
            }
        }

        print("[DataCollect] Saved \(letter) sample #\(samplesCompleted) (\(frames.count) frames)")
        currentSampleFrames = []
        framesInCurrentSample = 0
    }

    private func saveSample(letter: String, frames: [[String: Any]]) {
        guard let docsDir = getDocumentsDirectory() else { return }

        let letterDir = docsDir
            .appendingPathComponent("glasses_training_data")
            .appendingPathComponent(letter)

        try? FileManager.default.createDirectory(at: letterDir, withIntermediateDirectories: true)

        let timestamp = Self.timestamp()
        let filename = "\(timestamp).json"
        let fileURL = letterDir.appendingPathComponent(filename)

        let sampleData: [String: Any] = [
            "letter": letter,
            "frames": frames,
            "num_frames": frames.count,
            "timestamp": timestamp,
            "source": "glasses",
        ]

        if let jsonData = try? JSONSerialization.data(withJSONObject: sampleData, options: []) {
            try? jsonData.write(to: fileURL)
        }
    }

    private func moveToNextLetter() {
        currentLetterIndex += 1
        if currentLetterIndex >= allLetters.count {
            isComplete = true
            statusMessage = "Collection complete! \(totalSamplesCollected) total samples."
        } else {
            samplesCompleted = collectedCountPerLetter[currentLetter] ?? 0
            statusMessage = "Tap Record for \(currentLetter)"
        }
    }

    private func getDocumentsDirectory() -> URL? {
        FileManager.default.urls(for: .documentDirectory, in: .userDomainMask).first
    }

    private static func timestamp() -> String {
        let formatter = DateFormatter()
        formatter.dateFormat = "yyyyMMdd_HHmmss_SSSSSS"
        return formatter.string(from: Date())
    }
}
