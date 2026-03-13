/*
 * HandFeatureExtractor.swift
 *
 * Swift port of normalize.py + features.py
 * Transforms raw MediaPipe hand landmarks into the 103-dim feature
 * vector expected by the CoreML fingerspelling model.
 *
 * Pipeline: Raw Landmarks → Normalize → Feature Engineering → 103 floats
 */

import Foundation
import Accelerate  // For vectorized math

// MARK: - MediaPipe Landmark Indices

enum HandLandmark: Int, CaseIterable {
    case wrist = 0
    case thumbCMC = 1, thumbMCP = 2, thumbIP = 3, thumbTip = 4
    case indexMCP = 5, indexPIP = 6, indexDIP = 7, indexTip = 8
    case middleMCP = 9, middlePIP = 10, middleDIP = 11, middleTip = 12
    case ringMCP = 13, ringPIP = 14, ringDIP = 15, ringTip = 16
    case pinkyMCP = 17, pinkyPIP = 18, pinkyDIP = 19, pinkyTip = 20
}

// MARK: - 3D Point

struct Point3D {
    var x: Float
    var y: Float
    var z: Float

    static let zero = Point3D(x: 0, y: 0, z: 0)

    func distance(to other: Point3D) -> Float {
        let dx = x - other.x
        let dy = y - other.y
        let dz = z - other.z
        return sqrt(dx * dx + dy * dy + dz * dz)
    }

    static func - (lhs: Point3D, rhs: Point3D) -> Point3D {
        Point3D(x: lhs.x - rhs.x, y: lhs.y - rhs.y, z: lhs.z - rhs.z)
    }

    static func / (lhs: Point3D, rhs: Float) -> Point3D {
        Point3D(x: lhs.x / rhs, y: lhs.y / rhs, z: lhs.z / rhs)
    }

    var norm: Float {
        sqrt(x * x + y * y + z * z)
    }

    func dot(_ other: Point3D) -> Float {
        x * other.x + y * other.y + z * other.z
    }

    func angleTo(_ other: Point3D) -> Float {
        let cosAngle = dot(other) / (norm * other.norm + 1e-8)
        return acos(min(max(cosAngle, -1.0), 1.0))
    }
}

// MARK: - Feature Extractor

class HandFeatureExtractor {

    /// Finger joint chains: [base, mid1, mid2, tip]
    private let fingerJoints: [[HandLandmark]] = [
        [.thumbCMC, .thumbMCP, .thumbIP, .thumbTip],
        [.indexMCP, .indexPIP, .indexDIP, .indexTip],
        [.middleMCP, .middlePIP, .middleDIP, .middleTip],
        [.ringMCP, .ringPIP, .ringDIP, .ringTip],
        [.pinkyMCP, .pinkyPIP, .pinkyDIP, .pinkyTip],
    ]

    private let fingertips: [HandLandmark] = [
        .thumbTip, .indexTip, .middleTip, .ringTip, .pinkyTip
    ]

    /// Total feature vector dimension
    let featureDim = 103

    // MARK: - Main extraction

    /// Extract the 103-dim feature vector from raw MediaPipe landmarks.
    ///
    /// - Parameters:
    ///   - landmarks: Array of 21 Point3D from MediaPipe
    ///   - isLeftHand: Whether this is a left hand
    /// - Returns: Float array of 103 features
    func extract(landmarks: [Point3D], isLeftHand: Bool) -> [Float] {
        // 1. Normalize
        let normalized = normalize(landmarks: landmarks, isLeftHand: isLeftHand)

        var features: [Float] = []
        features.reserveCapacity(featureDim)

        // 2. Flattened normalized landmarks (63 dims)
        for point in normalized {
            features.append(point.x)
            features.append(point.y)
            features.append(point.z)
        }

        // 3. Finger joint angles (20 dims)
        features.append(contentsOf: fingerAngles(normalized))

        // 4. Fingertip pairwise distances (10 dims)
        features.append(contentsOf: fingertipPairwiseDistances(normalized))

        // 5. Curl ratios (5 dims)
        features.append(contentsOf: curlRatios(normalized))

        // 6. Thumb-to-finger distances (4 dims)
        features.append(contentsOf: thumbToFingerDistances(normalized))

        // 7. Hand presence flag (1 dim)
        features.append(1.0)

        return features
    }

    /// Normalize landmarks only (for gesture detection before classification).
    func normalizeOnly(landmarks: [Point3D], isLeftHand: Bool) -> [Point3D] {
        return normalize(landmarks: landmarks, isLeftHand: isLeftHand)
    }

    /// Extract the 103-dim feature vector from already-normalized landmarks.
    func extractFromNormalized(normalized: [Point3D]) -> [Float] {
        var features: [Float] = []
        features.reserveCapacity(featureDim)

        for point in normalized {
            features.append(point.x)
            features.append(point.y)
            features.append(point.z)
        }
        features.append(contentsOf: fingerAngles(normalized))
        features.append(contentsOf: fingertipPairwiseDistances(normalized))
        features.append(contentsOf: curlRatios(normalized))
        features.append(contentsOf: thumbToFingerDistances(normalized))
        features.append(1.0)

        return features
    }

    // MARK: - Normalization

    private func normalize(landmarks: [Point3D], isLeftHand: Bool) -> [Point3D] {
        guard landmarks.count == 21 else { return landmarks }

        var result = landmarks

        // Step 1: Translation — origin at wrist
        let wrist = result[HandLandmark.wrist.rawValue]
        for i in 0..<result.count {
            result[i] = result[i] - wrist
        }

        // Step 2: Scale — normalize by palm size (wrist to middle MCP)
        let palmSize = max(result[HandLandmark.middleMCP.rawValue].norm, 1e-6)
        for i in 0..<result.count {
            result[i] = result[i] / palmSize
        }

        // Step 3: Handedness — mirror left hand to right
        if isLeftHand {
            for i in 0..<result.count {
                result[i].x = -result[i].x
            }
        }

        return result
    }

    // MARK: - Finger Angles (20 dims)

    private func fingerAngles(_ lm: [Point3D]) -> [Float] {
        var angles: [Float] = []

        for joints in fingerJoints {
            // 2 angles per finger (at each intermediate joint)
            for i in 0..<(joints.count - 2) {
                let v1 = lm[joints[i].rawValue] - lm[joints[i + 1].rawValue]
                let v2 = lm[joints[i + 2].rawValue] - lm[joints[i + 1].rawValue]
                angles.append(v1.angleTo(v2))
            }
            // Pad to 4 per finger
            while angles.count % 4 != 0 {
                angles.append(0.0)
            }
        }

        return angles
    }

    // MARK: - Fingertip Pairwise Distances (10 dims)

    private func fingertipPairwiseDistances(_ lm: [Point3D]) -> [Float] {
        var distances: [Float] = []
        for i in 0..<fingertips.count {
            for j in (i + 1)..<fingertips.count {
                let d = lm[fingertips[i].rawValue].distance(to: lm[fingertips[j].rawValue])
                distances.append(d)
            }
        }
        return distances
    }

    // MARK: - Curl Ratios (5 dims)

    private func curlRatios(_ lm: [Point3D]) -> [Float] {
        var curls: [Float] = []
        for joints in fingerJoints {
            let tipToBase = lm[joints.last!.rawValue].distance(to: lm[joints.first!.rawValue])
            var segmentSum: Float = 0
            for i in 0..<(joints.count - 1) {
                segmentSum += lm[joints[i].rawValue].distance(to: lm[joints[i + 1].rawValue])
            }
            curls.append(segmentSum < 1e-6 ? 0.0 : tipToBase / segmentSum)
        }
        return curls
    }

    // MARK: - Thumb-to-Finger Distances (4 dims)

    private func thumbToFingerDistances(_ lm: [Point3D]) -> [Float] {
        let thumb = lm[HandLandmark.thumbTip.rawValue]
        return [
            thumb.distance(to: lm[HandLandmark.indexTip.rawValue]),
            thumb.distance(to: lm[HandLandmark.middleTip.rawValue]),
            thumb.distance(to: lm[HandLandmark.ringTip.rawValue]),
            thumb.distance(to: lm[HandLandmark.pinkyTip.rawValue]),
        ]
    }
}
