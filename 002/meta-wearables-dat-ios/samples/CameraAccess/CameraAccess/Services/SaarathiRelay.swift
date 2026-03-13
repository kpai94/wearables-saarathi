/*
 * SaarathiRelay.swift
 *
 * Forwards video frames from the Meta glasses camera to the
 * Saarathi relay server running on a laptop for fingerspelling recognition.
 *
 * Usage:
 *   let relay = SaarathiRelay(serverURL: "http://192.168.1.100:8080")
 *   relay.sendFrame(image)  // Call from the video frame listener
 */

import Foundation
import UIKit

class SaarathiRelay: ObservableObject {
    @Published var isConnected: Bool = false
    @Published var lastResult: SaarathiResult?
    @Published var fullText: String = ""

    private let serverURL: URL
    private let session: URLSession
    private var frameCount: Int = 0

    // Throttle: send every N-th frame (glasses stream at 24fps,
    // pipeline needs ~15fps max)
    private let sendEveryNthFrame: Int = 2

    struct SaarathiResult: Codable {
        let predicted: String?
        let confidence: Double
        let emitted: String?
        let space: Bool
        let current_word: String
        let full_text: String
        let hand_detected: Bool
    }

    init(serverURL: String) {
        self.serverURL = URL(string: serverURL)!

        let config = URLSessionConfiguration.default
        config.timeoutIntervalForRequest = 2.0  // 2s timeout per frame
        config.httpMaximumConnectionsPerHost = 2
        self.session = URLSession(configuration: config)
    }

    /// Send a video frame to the relay server for processing.
    /// Call this from the videoFramePublisher listener.
    func sendFrame(_ image: UIImage) {
        frameCount += 1
        guard frameCount % sendEveryNthFrame == 0 else { return }

        // Compress to JPEG (quality 0.6 = good balance of speed vs quality)
        guard let jpegData = image.jpegData(compressionQuality: 0.6) else { return }

        let frameURL = serverURL.appendingPathComponent("frame")
        var request = URLRequest(url: frameURL)
        request.httpMethod = "POST"
        request.httpBody = jpegData
        request.setValue("image/jpeg", forHTTPHeaderField: "Content-Type")
        request.setValue("\(jpegData.count)", forHTTPHeaderField: "Content-Length")

        session.dataTask(with: request) { [weak self] data, response, error in
            guard let self = self else { return }

            DispatchQueue.main.async {
                if let error = error {
                    self.isConnected = false
                    return
                }

                guard let httpResponse = response as? HTTPURLResponse,
                      httpResponse.statusCode == 200,
                      let data = data else {
                    self.isConnected = false
                    return
                }

                self.isConnected = true

                // Parse the pipeline result
                if let result = try? JSONDecoder().decode(SaarathiResult.self, from: data) {
                    self.lastResult = result
                    self.fullText = result.full_text

                    // Log emitted letters
                    if let emitted = result.emitted {
                        print("[Saarathi] Letter: \(emitted) → \(result.current_word)")
                    }
                    if result.space && !result.full_text.isEmpty {
                        print("[Saarathi] Word complete: \(result.full_text)")
                    }
                }
            }
        }.resume()
    }

    /// Clear the text buffer on the server.
    func clearText() {
        let clearURL = serverURL.appendingPathComponent("clear")
        var request = URLRequest(url: clearURL)
        request.httpMethod = "POST"
        session.dataTask(with: request).resume()
        fullText = ""
    }

    /// Check if the server is reachable.
    func checkConnection() {
        let healthURL = serverURL.appendingPathComponent("health")
        session.dataTask(with: URLRequest(url: healthURL)) { [weak self] _, response, _ in
            DispatchQueue.main.async {
                if let http = response as? HTTPURLResponse, http.statusCode == 200 {
                    self?.isConnected = true
                } else {
                    self?.isConnected = false
                }
            }
        }.resume()
    }
}
