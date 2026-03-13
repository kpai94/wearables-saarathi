/*
 * LLMService.swift
 *
 * Lightweight OpenAI-compatible LLM client for contextual word prediction.
 *
 * Sends the conversation context + partial word to a cloud LLM and returns
 * the predicted completion. Uses streaming for lowest time-to-first-token.
 *
 * Compatible with: OpenAI, Azure OpenAI, Groq, Together AI, local llama.cpp
 * server, or any OpenAI-compatible API.
 */

import Foundation

// MARK: - Configuration

struct LLMConfig {
    /// API key for the LLM service
    var apiKey: String
    /// Base URL for the API (e.g., "https://api.openai.com/v1")
    var baseURL: String
    /// Model name (e.g., "gpt-4o-mini", "llama-3.1-8b-instant")
    var model: String
    /// Max tokens to generate (we only need 1-3 words)
    var maxTokens: Int = 10
    /// Temperature (lower = more deterministic)
    var temperature: Double = 0.1
    /// Request timeout in seconds
    var timeoutSeconds: Double = 3.0

    // MARK: Presets

    /// OpenAI GPT-4o-mini — fast, cheap, good for single-word prediction
    static func openAI(apiKey: String) -> LLMConfig {
        LLMConfig(
            apiKey: apiKey,
            baseURL: "https://api.openai.com/v1",
            model: "gpt-4o-mini",
            maxTokens: 10,
            temperature: 0.1
        )
    }

    /// Groq (Llama 3) — very fast inference, free tier available
    static func groq(apiKey: String) -> LLMConfig {
        LLMConfig(
            apiKey: apiKey,
            baseURL: "https://api.groq.com/openai/v1",
            model: "llama-3.1-8b-instant",
            maxTokens: 10,
            temperature: 0.1,
            timeoutSeconds: 2.0
        )
    }

    /// Local llama.cpp server (no API key needed)
    static func local(port: Int = 8080) -> LLMConfig {
        LLMConfig(
            apiKey: "not-needed",
            baseURL: "http://localhost:\(port)/v1",
            model: "local",
            maxTokens: 10,
            temperature: 0.1,
            timeoutSeconds: 1.0
        )
    }
}

// MARK: - LLM Service

actor LLMService {
    private let config: LLMConfig
    private let session: URLSession
    private var inflightTask: Task<String?, Never>?

    /// Tracks the last prefix we sent to avoid duplicate requests
    private var lastRequestedPrefix: String = ""

    init(config: LLMConfig) {
        self.config = config
        let sessionConfig = URLSessionConfiguration.default
        sessionConfig.timeoutIntervalForRequest = config.timeoutSeconds
        sessionConfig.timeoutIntervalForResource = config.timeoutSeconds + 2
        self.session = URLSession(configuration: sessionConfig)
        print("[LLM] Initialized: \(config.model) @ \(config.baseURL)")
    }

    // MARK: - Prediction

    /// Predict the most likely word being spelled, given context.
    ///
    /// - Parameters:
    ///   - prefix: The partial word so far (e.g., "HEL")
    ///   - context: Previously completed words in this conversation
    /// - Returns: The predicted complete word (e.g., "HELLO"), or nil
    func predictWord(prefix: String, context: [String]) async -> String? {
        // Don't re-request the same prefix
        guard prefix != lastRequestedPrefix else { return nil }
        lastRequestedPrefix = prefix

        // Cancel any in-flight request (we only care about the latest)
        inflightTask?.cancel()

        let task = Task<String?, Never> { [weak self] in
            guard let self else { return nil }
            return await self.callLLM(prefix: prefix, context: context)
        }
        inflightTask = task
        return await task.value
    }

    // MARK: - API Call

    private func callLLM(prefix: String, context: [String]) async -> String? {
        let systemPrompt = """
        You are a real-time sign language interpreter assistant helping a deaf person. \
        Someone is fingerspelling words to them using ASL. Given the conversation so \
        far and the letters spelled so far for the current word, predict the single \
        most likely intended English word. Reply with ONLY the predicted word in \
        uppercase, nothing else. If uncertain, reply with just the letters given.
        """

        let contextStr = context.isEmpty ? "(conversation just started)" : context.joined(separator: " ")
        let userPrompt = "Conversation so far: \"\(contextStr)\"\nLetters spelled so far: \"\(prefix)\"\nPredicted word:"

        // Build request body
        let body: [String: Any] = [
            "model": config.model,
            "messages": [
                ["role": "system", "content": systemPrompt],
                ["role": "user", "content": userPrompt],
            ],
            "max_tokens": config.maxTokens,
            "temperature": config.temperature,
            "stream": false, // Non-streaming for simplicity; response is tiny
        ]

        guard let url = URL(string: "\(config.baseURL)/chat/completions") else {
            print("[LLM] Invalid URL: \(config.baseURL)")
            return nil
        }

        var request = URLRequest(url: url)
        request.httpMethod = "POST"
        request.setValue("application/json", forHTTPHeaderField: "Content-Type")
        request.setValue("Bearer \(config.apiKey)", forHTTPHeaderField: "Authorization")
        request.timeoutInterval = config.timeoutSeconds

        do {
            request.httpBody = try JSONSerialization.data(withJSONObject: body)
        } catch {
            print("[LLM] JSON serialization error: \(error)")
            return nil
        }

        do {
            let (data, response) = try await session.data(for: request)

            guard let httpResponse = response as? HTTPURLResponse else { return nil }

            if httpResponse.statusCode != 200 {
                if let errorStr = String(data: data, encoding: .utf8) {
                    print("[LLM] API error (\(httpResponse.statusCode)): \(errorStr.prefix(200))")
                }
                return nil
            }

            // Parse response
            guard let json = try JSONSerialization.jsonObject(with: data) as? [String: Any],
                  let choices = json["choices"] as? [[String: Any]],
                  let firstChoice = choices.first,
                  let message = firstChoice["message"] as? [String: Any],
                  let content = message["content"] as? String else {
                print("[LLM] Could not parse response")
                return nil
            }

            // Clean up the response: extract just the word
            let predicted = content
                .trimmingCharacters(in: .whitespacesAndNewlines)
                .uppercased()
                .components(separatedBy: .whitespaces)
                .first ?? content.uppercased()

            // Validate: the prediction should start with our prefix
            let cleanPrediction = predicted.filter { $0.isLetter }
            if cleanPrediction.hasPrefix(prefix.uppercased()) {
                print("[LLM] '\(prefix)' → '\(cleanPrediction)' (context: \(context.suffix(3)))")
                return cleanPrediction
            } else {
                print("[LLM] Prediction '\(cleanPrediction)' doesn't match prefix '\(prefix)', ignoring")
                return nil
            }

        } catch is CancellationError {
            // Request was cancelled (newer prefix arrived) — this is expected
            return nil
        } catch {
            print("[LLM] Request error: \(error.localizedDescription)")
            return nil
        }
    }
}
