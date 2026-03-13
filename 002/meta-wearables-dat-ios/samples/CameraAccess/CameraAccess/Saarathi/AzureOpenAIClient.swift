/*
 * AzureOpenAIClient.swift
 *
 * Actor-based Azure OpenAI client for real-time sentence interpretation.
 *
 * Azure OpenAI uses a different auth pattern from standard OpenAI:
 *   - Endpoint: https://{resource}.openai.azure.com/openai/deployments/{deployment}/chat/completions?api-version=...
 *   - Auth: api-key header (not Bearer token)
 *   - Body: same as OpenAI except no "model" field (deployment implies model)
 *
 * Designed for rapid, short requests (letter stream → sentence interpretation).
 * Automatically cancels in-flight requests when a newer one arrives.
 */

import Foundation

// MARK: - Configuration

struct AzureOpenAIConfig {
    /// Full endpoint URL from Azure portal
    /// e.g., "https://my-resource.openai.azure.com/openai/deployments/gpt-4o-mini/chat/completions?api-version=2024-10-21"
    let endpointURL: String
    /// API key from Azure portal
    let apiKey: String
    /// Request timeout in seconds (fail fast — lower is better for real-time)
    var timeoutSeconds: Double = 2.0
    /// Max tokens to generate (short sentences only — lower = faster response)
    var maxTokens: Int = 15
    /// Temperature (lower = more deterministic). Set to nil for o-series models.
    var temperature: Double? = 0.1

    /// Parsed URL
    var endpoint: URL? { URL(string: endpointURL) }
}

// MARK: - Azure OpenAI Client

actor AzureOpenAIClient {
    private let config: AzureOpenAIConfig
    private let session: URLSession
    private var inflightTask: Task<String?, Never>?

    /// The last letter stream we sent, to avoid duplicate requests
    private var lastSentStream: String = ""

    init(config: AzureOpenAIConfig) {
        self.config = config
        let sessionConfig = URLSessionConfiguration.default
        sessionConfig.timeoutIntervalForRequest = config.timeoutSeconds
        sessionConfig.timeoutIntervalForResource = config.timeoutSeconds + 3
        self.session = URLSession(configuration: sessionConfig)
        print("[Azure] Endpoint: \(config.endpointURL)")
    }

    // MARK: - Interpret Letter Stream

    /// Send a letter stream to Azure OpenAI for sentence interpretation.
    ///
    /// - Parameters:
    ///   - letterStream: The raw letter stream (e.g., "H E L L O  H O W  A R E")
    ///                   Spaces between letters in same word, double-space between words.
    ///   - previousSentences: Already-completed sentences for context.
    ///   - targetLanguage: If non-nil, translate the output to this language (e.g., "Spanish").
    /// - Returns: The LLM's natural language interpretation, or nil on failure.
    func interpret(letterStream: String, previousSentences: [String] = [], targetLanguage: String? = nil) async -> String? {
        // Include target language in the cache key so switching languages re-requests
        let cacheKey = "\(letterStream)|\(targetLanguage ?? "")"
        guard cacheKey != lastSentStream else { return nil }
        lastSentStream = cacheKey

        // Cancel any in-flight request — only the latest matters
        inflightTask?.cancel()

        let task = Task<String?, Never> { [weak self] in
            guard let self else { return nil }
            return await self.callAzure(letterStream: letterStream, previousSentences: previousSentences, targetLanguage: targetLanguage)
        }
        inflightTask = task
        return await task.value
    }

    // MARK: - API Call

    private func callAzure(letterStream: String, previousSentences: [String], targetLanguage: String? = nil) async -> String? {
        // Compact prompt — fewer input tokens = faster time-to-first-token.
        // Framed as pure text-processing to avoid Azure content filter triggers.
        let systemPrompt: String
        if let lang = targetLanguage {
            systemPrompt = """
            Reconstruct letters into words, then translate to \(lang). \
            Letters in a word separated by spaces. Words separated by " | ". \
            Last word may be incomplete—predict it. \
            Reply ONLY with the \(lang) translation. No quotes or explanation.
            Examples (for Spanish): "H E L L O"→Hola, "M Y | N A M"→Mi nombre, \
            "T H A N K | Y O"→Gracias
            """
        } else {
            systemPrompt = """
            Reconstruct letters into words. Letters in a word separated by spaces. \
            Words separated by " | ". Last word may be incomplete—predict it. \
            Reply ONLY with the text. No quotes or explanation.
            Examples: "H E L L O"→Hello, "M Y | N A M"→My name, "T H A N K | Y O"→Thank you
            """
        }

        var messages: [[String: String]] = [
            ["role": "system", "content": systemPrompt],
        ]

        // Add previous text as context for better prediction
        if !previousSentences.isEmpty {
            let contextStr = previousSentences.joined(separator: ". ")
            messages.append(["role": "user", "content": "Previous text: \(contextStr)"])
            messages.append(["role": "assistant", "content": "OK"])
        }

        messages.append(["role": "user", "content": letterStream])

        // Build request body (no "model" field for Azure — deployment implies model)
        var body: [String: Any] = [
            "messages": messages,
            "max_completion_tokens": config.maxTokens,
        ]

        // Add temperature if configured (o-series models don't support it,
        // but gpt-4o/gpt-4o-mini do — set to nil to skip)
        if let temp = config.temperature {
            body["temperature"] = temp
        }

        guard let url = config.endpoint else {
            print("[Azure] Invalid endpoint URL: \(config.endpointURL)")
            return nil
        }

        var request = URLRequest(url: url)
        request.httpMethod = "POST"
        request.setValue("application/json", forHTTPHeaderField: "Content-Type")
        request.setValue(config.apiKey, forHTTPHeaderField: "api-key")
        request.timeoutInterval = config.timeoutSeconds

        do {
            request.httpBody = try JSONSerialization.data(withJSONObject: body)
        } catch {
            print("[Azure] JSON serialization error: \(error)")
            return nil
        }

        do {
            let (data, response) = try await session.data(for: request)

            guard let httpResponse = response as? HTTPURLResponse else { return nil }

            if httpResponse.statusCode != 200 {
                if let errorStr = String(data: data, encoding: .utf8) {
                    print("[Azure] API error (\(httpResponse.statusCode)) at \(url.absoluteString)")
                    print("[Azure] Response: \(errorStr.prefix(300))")
                }
                return nil
            }

            // Parse response
            guard let json = try JSONSerialization.jsonObject(with: data) as? [String: Any],
                  let choices = json["choices"] as? [[String: Any]],
                  let firstChoice = choices.first,
                  let message = firstChoice["message"] as? [String: Any],
                  let content = message["content"] as? String else {
                print("[Azure] Could not parse response")
                return nil
            }

            let interpreted = content.trimmingCharacters(in: .whitespacesAndNewlines)
            print("[Azure] '\(letterStream.prefix(40))...' → '\(interpreted)'")
            return interpreted

        } catch is CancellationError {
            return nil
        } catch {
            print("[Azure] Request error: \(error.localizedDescription)")
            return nil
        }
    }
}
