/*
 * EnvLoader.swift
 *
 * Loads environment variables from a .env file bundled with the app.
 * Keeps secrets out of source code — the .env file is gitignored and cursorignored.
 *
 * Usage:
 *   let endpoint = EnvLoader.value(forKey: "AZURE_OPENAI_ENDPOINT")
 *   let apiKey = EnvLoader.value(forKey: "AZURE_OPENAI_API_KEY")
 *
 * Setup:
 *   1. Create a .env file in CameraAccess/CameraAccess/.env
 *   2. Add it to the Xcode project (drag into navigator)
 *   3. Make sure it's included in "Copy Bundle Resources" build phase
 */

import Foundation

enum EnvLoader {

    /// Cached values from the .env file
    private static var values: [String: String] = {
        load()
    }()

    /// Get a value from the .env file.
    /// - Parameter key: The environment variable name (e.g., "AZURE_OPENAI_API_KEY")
    /// - Returns: The value, or nil if not found
    static func value(forKey key: String) -> String? {
        return values[key]
    }

    /// Get a value or crash with a helpful message (for required keys).
    static func require(_ key: String) -> String {
        guard let val = values[key], !val.isEmpty,
              !val.hasPrefix("YOUR-") else {
            fatalError("""
            [EnvLoader] Missing or placeholder value for '\(key)' in .env file.
            Please update CameraAccess/.env with your actual credentials.
            """)
        }
        return val
    }

    // MARK: - Loading

    private static func load() -> [String: String] {
        // Try to find .env in the app bundle
        guard let path = Bundle.main.path(forResource: ".env", ofType: nil)
                ?? Bundle.main.path(forResource: "env", ofType: nil) else {
            print("[EnvLoader] WARNING: .env file not found in bundle.")
            print("[EnvLoader] Make sure .env is added to the Xcode project and included in 'Copy Bundle Resources'.")
            return [:]
        }

        guard let contents = try? String(contentsOfFile: path, encoding: .utf8) else {
            print("[EnvLoader] WARNING: Could not read .env file.")
            return [:]
        }

        var result: [String: String] = [:]

        for line in contents.components(separatedBy: .newlines) {
            let trimmed = line.trimmingCharacters(in: .whitespaces)

            // Skip empty lines and comments
            if trimmed.isEmpty || trimmed.hasPrefix("#") { continue }

            // Parse KEY=VALUE
            let parts = trimmed.split(separator: "=", maxSplits: 1)
            guard parts.count == 2 else { continue }

            let key = String(parts[0]).trimmingCharacters(in: .whitespaces)
            var value = String(parts[1]).trimmingCharacters(in: .whitespaces)

            // Strip surrounding quotes if present
            if (value.hasPrefix("\"") && value.hasSuffix("\"")) ||
               (value.hasPrefix("'") && value.hasSuffix("'")) {
                value = String(value.dropFirst().dropLast())
            }

            result[key] = value
        }

        print("[EnvLoader] Loaded \(result.count) values from .env")
        return result
    }
}
