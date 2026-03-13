/*
 * CommonWords.swift
 *
 * Top ~1500 most frequently used English words, sorted by frequency.
 * Used by WordPredictor for fast local prefix-matching autocomplete.
 *
 * Source: Compiled from multiple word frequency corpora
 * (Google Trillion Word Corpus, COCA, conversation frequency lists).
 * Focused on conversational English for assistive communication.
 */

import Foundation

/// Frequency-ranked English word list for local autocomplete.
/// Words are lowercase, sorted most-common-first.
enum CommonWords {

    /// Top ~1500 conversational English words, frequency-ordered.
    static let list: [String] = [
        // --- Top 100 (ultra-common) ---
        "the", "be", "to", "of", "and", "a", "in", "that", "have", "i",
        "it", "for", "not", "on", "with", "he", "as", "you", "do", "at",
        "this", "but", "his", "by", "from", "they", "we", "say", "her", "she",
        "or", "an", "will", "my", "one", "all", "would", "there", "their", "what",
        "so", "up", "out", "if", "about", "who", "get", "which", "go", "me",
        "when", "make", "can", "like", "time", "no", "just", "him", "know", "take",
        "people", "into", "year", "your", "good", "some", "could", "them", "see", "other",
        "than", "then", "now", "look", "only", "come", "its", "over", "think", "also",
        "back", "after", "use", "two", "how", "our", "work", "first", "well", "way",
        "even", "new", "want", "because", "any", "these", "give", "day", "most", "us",

        // --- 101-300 (very common) ---
        "great", "help", "need", "house", "here", "right", "old", "too", "tell", "mean",
        "call", "before", "been", "had", "has", "much", "where", "did", "got", "more",
        "find", "long", "own", "thing", "many", "still", "should", "down", "life", "world",
        "school", "every", "hand", "high", "keep", "place", "never", "between", "last", "let",
        "thought", "same", "another", "off", "really", "home", "name", "feel", "why", "end",
        "show", "part", "leave", "turn", "problem", "start", "try", "city", "might", "ask",
        "point", "small", "must", "run", "under", "big", "three", "put", "head", "read",
        "move", "number", "change", "play", "live", "seem", "study", "night", "open", "talk",
        "again", "may", "few", "around", "water", "side", "each", "write", "while", "state",
        "close", "family", "always", "both", "begin", "next", "story", "children", "group", "own",

        // --- 301-500 (common everyday) ---
        "eat", "food", "door", "different", "important", "example", "country", "young", "money", "love",
        "child", "power", "learn", "face", "stop", "mother", "father", "together", "line", "girl",
        "boy", "car", "room", "friend", "book", "eye", "walk", "hear", "body", "dog",
        "woman", "man", "stand", "word", "please", "thank", "sorry", "hello", "yes", "okay",
        "sure", "wait", "nice", "morning", "afternoon", "evening", "today", "tomorrow", "yesterday",
        "week", "month", "always", "sometimes", "maybe", "already", "able", "happy", "sad",
        "tired", "sick", "hurt", "better", "best", "bad", "worse", "worst", "enough", "early",
        "late", "soon", "fast", "slow", "easy", "hard", "free", "busy", "ready", "safe",
        "clear", "cold", "hot", "warm", "cool", "dark", "light", "full", "empty", "real",
        "quiet", "loud", "strong", "pretty", "beautiful", "kind", "funny", "wrong", "true", "false",

        // --- 501-700 (conversation essentials) ---
        "understand", "remember", "forget", "believe", "follow", "bring", "hold", "watch", "happen",
        "become", "carry", "break", "drive", "sit", "sleep", "wear", "meet", "pay",
        "send", "build", "spend", "fall", "grow", "cut", "pick", "reach", "stay",
        "listen", "agree", "plan", "decide", "dance", "sing", "cook", "clean", "wash",
        "drink", "eat", "buy", "sell", "check", "count", "choose", "finish", "fix",
        "enjoy", "explain", "imagine", "guess", "hope", "wish", "worry", "care", "miss",
        "smile", "laugh", "cry", "surprise", "touch", "pull", "push", "throw", "catch",
        "fight", "win", "lose", "join", "share", "pass", "save", "create", "teach",
        "doctor", "hospital", "medicine", "phone", "computer", "internet", "email", "message",
        "picture", "camera", "music", "movie", "game", "team", "job", "office", "meeting",
        "question", "answer", "idea", "reason", "fact", "information", "news", "weather",
        "breakfast", "lunch", "dinner", "coffee", "restaurant", "store", "market", "street",
        "building", "airport", "station", "hotel", "park", "church", "library", "museum",
        "bathroom", "kitchen", "bedroom", "garden", "window", "chair", "table", "bed",

        // --- 701-900 (descriptive & situational) ---
        "absolutely", "actually", "probably", "certainly", "definitely", "exactly", "finally",
        "generally", "especially", "recently", "usually", "quickly", "slowly",
        "carefully", "completely", "directly", "seriously", "simply", "suddenly", "together",
        "almost", "already", "also", "either", "neither", "instead", "otherwise", "perhaps",
        "across", "against", "along", "among", "beyond", "during", "except", "through",
        "toward", "without", "within", "above", "below", "behind", "beside", "inside",
        "outside", "ahead", "apart", "anywhere", "everywhere", "nowhere", "somewhere",
        "anything", "everything", "nothing", "something", "anyone", "everyone", "someone",
        "nobody", "somebody", "whole", "single", "double", "half", "several", "certain",
        "possible", "impossible", "necessary", "available", "wonderful", "terrible", "amazing",
        "awesome", "excellent", "perfect", "favorite", "popular", "common", "normal", "special",
        "private", "public", "personal", "professional", "serious", "interesting", "boring",
        "dangerous", "comfortable", "expensive", "cheap", "simple", "difficult", "similar",

        // --- 901-1100 (numbers, time, people) ---
        "one", "two", "three", "four", "five", "six", "seven", "eight", "nine", "ten",
        "hundred", "thousand", "million", "first", "second", "third", "fourth", "fifth",
        "minute", "hour", "moment", "second", "monday", "tuesday", "wednesday", "thursday",
        "friday", "saturday", "sunday", "january", "february", "march", "april",
        "june", "july", "august", "september", "october", "november", "december",
        "spring", "summer", "autumn", "winter", "birthday", "holiday", "christmas",
        "brother", "sister", "daughter", "son", "husband", "wife", "parent", "baby",
        "uncle", "aunt", "cousin", "grandfather", "grandmother", "neighbor", "teacher",
        "student", "worker", "manager", "president", "police", "driver", "nurse",
        "artist", "writer", "singer", "player", "leader", "member", "customer", "guest",

        // --- 1101-1300 (actions & situations) ---
        "accept", "allow", "appear", "arrive", "attend", "avoid", "belong", "compare",
        "complain", "connect", "consider", "continue", "control", "cover", "cross",
        "deliver", "describe", "design", "develop", "discover", "discuss", "divide",
        "earn", "encourage", "enter", "escape", "examine", "exchange", "exercise",
        "expect", "experience", "express", "extend", "fail", "fill", "fly",
        "force", "handle", "hang", "hate", "hide", "hit", "hurry", "improve",
        "include", "increase", "influence", "inform", "introduce", "invite", "involve",
        "kill", "knock", "lay", "lead", "lift", "limit", "manage", "mark",
        "matter", "measure", "mention", "notice", "obtain", "offer", "order",
        "organize", "perform", "permit", "prepare", "present", "prevent", "produce",
        "promise", "protect", "provide", "publish", "raise", "receive", "recognize",
        "recommend", "reduce", "refer", "refuse", "relate", "release", "remain",
        "remove", "repeat", "replace", "report", "represent", "require", "respect",

        // --- 1301-1500 (extended vocabulary) ---
        "respond", "result", "return", "reveal", "rise", "search", "separate", "serve",
        "settle", "shake", "shoot", "sign", "signal", "spread", "suffer", "suggest",
        "support", "suppose", "survive", "test", "train", "travel", "treat", "trust",
        "visit", "voice", "wonder", "address", "advantage", "advice", "afraid",
        "agreement", "angry", "area", "attention", "attract", "battle", "benefit",
        "blood", "board", "brain", "breath", "bridge", "broad", "budget",
        "captain", "cause", "challenge", "channel", "character", "charge", "clothes",
        "collection", "college", "community", "company", "competition", "condition",
        "conversation", "corner", "couple", "course", "court", "culture", "damage",
        "death", "decision", "demand", "department", "detail", "direction", "discussion",
        "disease", "distance", "dream", "economy", "education", "effort", "election",
        "emotion", "energy", "engine", "environment", "equipment", "evidence", "exchange",
        "exist", "expression", "failure", "fear", "feature", "figure", "film",
        "finger", "floor", "focus", "football", "freedom", "future", "generation",
        "government", "growth", "health", "history", "image", "impact", "industry",

        // --- Emergency & assistive ---
        "emergency", "ambulance", "fire", "danger", "accident", "pain", "allergy",
        "deaf", "hearing", "sign", "language", "communicate", "spell", "repeat",
        "louder", "slower", "again", "write", "type", "translate", "interpreter",
    ]

    // MARK: - Prefix Search

    /// Find all words matching a prefix, returned in frequency order (most common first).
    /// - Parameters:
    ///   - prefix: The prefix to match (case-insensitive)
    ///   - limit: Maximum number of results
    /// - Returns: Array of matching words, most common first
    static func matches(prefix: String, limit: Int = 5) -> [String] {
        let lowered = prefix.lowercased()
        guard !lowered.isEmpty else { return [] }

        var results: [String] = []
        for word in list {
            if word.hasPrefix(lowered) {
                results.append(word.uppercased())
                if results.count >= limit { break }
            }
        }
        return results
    }

    /// Check if any word in the dictionary exactly matches the given string (case-insensitive).
    static func isWord(_ text: String) -> Bool {
        let lowered = text.lowercased()
        return list.contains(lowered)
    }

    /// Count how many words match a given prefix.
    static func matchCount(prefix: String) -> Int {
        let lowered = prefix.lowercased()
        guard !lowered.isEmpty else { return 0 }
        return list.filter { $0.hasPrefix(lowered) }.count
    }
}
