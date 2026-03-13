/*
 * SaarathiOverlayView.swift
 *
 * Translucent overlay that shows the fingerspelling recognition
 * results on top of the glasses camera stream.
 *
 * Shows: predicted letter, confidence, word predictions,
 *        LLM sentence interpretation, current word, full text.
 */

import SwiftUI

struct SaarathiOverlayView: View {
    @ObservedObject var pipeline: SaarathiPipeline

    var body: some View {
        VStack(spacing: 0) {
            // Language picker (compact, top-right)
            if let interpreter = pipeline.sentenceInterpreter {
                LanguagePickerView(interpreter: interpreter)
                    .padding(.bottom, 4)
            }

            // Top: prediction info OR gesture indicator
            if pipeline.gestureDetected == .thumbsUp {
                // ── Thumbs-up gesture detected ──
                GestureIndicatorView(tracker: pipeline.gestureTracker)
            } else {
                HStack(alignment: .top) {
                    // Predicted letter (large)
                    if let letter = pipeline.predictedLetter {
                        VStack(alignment: .leading, spacing: 4) {
                            Text(letter)
                                .font(.system(size: 64, weight: .bold, design: .monospaced))
                                .foregroundColor(
                                    pipeline.confidence >= 0.6 ? .green :
                                    pipeline.confidence >= 0.4 ? .yellow : .red
                                )

                            // Confidence bar
                            GeometryReader { geo in
                                ZStack(alignment: .leading) {
                                    RoundedRectangle(cornerRadius: 4)
                                        .fill(Color.white.opacity(0.2))
                                        .frame(height: 8)
                                    RoundedRectangle(cornerRadius: 4)
                                        .fill(pipeline.confidence >= 0.6 ? Color.green :
                                              pipeline.confidence >= 0.4 ? Color.yellow : Color.red)
                                        .frame(width: geo.size.width * CGFloat(pipeline.confidence), height: 8)
                                }
                            }
                            .frame(width: 100, height: 8)

                            Text("\(Int(pipeline.confidence * 100))%")
                                .font(.caption)
                                .foregroundColor(.white.opacity(0.7))
                        }
                    } else {
                        VStack(alignment: .leading) {
                            Text(pipeline.handDetected ? "..." : "No hand")
                                .font(.title2)
                                .foregroundColor(.white.opacity(0.5))
                        }
                    }

                    Spacer()

                    // Last emitted letter (flash)
                    if let emitted = pipeline.lastEmittedLetter {
                        Text(emitted)
                            .font(.system(size: 40, weight: .bold))
                            .foregroundColor(.green)
                            .padding(8)
                            .background(Color.green.opacity(0.2))
                            .cornerRadius(8)
                    }
                }
                .padding()
                .background(Color.black.opacity(0.5))
                .cornerRadius(12)
            }

            // Middle: word predictions (autocomplete candidates)
            PredictionBar(predictor: pipeline.wordPredictor)

            // LLM Sentence Interpretation (when Azure is configured)
            if let interpreter = pipeline.sentenceInterpreter {
                SentenceInterpretationView(interpreter: interpreter)
            }

            Spacer()

            // Bottom: word buffer + controls
            VStack(spacing: 8) {
                // Show announced sentence (after thumbs-up sentence end)
                if pipeline.gestureDisplayCountdown > 0 && !pipeline.lastAnnouncedSentence.isEmpty {
                    HStack(spacing: 6) {
                        Image(systemName: "speaker.wave.2.fill")
                            .foregroundColor(.green)
                        Text(pipeline.lastAnnouncedSentence)
                            .font(.system(size: 18, weight: .semibold))
                            .foregroundColor(.green)
                            .lineLimit(2)
                    }
                    .padding(10)
                    .background(Color.green.opacity(0.15))
                    .overlay(
                        RoundedRectangle(cornerRadius: 10)
                            .stroke(Color.green.opacity(0.4), lineWidth: 1)
                    )
                    .cornerRadius(10)
                    .transition(.move(edge: .bottom).combined(with: .opacity))
                    .animation(.easeInOut(duration: 0.3), value: pipeline.gestureDisplayCountdown)
                }

                if !pipeline.fullText.isEmpty {
                    // Completed words (raw)
                    Text(pipeline.fullText)
                        .font(.system(size: 14))
                        .foregroundColor(.white.opacity(0.6))
                        .lineLimit(2)
                }

                // Current word being spelled
                HStack(spacing: 2) {
                    Text(pipeline.currentWord.isEmpty ? "Start spelling..." : pipeline.currentWord)
                        .font(.system(size: 28, weight: .semibold, design: .monospaced))
                        .foregroundColor(.white)

                    // Blinking cursor
                    Text("_")
                        .font(.system(size: 28, weight: .semibold, design: .monospaced))
                        .foregroundColor(.white)
                        .opacity(0.5)
                }

                // Clear all (small, unobtrusive — tap to reset)
                Button(action: { pipeline.clearAll() }) {
                    Image(systemName: "xmark.circle")
                        .font(.caption)
                        .foregroundColor(.white.opacity(0.4))
                }
                .buttonStyle(.plain)
            }
            .padding()
            .background(Color.black.opacity(0.6))
            .cornerRadius(12)
        }
        .padding()
    }
}

// MARK: - Sentence Interpretation View

/// Shows the LLM's real-time sentence interpretation.
/// Displays the raw letter stream, the interpreted sentence,
/// and a processing indicator.
struct SentenceInterpretationView: View {
    @ObservedObject var interpreter: SentenceInterpreter

    var body: some View {
        if !interpreter.letterStream.isEmpty || !interpreter.interpretation.isEmpty {
            VStack(alignment: .leading, spacing: 6) {
                // Raw letter stream (small, monospace)
                if !interpreter.letterStream.isEmpty {
                    HStack(spacing: 4) {
                        Image(systemName: "hand.raised")
                            .font(.caption2)
                            .foregroundColor(.white.opacity(0.5))
                        Text(interpreter.letterStream)
                            .font(.system(size: 11, design: .monospaced))
                            .foregroundColor(.white.opacity(0.5))
                            .lineLimit(1)
                    }
                }

                // LLM interpretation (large, prominent)
                if !interpreter.interpretation.isEmpty {
                    HStack(alignment: .top, spacing: 6) {
                        Image(systemName: "brain.head.profile")
                            .font(.caption)
                            .foregroundColor(.purple)
                            .padding(.top, 3)

                        Text(interpreter.interpretation)
                            .font(.system(size: 20, weight: .semibold))
                            .foregroundColor(.white)
                            .lineLimit(3)
                            .animation(.easeInOut(duration: 0.15), value: interpreter.interpretation)
                    }
                }

                // Processing indicator
                if interpreter.isProcessing {
                    HStack(spacing: 4) {
                        ProgressView()
                            .scaleEffect(0.6)
                            .tint(.purple)
                        Text("interpreting...")
                            .font(.caption2)
                            .foregroundColor(.purple.opacity(0.7))
                    }
                }

                // Previously spoken sentences (conversation context)
                if !interpreter.completedSentences.isEmpty {
                    let recentSentences = interpreter.completedSentences.suffix(3)
                    ForEach(Array(recentSentences.enumerated()), id: \.offset) { _, sentence in
                        Text(sentence)
                            .font(.system(size: 12))
                            .foregroundColor(.white.opacity(0.35))
                            .lineLimit(1)
                    }
                }
            }
            .padding(10)
            .background(Color.purple.opacity(0.15))
            .overlay(
                RoundedRectangle(cornerRadius: 10)
                    .stroke(Color.purple.opacity(0.3), lineWidth: 1)
            )
            .cornerRadius(10)
            .padding(.top, 4)
            .transition(.move(edge: .top).combined(with: .opacity))
            .animation(.easeInOut(duration: 0.2), value: interpreter.interpretation)
        }
    }
}

// MARK: - Prediction Bar

/// Horizontal bar showing word prediction candidates.
struct PredictionBar: View {
    @ObservedObject var predictor: WordPredictor

    var body: some View {
        if !predictor.predictions.isEmpty {
            ScrollView(.horizontal, showsIndicators: false) {
                HStack(spacing: 8) {
                    ForEach(Array(predictor.predictions.enumerated()), id: \.offset) { index, prediction in
                        PredictionChip(
                            prediction: prediction,
                            isTop: index == 0
                        )
                    }
                }
                .padding(.horizontal, 12)
                .padding(.vertical, 6)
            }
            .background(Color.black.opacity(0.4))
            .cornerRadius(8)
            .padding(.top, 4)
            .transition(.move(edge: .top).combined(with: .opacity))
            .animation(.easeInOut(duration: 0.2), value: predictor.predictions.count)
        }
    }
}

// MARK: - Prediction Chip

/// A single prediction candidate shown as a pill/chip.
struct PredictionChip: View {
    let prediction: WordPrediction
    let isTop: Bool

    var body: some View {
        HStack(spacing: 4) {
            // Source indicator
            if prediction.source == .llm {
                Image(systemName: "brain")
                    .font(.caption2)
                    .foregroundColor(.purple)
            }

            Text(prediction.word)
                .font(.system(
                    size: isTop ? 16 : 14,
                    weight: isTop ? .bold : .medium,
                    design: .monospaced
                ))
                .foregroundColor(isTop ? .white : .white.opacity(0.7))
        }
        .padding(.horizontal, 10)
        .padding(.vertical, 6)
        .background(
            RoundedRectangle(cornerRadius: 16)
                .fill(chipColor)
        )
        .overlay(
            RoundedRectangle(cornerRadius: 16)
                .stroke(isTop ? Color.cyan.opacity(0.6) : Color.clear, lineWidth: 1)
        )
    }

    private var chipColor: Color {
        switch prediction.source {
        case .llm:
            return isTop ? Color.purple.opacity(0.4) : Color.purple.opacity(0.2)
        case .local:
            return isTop ? Color.cyan.opacity(0.3) : Color.white.opacity(0.15)
        case .none:
            return Color.white.opacity(0.1)
        }
    }
}

// MARK: - Language Picker View

/// Compact language selector shown at the top of the overlay.
/// Tapping opens a menu to switch the translation + TTS language.
struct LanguagePickerView: View {
    @ObservedObject var interpreter: SentenceInterpreter

    var body: some View {
        HStack {
            Spacer()

            Menu {
                ForEach(SpeechLanguage.supported) { lang in
                    Button {
                        interpreter.targetLanguage = lang
                    } label: {
                        HStack {
                            Text("\(lang.flag) \(lang.name)")
                            if lang.id == interpreter.targetLanguage.id {
                                Image(systemName: "checkmark")
                            }
                        }
                    }
                }
            } label: {
                HStack(spacing: 5) {
                    Text(interpreter.targetLanguage.flag)
                        .font(.system(size: 18))
                    Text(interpreter.targetLanguage.name)
                        .font(.system(size: 13, weight: .medium))
                        .foregroundColor(.white)
                    Image(systemName: "chevron.down")
                        .font(.system(size: 10, weight: .semibold))
                        .foregroundColor(.white.opacity(0.6))
                }
                .padding(.horizontal, 10)
                .padding(.vertical, 6)
                .background(Color.white.opacity(0.15))
                .cornerRadius(16)
            }
        }
    }
}

// MARK: - Gesture Indicator View

/// Shown in place of the letter prediction when a thumbs-up gesture is detected.
/// Displays the gesture name, a progress bar, and the current command state.
struct GestureIndicatorView: View {
    @ObservedObject var tracker: GestureTracker

    var body: some View {
        VStack(alignment: .leading, spacing: 8) {
            // Gesture name + icon
            HStack(spacing: 10) {
                Image(systemName: "hand.thumbsup.fill")
                    .font(.system(size: 36))
                    .foregroundColor(statusColor)

                VStack(alignment: .leading, spacing: 2) {
                    Text("Thumbs Up")
                        .font(.system(size: 28, weight: .bold))
                        .foregroundColor(.white)

                    Text(statusLabel)
                        .font(.system(size: 14, weight: .medium))
                        .foregroundColor(statusColor)
                }

                Spacer()
            }

            // Progress bar toward sentence commit
            GeometryReader { geo in
                ZStack(alignment: .leading) {
                    RoundedRectangle(cornerRadius: 6)
                        .fill(Color.white.opacity(0.15))
                        .frame(height: 12)

                    RoundedRectangle(cornerRadius: 6)
                        .fill(statusColor)
                        .frame(width: geo.size.width * CGFloat(tracker.sentenceProgress), height: 12)
                        .animation(.easeInOut(duration: 0.1), value: tracker.sentenceProgress)
                }
            }
            .frame(height: 12)
        }
        .padding()
        .background(statusColor.opacity(0.15))
        .overlay(
            RoundedRectangle(cornerRadius: 12)
                .stroke(statusColor.opacity(0.5), lineWidth: 2)
        )
        .cornerRadius(12)
        .animation(.easeInOut(duration: 0.15), value: tracker.holdCount)
    }

    private var statusColor: Color {
        tracker.sentenceEndEmitted ? .green : .yellow
    }

    private var statusLabel: String {
        tracker.sentenceEndEmitted
            ? "Announcing..."
            : "Hold to commit sentence..."
    }
}
