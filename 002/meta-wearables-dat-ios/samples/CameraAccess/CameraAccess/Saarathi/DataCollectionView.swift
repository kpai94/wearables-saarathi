/*
 * DataCollectionView.swift
 *
 * UI for collecting fingerspelling training data from the Meta glasses camera.
 * Shows the current letter to sign, a record button, progress, and export controls.
 *
 * Overlays on top of the glasses camera feed (similar to SaarathiOverlayView).
 */

import SwiftUI

// MARK: - Data Collection Overlay

struct DataCollectionOverlayView: View {
    @ObservedObject var collector: DataCollectionManager
    @ObservedObject var viewModel: StreamSessionViewModel
    @Binding var isCollectionMode: Bool

    var body: some View {
        VStack(spacing: 0) {
            // Top: header + letter display
            CollectionHeaderView(
                collector: collector,
                isCollectionMode: $isCollectionMode
            )

            Spacer()

            // Center: large letter prompt
            LetterPromptView(collector: collector)

            Spacer()

            // Bottom: controls
            CollectionControlsView(
                collector: collector,
                viewModel: viewModel
            )
        }
        .padding()
    }
}

// MARK: - Header

struct CollectionHeaderView: View {
    @ObservedObject var collector: DataCollectionManager
    @Binding var isCollectionMode: Bool

    var body: some View {
        VStack(spacing: 8) {
            // Mode toggle + title
            HStack {
                VStack(alignment: .leading, spacing: 2) {
                    Text("DATA COLLECTION")
                        .font(.system(size: 11, weight: .bold, design: .monospaced))
                        .foregroundColor(.orange)
                    Text("Glasses perspective training")
                        .font(.caption2)
                        .foregroundColor(.white.opacity(0.5))
                }

                Spacer()

                Button(action: { isCollectionMode = false }) {
                    Label("Back to Recognition", systemImage: "hand.raised")
                        .font(.caption)
                }
                .buttonStyle(.bordered)
                .tint(.cyan)
            }

            // Overall progress bar
            VStack(alignment: .leading, spacing: 4) {
                HStack {
                    Text("Progress: \(collector.totalSamplesCollected) / \(collector.allLetters.count * collector.samplesPerLetter)")
                        .font(.caption2)
                        .foregroundColor(.white.opacity(0.6))
                    Spacer()
                    Text("\(Int(collector.overallProgress * 100))%")
                        .font(.caption2)
                        .foregroundColor(.orange)
                }
                GeometryReader { geo in
                    ZStack(alignment: .leading) {
                        RoundedRectangle(cornerRadius: 3)
                            .fill(Color.white.opacity(0.15))
                        RoundedRectangle(cornerRadius: 3)
                            .fill(Color.orange)
                            .frame(width: geo.size.width * CGFloat(collector.overallProgress))
                    }
                }
                .frame(height: 6)
            }

            // Letter grid (mini progress)
            LetterGridView(collector: collector)
        }
        .padding(12)
        .background(Color.black.opacity(0.7))
        .cornerRadius(12)
    }
}

// MARK: - Letter Grid (small progress indicators)

struct LetterGridView: View {
    @ObservedObject var collector: DataCollectionManager

    var body: some View {
        LazyVGrid(columns: Array(repeating: GridItem(.flexible(), spacing: 2), count: 13), spacing: 2) {
            ForEach(collector.allLetters, id: \.self) { letter in
                Text(letter)
                    .font(.system(size: 9, weight: .bold, design: .monospaced))
                    .foregroundColor(cellTextColor(for: letter))
                    .frame(width: 20, height: 20)
                    .background(cellBackground(for: letter))
                    .cornerRadius(3)
                    .onTapGesture {
                        collector.jumpToLetter(letter)
                    }
            }
        }
    }

    private func cellBackground(for letter: String) -> Color {
        if collector.completedLetters.contains(letter) {
            return Color.green.opacity(0.5)
        } else if letter == collector.currentLetter {
            return Color.orange.opacity(0.6)
        } else {
            return Color.white.opacity(0.1)
        }
    }

    private func cellTextColor(for letter: String) -> Color {
        if collector.completedLetters.contains(letter) {
            return .white
        } else if letter == collector.currentLetter {
            return .white
        } else {
            return .white.opacity(0.4)
        }
    }
}

// MARK: - Large Letter Prompt

struct LetterPromptView: View {
    @ObservedObject var collector: DataCollectionManager

    var body: some View {
        VStack(spacing: 12) {
            if collector.isComplete {
                // All done
                VStack(spacing: 8) {
                    Image(systemName: "checkmark.circle.fill")
                        .font(.system(size: 60))
                        .foregroundColor(.green)
                    Text("Collection Complete!")
                        .font(.title2.bold())
                        .foregroundColor(.white)
                    Text("\(collector.totalSamplesCollected) samples collected")
                        .font(.subheadline)
                        .foregroundColor(.white.opacity(0.7))
                }
            } else {
                // Current letter to sign
                Text("Sign this letter:")
                    .font(.subheadline)
                    .foregroundColor(.white.opacity(0.6))

                Text(collector.currentLetter)
                    .font(.system(size: 120, weight: .bold, design: .rounded))
                    .foregroundColor(collector.isRecording ? .red : .orange)
                    .shadow(color: collector.isRecording ? .red.opacity(0.5) : .clear, radius: 20)

                // Recording progress
                if collector.isRecording {
                    VStack(spacing: 4) {
                        Text("Recording...")
                            .font(.caption.bold())
                            .foregroundColor(.red)
                        Text("\(collector.framesInCurrentSample) / \(collector.framesPerSample) frames")
                            .font(.caption2)
                            .foregroundColor(.white.opacity(0.6))

                        // Frame progress
                        GeometryReader { geo in
                            ZStack(alignment: .leading) {
                                RoundedRectangle(cornerRadius: 3)
                                    .fill(Color.white.opacity(0.15))
                                RoundedRectangle(cornerRadius: 3)
                                    .fill(Color.red)
                                    .frame(width: geo.size.width * CGFloat(collector.framesInCurrentSample) / CGFloat(collector.framesPerSample))
                            }
                        }
                        .frame(width: 150, height: 6)
                    }
                } else {
                    Text("Sample \(collector.samplesCompleted + 1) of \(collector.samplesPerLetter)")
                        .font(.caption)
                        .foregroundColor(.white.opacity(0.5))
                }
            }

            // Status message
            Text(collector.statusMessage)
                .font(.caption)
                .foregroundColor(.white.opacity(0.7))
                .multilineTextAlignment(.center)
                .padding(.top, 4)
        }
        .padding(20)
        .background(Color.black.opacity(0.4))
        .cornerRadius(16)
    }
}

// MARK: - Controls

struct CollectionControlsView: View {
    @ObservedObject var collector: DataCollectionManager
    @ObservedObject var viewModel: StreamSessionViewModel
    @State private var showExportSheet = false
    @State private var showDeleteConfirmation = false

    var body: some View {
        VStack(spacing: 12) {
            // Main record / cancel button
            if !collector.isComplete {
                HStack(spacing: 16) {
                    // Skip letter
                    Button(action: { collector.skipLetter() }) {
                        Label("Skip", systemImage: "forward.fill")
                            .font(.callout)
                    }
                    .buttonStyle(.bordered)
                    .tint(.gray)
                    .disabled(collector.isRecording)

                    // Record / Cancel
                    if collector.isRecording {
                        Button(action: { collector.cancelRecording() }) {
                            Label("Cancel", systemImage: "xmark.circle.fill")
                                .font(.headline)
                        }
                        .buttonStyle(.borderedProminent)
                        .tint(.red)
                    } else {
                        Button(action: { collector.startRecording() }) {
                            Label("Record", systemImage: "record.circle")
                                .font(.headline)
                        }
                        .buttonStyle(.borderedProminent)
                        .tint(.orange)
                    }

                    // Samples per letter stepper
                    Menu {
                        ForEach([5, 10, 15, 20, 30, 50], id: \.self) { count in
                            Button("\(count) samples/letter") {
                                collector.samplesPerLetter = count
                            }
                        }
                    } label: {
                        Label("\(collector.samplesPerLetter)/ltr", systemImage: "slider.horizontal.3")
                            .font(.caption)
                    }
                    .disabled(collector.isRecording)
                }
            }

            // Export + Delete row
            HStack(spacing: 12) {
                Button(action: { showExportSheet = true }) {
                    Label("Export Data", systemImage: "square.and.arrow.up")
                        .font(.caption)
                }
                .buttonStyle(.bordered)
                .tint(.blue)
                .disabled(collector.totalSamplesCollected == 0)

                Button(action: { showDeleteConfirmation = true }) {
                    Label("Delete All", systemImage: "trash")
                        .font(.caption)
                }
                .buttonStyle(.bordered)
                .tint(.red)
                .disabled(collector.totalSamplesCollected == 0)

                Spacer()

                // Stop streaming
                Button(action: {
                    Task { await viewModel.stopSession() }
                }) {
                    Label("Stop", systemImage: "stop.fill")
                        .font(.caption)
                }
                .buttonStyle(.bordered)
                .tint(.red)
            }
        }
        .padding(12)
        .background(Color.black.opacity(0.7))
        .cornerRadius(12)
        .sheet(isPresented: $showExportSheet) {
            DataExportView(collector: collector)
        }
        .alert("Delete All Data?", isPresented: $showDeleteConfirmation) {
            Button("Delete", role: .destructive) {
                collector.deleteAllData()
            }
            Button("Cancel", role: .cancel) {}
        } message: {
            Text("This will permanently delete all \(collector.totalSamplesCollected) collected samples.")
        }
    }
}

// MARK: - Data Export View

struct DataExportView: View {
    @ObservedObject var collector: DataCollectionManager
    @Environment(\.dismiss) private var dismiss
    @State private var isZipping = false
    @State private var zipURL: URL?
    @State private var showShareSheet = false
    @State private var errorMessage: String?

    var body: some View {
        NavigationView {
            VStack(spacing: 16) {
                Image(systemName: "square.and.arrow.up")
                    .font(.system(size: 40))
                    .foregroundColor(.blue)

                Text("Export Training Data")
                    .font(.title2.bold())

                Text("\(collector.totalSamplesCollected) samples collected")
                    .foregroundColor(.secondary)

                VStack(alignment: .leading, spacing: 8) {
                    Text("Two ways to transfer:")
                        .font(.headline)

                    Text("**Option A — Files app (easiest):**")
                        .font(.callout.bold())
                    Text("1. Open **Files** app → **On My iPhone** → **Saarathi**")
                    Text("2. Long-press **glasses_training_data**")
                    Text("3. Tap **Share** → **AirDrop** to Mac")

                    Divider().padding(.vertical, 4)

                    Text("**Option B — Zip & Share:**")
                        .font(.callout.bold())
                    Text("Tap the button below to create a zip and AirDrop it.")
                }
                .font(.callout)
                .padding()
                .background(Color(.systemGray6))
                .cornerRadius(12)

                // Zip & Share button
                if isZipping {
                    ProgressView("Creating zip...")
                } else {
                    Button(action: createZipAndShare) {
                        Label("Zip & Share via AirDrop", systemImage: "arrow.up.doc.fill")
                            .font(.headline)
                    }
                    .buttonStyle(.borderedProminent)
                }

                if let error = errorMessage {
                    Text(error)
                        .font(.caption)
                        .foregroundColor(.red)
                }

                Divider().padding(.vertical, 4)

                VStack(alignment: .leading, spacing: 4) {
                    Text("After transferring to Mac:")
                        .font(.callout.bold())
                    Text("`cp -r glasses_training_data/* 002/data/raw/fingerspelling/`")
                        .font(.system(size: 12, design: .monospaced))
                    Text("`python scripts/train_mlp.py --flatten-z`")
                        .font(.system(size: 12, design: .monospaced))
                    Text("`python scripts/export_coreml.py`")
                        .font(.system(size: 12, design: .monospaced))
                }
                .padding()
                .background(Color(.systemGray6))
                .cornerRadius(12)

                Spacer()
            }
            .padding()
            .navigationBarTitleDisplayMode(.inline)
            .toolbar {
                ToolbarItem(placement: .navigationBarTrailing) {
                    Button("Done") { dismiss() }
                }
            }
            .sheet(isPresented: $showShareSheet) {
                if let url = zipURL {
                    ActivityViewController(activityItems: [url])
                }
            }
        }
    }

    private func createZipAndShare() {
        guard let docsDir = FileManager.default.urls(for: .documentDirectory, in: .userDomainMask).first else {
            errorMessage = "Cannot access Documents directory"
            return
        }

        let dataDir = docsDir.appendingPathComponent("glasses_training_data")
        let zipDest = docsDir.appendingPathComponent("glasses_training_data.zip")

        isZipping = true
        errorMessage = nil

        Task.detached {
            // Remove old zip if exists
            try? FileManager.default.removeItem(at: zipDest)

            do {
                // Create zip using NSFileCoordinator
                var error: NSError?
                let coordinator = NSFileCoordinator()
                coordinator.coordinate(
                    readingItemAt: dataDir,
                    options: .forUploading,
                    error: &error
                ) { tempZipURL in
                    try? FileManager.default.copyItem(at: tempZipURL, to: zipDest)
                }

                if let error {
                    await MainActor.run {
                        self.isZipping = false
                        self.errorMessage = "Zip failed: \(error.localizedDescription)"
                    }
                    return
                }

                await MainActor.run {
                    self.isZipping = false
                    self.zipURL = zipDest
                    self.showShareSheet = true
                }
            }
        }
    }
}

// MARK: - UIActivityViewController wrapper for sharing files

struct ActivityViewController: UIViewControllerRepresentable {
    let activityItems: [Any]
    let applicationActivities: [UIActivity]? = nil

    func makeUIViewController(context: Context) -> UIActivityViewController {
        UIActivityViewController(
            activityItems: activityItems,
            applicationActivities: applicationActivities
        )
    }

    func updateUIViewController(_ uiViewController: UIActivityViewController, context: Context) {}
}
