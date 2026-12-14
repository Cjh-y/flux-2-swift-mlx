import Foundation
import CoreGraphics
import MLX

actor Qwen35VLMExecutor {
    private var model: Qwen35VLM?
    private var activeLoadID: UUID?

    var isLoaded: Bool {
        model != nil && activeLoadID == nil
    }

    func load(from modelPath: String) async throws {
        let loadID = UUID()
        activeLoadID = loadID
        Memory.cacheLimit = 512 * 1024 * 1024

        do {
            let loadedModel = try await Qwen35VLM.load(from: modelPath)
            guard activeLoadID == loadID else { throw CancellationError() }
            model = loadedModel
            activeLoadID = nil
        } catch {
            if activeLoadID == loadID {
                activeLoadID = nil
            }
            throw error
        }
    }

    func unload() {
        activeLoadID = nil
        model = nil
        Memory.clearCache()
    }

    func generate(
        image: CGImage?,
        prompt: String,
        systemPrompt: String?,
        enableThinking: Bool,
        maxTokens: Int,
        temperature: Float,
        topP: Float,
        onToken: (@Sendable (String) -> Bool)?
    ) throws -> GenerationResult {
        guard activeLoadID == nil, let model else {
            throw FluxEncoderError.invalidInput("Qwen3.5 VLM not loaded")
        }
        return try model.generate(
            image: image,
            prompt: prompt,
            systemPrompt: systemPrompt,
            enableThinking: enableThinking,
            maxTokens: maxTokens,
            temperature: temperature,
            topP: topP,
            onToken: onToken
        )
    }

    func generateMultiImage(
        images: [CGImage],
        prompt: String,
        systemPrompt: String?,
        enableThinking: Bool,
        maxTokens: Int,
        temperature: Float,
        topP: Float,
        onToken: (@Sendable (String) -> Bool)?
    ) throws -> GenerationResult {
        guard activeLoadID == nil, let model else {
            throw FluxEncoderError.invalidInput("Qwen3.5 VLM not loaded")
        }
        return try model.generateMultiImage(
            images: images,
            prompt: prompt,
            systemPrompt: systemPrompt,
            enableThinking: enableThinking,
            maxTokens: maxTokens,
            temperature: temperature,
            topP: topP,
            onToken: onToken
        )
    }
}
